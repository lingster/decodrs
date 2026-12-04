# Launch census and the rest of the one-row gap

What a one-row decode pass of Qwen3.8-Flash-Next (general build, `qwen4exp`) and Inkling-2-Mini
launches per op. It lists which neighbouring ops can become one kernel without a device-wide
barrier. It then explains, op by op, where the time above the byte floor goes, since that gap
is larger than the launch count. Counts are static, read from the device code at commit
`cbe5db1` (port/qwen4exp merged). Times are from the device-pass agent's profile
(`q-dev-logs/timing.md`, depth ~4096, two RTX 3090s).

Measured cost of a launch on this machine (`examples/launch_floor.rs`, perf/pass-replay):

- 1.94 µs per back-to-back direct launch (1.62 µs of it is host `cuLaunchKernel`)
- 1.22 µs per node of a replayed graph
- about 0.2 µs per updated node
- about 2.6 µs per node to instantiate a graph

The profile syncs after every op, which adds about 4.2 µs per call: 462 calls × 4.2 µs = 1.94
ms, and 12.81 ms in ops − 1.94 ms = 10.87 ms, the pass time measured without syncs. The tables
below subtract that sync from each per-call time.

## Qwen3.8-Flash-Next, one row: 854 launches, 462 op calls

| op | calls | launches | how |
|---|---|---|---|
| mixer (`q4_mix`) | 97 | ~240 | pre (one CTA per row), down + inject, up; pre folded into down when there is no combine |
| gdn | 36 | 108 | conv, rec, norm |
| shared expert (`linear_q_glu_down`) | 48 | 96 | gate+up in one mixed launch, down reading the pair (`*_mv_gin`); 2 blocks with a Q8_0 down add 1 |
| routed gate/up + GLU | 48 | 48 | `*_mv_glu` |
| routed down | 48 | 48 | `*_mv` |
| router | 48 | 48 | `q4g_router1` (logits, softmax, top-k, shared gate) |
| gdn projections | 36 | 36 | one mixed-format launch with the BF16 alpha / beta |
| ssm_out | 36 | 36 | `*_mv` |
| attention | 12 | 24 | records per 128-key chunk, merge |
| select (indexer) | 12 | 24 | |
| attention projections | 12 | 12 | one mixed launch |
| attention prep | 12 | 12 | |
| attn_output | 12 | 12 | |
| head, ple, upload, argmax | 1 | ~10 | |

### Fusions without a device-side barrier, ranked by launches removed per pass

1. **−96: the shared expert rides in the routed experts' two launches.** Built: see "Fusion 1"
   below.
2. **−72: gdn conv + rec + norm in one launch.** Proposal for the gdn kernel's owner; see
   "Fusion 2" below.
3. **−48: router + shared gate/up.** Both ops read the same `a.cur` and write independent
   outputs. This conflicts with fusion 1, which takes the shared gate/up into the routed launch.
4. **Mixer pre into down when there is a combine.** The glue agent measured this slower, because
   each CTA recomputes the combine. Mixer down → up needs the whole low-rank vector, which is a
   grid-wide dependency.
5. **Not possible without a barrier:**
   - select → attention, prep → attention and router → experts each consume results produced
     across CTAs.
   - gdn projections → gdn needs the whole projection.
   - ssm_out and attn_output → the next mixer, for the same reason.

### Fusion 1 (built): the shared expert riding in the routed launches

`Backend::linear_q_moe` (`QMoe`: routed gate/up stack and down stack, shared gate, up and down,
`x`, ids, outputs). Its default body is the three calls the model made: `linear_q_experts_glu`,
`linear_q_experts` (down) and `linear_q_glu_down`.

On the NVIDIA backend (`src/nv/qride.rs`, `kernels/ride_mv.ptx`, `ride_mv.inc`), the grid of
the routed launch keeps its own CTAs in rows `ctaid.y < pairs`. The rows after those hold the
shared products' tiles, `tile = (ctaid.y − pairs) · nctaid.x + ctaid.x`. Each tile branches to
the body of its product's format: Q2_0, the K family, IQ4_XS, Q4_0, Q5_0, IQ4_NL or Q8_0. Each
body is in its own PTX scope, as in `qmix_mv.ptx`.

- The gate/up launch runs the routed `*_mv_glu` body plus the shared gate and up products.
- The down launch runs the routed `*_mv` body plus the shared down product, which reads the
  gate/up pair through `silu_mul` (`GLUIN`).

Every CTA runs the body of the kernel it replaces, so every output keeps that kernel's bits. A
Q8_0 body with `GLUIN` (`q8_mv.inc`, also the new `q8_mv_gin` entry) serves Qwen4-35B-A3B's
Q8_0 shared down.

Entries exist for routed Q2_0 (the general build) and for IQ4_XS and Q4_K, so 35B's IQ4_XS
gate/up and Q4_K down are covered. Any other shape, format or row count takes the three calls.
Launches per call:

| rows | before (fused / unfused shared expert) | after |
|---|---|---|
| 1–2 | 4 | 2 |
| 3–23 | 4 (+3 roundings) | 2 (+3 roundings: x once, act, the pair) |
| ≥ 24 | unchanged (tensor-core paths) | unchanged |

Tests (`tests/qmat_moe.rs`, 48 cases): fused against the three calls, bit for bit, on `act`, the
routed down and the shared output. The shapes are:

- the general build with five shared-format mixes, including a Q8_0 shared down
- 35B (IQ4_XS / Q4_K routed, Q8_0 shared)
- two awkward shapes: few groups, a shared width other than the routed width, and many pairs per
  expert

The tests run at 1, 2, 3, 8, 17, 23 and 40 rows. Every call has poisoned registers and NaN
outputs, and the test asserts the launch counts above. memcheck, initcheck and racecheck are
clean. The two-card test (`qmat_nv2_qwen.rs`) runs the op on card 1. Registers: 82–84 of a
96 budget (`tests/resources.rs`).

Not measured yet: the time per call (a card window is needed; `bench -- qw --only moe`).

### Fusion 2 (proposal, for the gdn kernel's owner): conv + rec + norm in one launch

Today (`src/nv/q4_gdn.rs`) there are three launches per call:

- `q4g_conv`: conv of width 4 with the history, silu, L2 norm of q and k per head, history
  rewritten
- `q4g_rec`: 4 CTAs per value head, each with a quarter of the state
- `q4g_norm`: gated RMS norm per head

Merging them removes 2 launches per call, 72 per pass. Three points must be solved:

- **Conv inside rec.** A rec CTA can compute the conv of its own heads' channels:
  - the 128 v channels of its value head
  - the 2 × 128 q / k channels of its key head, with their L2 norms (whole heads, so in-CTA)

  This is redundant work: q and k are computed by the 4 quarter-CTAs of each of the hv / hk = 3
  value heads sharing a key head. That is 12 × 4 taps × 256 channels per row, negligible next to
  the state.
- **The history.** Every CTA must read the old history before any CTA writes the new one. A
  history written by one designated CTA while others may still be reading is a race. Use a
  double-buffered history: the parity of the sequence position selects the buffer, so no launch
  reads what it writes. Only one CTA per channel writes it (quarter 0 of the first value head
  of each key head for q / k; quarter 0 of each value head for v).
- **The norm.** It needs a head's 128 outputs, which today come from 4 CTAs. There are two
  ways:
  - (a) One CTA per head with the whole 128 × 128 state (64 KB: 64 f32 per thread at 256
    threads). This gives 48 CTAs per sequence instead of 192, so measure it at one row.
  - (b) The last of the head's 4 CTAs normalises. It uses a per-head counter (atomic after a
    `fence`) and reads the other quarters' raw outputs in a fixed order. Bits are unchanged,
    since the norm's sum order is the kernel's own.

The same bits as the three launches are reachable with either way, because the conv, the
recurrence and the norm keep their instruction order.

Expected gain: 72 × ~1.9 µs ≈ 0.14 ms per pass. Two small dependent waves (conv: 80 CTAs; norm:
a few CTAs at one row) also go, about 2 × 2–3 µs per call, so 0.15–0.2 ms more.

## Inkling-2-Mini, one row: ~624 launches, 48 layer visits (24 looped)

| op | launches per visit |
|---|---|
| ink_mix (attention input) | 1 (3 rms norms when there is no depth mix) |
| ink_control (looped visits only) | 2 for q/k/v, 2 more on the FFN side |
| projections + small dense (`*_mv_many_d`) | 1 |
| attn_prep | 1 |
| attention | 1 |
| attn_output (`linear_q`) | 1 |
| ink_conv (attention residual) | 1 |
| mix + ffn norm | 1 |
| router | 1 |
| experts gate/up + SITU | 1 |
| experts down | 1 |
| ink_conv (MoE sum + residual) | 1 |

That is about 11 launches per plain visit and 15 per looped visit: 24 × 11 + 24 × 15 ≈ 624,
plus the head.

### Inkling fusions, ranked

1. **−48: attn_output + the following ink_conv.** A few-row CTA computing output channels
   [32t, 32t+32) of a row has everything the conv needs for them: the taps and that channel's
   history. The conv and residual can therefore be the epilogue of the attn_output product, like
   the GLU epilogue. The bits are kept if the epilogue uses `inkg_conv`'s instructions.
2. **experts down + the MoE weighted sum: no.** The sum spans the k slots of a row, which
   different CTAs compute. A last-CTA counter would work, but that pattern measured slower for
   the K split.
3. **Not possible without a barrier:**
   - mix → projections and router → FFN mix each need a whole row (a norm or a softmax) first.
   - control down → up needs all of down's outputs.

So Inkling has one clean fusion, −48 launches (~8 %, ~0.09 ms of a ~9 ms pass).

Launch removal without barriers is worth 1–3 % per model. The pass recorder
(`DECODRS_PASS_REPLAY`, perf/pass-replay) is worth 4–6 % by estimate and needs no model change;
the whole-pass measurement is pending a card.

## Where the rest of the Qwen3.8 one-row gap is

Pass: 10.87 ms. The sum of the ops' byte floors at the bench's 828 GB/s ceiling is about 5.3 ms.
The top ten ops of the profile, with times per call:

- **synced:** as profiled
- **est.:** minus the 4.2 µs sync
- **floor:** bytes the call must read ÷ 828 GB/s

| # | op | calls | synced µs | est. µs | MB read | floor µs | gap µs | gap × calls |
|---|---|---|---|---|---|---|---|---|
| 1 | mixer | 97 | 37.6 | 33.4 | 13.2 (BF16 down + up + inject) | 15.9 | 17.5 | 1.70 ms |
| 2 | gdn projections | 36 | 40.6 | 36.4 | 23.3 (block 0: IQ4_XS qkv, Q4_K gate, BF16 alpha/beta) | 28.1 | 8.3 | 0.30 ms |
| 3 | shared expert | 48 | 19.9 | 15.7 | 1.8–2.7 | 2.2–3.3 | ~13 | 0.62 ms |
| 4 | routed gate/up + GLU | 48 | 19.6 | 15.4 | 9.2 (10 experts) | 11.1 | 4.3 | 0.21 ms |
| 5 | attention | 12 | 72.1 | 67.9 | ~5.2 (2,048 selected keys × 2 KV heads × 256 × K,V at 16 bits, + index keys) | ~6.3 | ~62 | 0.74 ms |
| 6 | router | 48 | 17.8 | 13.6 | 2.6 (BF16 512 × 2560) | 3.2 | 10.4 | 0.50 ms |
| 7 | ssm_out | 36 | 22.5 | 18.3 | 10.8 (Q5_K 6144 → 2560) | 13.1 | 5.2 | 0.19 ms |
| 8 | gdn | 36 | 20.3 | 16.1 | 6.3 (48 states of 64 KB, read + written) | 7.6 | 8.5 | 0.31 ms |
| 9 | routed down | 48 | 15.0 | 10.8 | 4.6 (10 experts) | 5.6 | 5.2 | 0.25 ms |
| 10 | output head | 1 | 531 | ~527 | 437 (Q5_K) | 528 | ~0 | 0 |

These ten account for about 4.8 ms of the 5.5 ms between the pass and its byte floor.

What the gap is made of uses three costs:

- **Launch gap:** at most ~1.9 µs per launch. That is the host's back-to-back rate; the GPU idles
  only when the host falls behind.
- **Single-wave latency:** a call whose grid fits one wave pays its longest CTA's dependent
  chain: weight loads, the decode, a block barrier for the ordered sums, the store, plus ramp
  and drain. The few-row kernels measure about 3–4 µs of this per launch above their bytes. For
  example, the shared expert takes 12.0 µs unsynced in the bench for about 3 µs of bytes in two
  launches.
- **Partial occupancy:** at one row a grid of fewer than ~2–3 CTAs per SM cannot keep enough
  bytes in flight to reach the card's bandwidth.

Op by op:

1. **Mixer (glue agent).**
   - ~2.5 launches per call: ~4.8 µs of launch gap.
   - Each launch is a dependent single wave. The pre kernel is one CTA per row, so at one row it
     is a single CTA doing the combine and grouped norm over 10,240 values, which is pure
     latency.
   - Down (10,240 → 320) has only 320 outputs over K = 10,240, so it is partial occupancy
     unless K is split.
   - The largest total gap: three serial short kernels per call, 97 times. A gain here needs a
     wider down (K split with an ordered reduce) and a pre that is not one CTA.
2. **gdn projections (mine).**
   - One launch, so ~1.9 µs of launch.
   - The rest is the single wave's ramp and tail across several format bodies.
   - The bench measures 28.9–35.4 µs unsynced for the three format mixes, 80–97 % of the
     floor. Little is left beyond the launch.
3. **Shared expert (mine): addressed by fusion 1.**
   - 2 launches (3.8 µs) plus two dependent small single waves (40 and 80 CTAs) at about 4 µs
     each.
   - Riding in the routed launches removes both launches. Its CTAs then fill the routed waves'
     tails instead of running alone. Expected: most of the ~13 µs; to be measured.
4. **Routed gate/up (mine).**
   - Launch (1.9 µs) plus the 200-CTA wave's ramp and the owner check (ids read before the
     weights).
   - At ~72 % of the floor already. About 2 µs is left.
5. **Attention (attention agent).**
   - Two launches: chunks of 128 keys, then the merge.
   - One row with 2,048 selected keys is 16 chunks per KV head, so a few dozen CTAs on 82 SMs:
     partial occupancy.
   - Each CTA's chain is a gather of scattered cache rows, then scores, softmax and AV over its
     chunk, so it is latency-bound.
   - The largest per-call gap (~62 µs). Shorter chunks or more CTAs per chunk at one row
     (flash-decoding style), or overlapping the merge, is where a gain would come from.
6. **Router (glue agent).**
   - One launch of 513 CTAs. The selection waits for every logit, so the top-k of 512 and the
     softmax run as a serial tail in one CTA after the logits wave.
   - The 10 µs above 3 µs of bytes is that tail plus the wave's latency.
7. **ssm_out (mine, same as attn_output).**
   - 80 CTAs (2,560 rows / 32) of 16 warps at one row, one per SM: partial occupancy. Each CTA
     streams 135 KB with one wave of loads in flight per warp.
   - A gain needs more CTAs per output tile: a K split with an ordered second pass, or 16-row
     tiles. Both cost a launch or a barrier, so only a measured win justifies one.
8. **gdn (gdn agent).**
   - 3 launches (5.7 µs) plus two small waves (conv, norm) around the rec kernel. Fusion 2
     removes most of the difference.
9. **Routed down (mine).**
   - Launch plus 800 short CTAs (80 tiles × 10 experts, only 5 groups each).
   - Each CTA's fixed latency (weights, a barrier, ordered sums, store) dominates its 5.7 KB of
     work. A CTA covering two tiles would halve the CTA count at the same bytes, which is worth
     trying.
10. **Output head.** At the ceiling.

Conclusion:

- Launches account for at most ~1.6 ms of the 5.5 ms (854 × 1.9 µs). Replay or fusion recovers
  part of that.
- The rest is in-kernel latency at one row:
  - the mixer's three serial short kernels (~1.7 ms)
  - attention's few CTAs (~0.7 ms)
  - the shared expert's separate small waves (~0.6 ms, fusion 1)
  - the router's serial top-k tail (~0.5 ms)
  - gdn's small waves (~0.3 ms, fusion 2)
- Large gains need those ops to put more independent work in flight at one row, not fewer
  launches.

Not measured by me:

- the attention and mixer compositions, which come from reading their launch code, not from
  profiling inside the kernels
- the K/V cache's element size, assumed 16 bits
- per-layer format differences in the projections' floors, which use block 0's formats
