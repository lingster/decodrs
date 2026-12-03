# Inkling-2-Mini on decodrs: the port

Status 2026-12-03. Model `Inkling-2-Mini-UD-Q4_K_XL.gguf` (16.4 GiB, `general.architecture =
inkling2_loop`), served by `decodrs-server` in agentic mode on one RTX 3090 (24 GB), one replica per
card on two. The architecture (what is computed) is `docs/inkling2-architecture.md`; this document
says what was built, how it was checked, what it measures, and what is missing.

## 1. What was built

| piece | where | what |
|---|---|---|
| CPU reference | `decodrs-model/src/inkling/` (`InklingModel`) | the spec in plain f32; options `Numerics::GgmlCpu` (int8 activations like ggml's CPU backend) and `F16Cache` (K/V rounded to f16 like the device) |
| Weight formats | `decodrs-gguf/src/nvfp4.rs`; `decodrs-gpu/src/qmat/`, `nv/qmat.rs`, `nv/qmma.rs`, `nv/qmany.rs` | NVFP4 (ggml type 40) and Q8_0 matrices and expert stacks: `load_qmat`, `linear_q`, `linear_q_many`, `linear_q_experts`, `embed_q`; activations rounded to int8 per 32 (`qmat::arith`) |
| Model ops | `decodrs-gpu/src/ink/` (trait `InklingOps`), `cpu_ink/` (definition), `nv/ink_*.rs` + `kernels/ink*.ptx` | router, situ, small F32/BF16 linears, depth mix with norms, loop controllers, short conv (residual, MoE weighted sum, history), attention prep (conv with dynamic taps, clips, RMS, tau, f16 K/V append), paged attention with relative bias, sink and gate, soft-cap; fused: `ink_control` over a slice, `ink_experts_situ`, `ink_linear_q_many_small` |
| The pass | `decodrs-model/src/inkling/batch/` (`InklingBatch`) | rows of many sequences per pass; weights, memory layout, row table, schedule (prelude, 3 loop passes, coda), output head |
| Serving | `decodrs-sched/src/ink.rs` (`InkBatch: BatchForward`), `decodrs-server/src/sched_ink.rs` | the existing scheduler (prefix tree, checkpoints, admission); the server picks the model by architecture at every `-np` (`--backend gpu`: one card, `gpu2`: a replica per card with the existing router, `cpu`: scalar backend) |
| Chat | `decodrs-chat` (`InklingFormat`, parser, tool calls) | template rendering bit-equal to the reference server (`templates.json`); reasoning effort levels none/minimal/low/medium/high/max; `--reasoning off` = level none |

### Rows

A pass is a list of rows `(sequence, position, token)`; rows of one sequence are contiguous and in
order. Every op takes all rows; a row's result depends only on its own inputs and its own
sequence's state, never on what else is in the pass or how a prompt was cut into passes. A
single-sequence evaluation is the case of one span; `-np 1` runs the same pass.

### Memory plan

One pool of 8 MiB **units** (`batch/layout.rs`). A **page** = one unit = 256 positions of the 8
full-attention cache slots (K and V, f16); full-attention rows are prefix-pure (no RoPE, `tau`
touches only q), so pages are shared between sequences by reference. A **state slot** = 26 units
(208 MiB): the 40 sliding cache slots as per-sequence rings of 1,280 positions (window 1,024 plus
one pass of up to 256 rows) and the conv history of all 48 slots (3.8 MB). That is exactly the
scheduler's existing contract (pages + state slots from one budget, checkpoints where requests
branch, a fork copies a slot and shares pages), so `decodrs-sched` is unchanged.

Considered and not built: a separate pool of sliding pages released as the window moves, with a
conv checkpoint at every page boundary. A fork point needs the last 1,023 sliding rows anyway (4
pages of 42 MB), so pinning sliding pages per boundary costs as much as a ring per checkpoint and
gains nothing with a scheduler that checkpoints where requests branch.

One 3090, as the server reports it at start-up:

| item | size |
|---|---|
| weights on the device | 16,801 MiB |
| pool (what is left, less 512 MiB) | 6,112 MiB = 764 units |
| a page (256 positions) | 8 MiB = 32 KiB per position |
| a live sequence or checkpoint (state slot) | 208 MiB |
| a 65,536-position sequence, nothing shared | 2,256 MiB (2 fit) |
| sequences of 4,096 positions, nothing shared | 18 |

`-c` sets the context per sequence (65,536 tested at start-up and in agentbench; no sequence in
the tests went past 10,300 positions).

### Launches

Per layer visit (`batch/layer.rs`): mix + norms, projections + small linears, attention prep,
attention, attn_output, conv + residual, mix + ffn norm, router, experts gate/up + situ, experts
down, MoE sum + conv + residual = 11 ops; on looped visits (24 of 48) also the message mix and the
two controller calls. 605 op calls per pass (some ops are more than one kernel launch; the
op count is what the profiler counts).

## 2. Correctness evidence

### On the CPU backend (bit for bit where it should be)

`decodrs-model/tests/inkling_batch.rs`, a tiny random `inkling2_loop` GGUF with every feature on
(loop passes, sliding and full slots, more tokens than the window, a relative extent shorter than
the context, `tau > 1`, static and dynamic conv taps, NVFP4 and Q8_0 experts, BF16 small linears):

* the pass against the reference (`F16Cache`): max logit difference 2.6e-3 over 60 positions,
  expert selections identical at every slot (weights scaled by 0.1: with full-size random weights
  the tiny network amplifies f64-vs-f32 accumulation differences that straddle an f16 rounding
  boundary chaotically);
* a row in a mixed pass vs the same sequence alone, cut differently: bit-identical;
* forks at a page boundary and inside a page vs the sequences alone: bit-identical;
* the scheduler over `InkBatch` (`decodrs-sched/tests/ink.rs`): every request generates the tokens
  it generates alone, with shared prefixes, checkpoints, forks, admission and eviction.

The same tests pass on the device (`DECODRS_INK_BACKEND=nv`): row independence and forks bit for
bit (forks run with `shared_keys` > 0); against the f32 reference the device drifts about 1 % per
layer on the random model (int8 activations), so that comparison only reports there.

### On the real file (device gates, `inkling_batch_real.rs`)

Against the reference llama-server's top-20 (`fixtures/inkling2/reference.json`, GPU oracle), 11
prompts from 1 to 10,000 tokens, all evaluated in shared passes; logits read back dense.

| prompt | head max abs d / mean abs d, device | CPU reference (plain f32) |
|---|---|---|
| p1_one_token | 0.018 / 0.007 | 0.038 / 0.012 |
| p10_english | 0.126 / 0.065 | 0.115 / 0.052 |
| p100_prose | 0.368 / 0.057 | 0.256 / 0.066 |
| p100_code | 0.216 / 0.208 | 0.567 / 0.352 |
| p700_prose | 0.217 / 0.159 | 0.207 / 0.152 |
| p700_chat | 0 / 0.262 (*) | 0 / 0.189 |
| p1500_prose | 0.485 / 0.155 | 0.177 / 0.074 |
| p1500_code | 0 / 0.119 | 0 / 0.127 |
| p5000_prose | 0.294 / 0.154 | not run |
| p10000_prose | 0.361 / 0.184 (top-1 at a near-tie) | 0.469 / 0.141 |
| p10000_chat | 0 / 0.589 (*) | not run |

(device at 9e17ce3; "head" = tokens with reference log-probability above -6; (*) the top token has
probability ~1 and the other 19 sit below -15, where the mean says nothing.)

**Tolerances and why.** The CPU reference's gate against the oracle is head 0.15 / mean 0.08, but
the CPU reference itself misses it on 5 of the 8 short prompts, llama.cpp's own CPU backend differs
from its GPU backend on these prompts by up to 0.61 / 0.32 with an argmax flip at a 0.02 near-tie
(measured by the architecture agent), and the device against the CPU reference directly is at
worst 0.35 / 0.30 (plain f32) and 0.28 / 0.40 (ggml-style int8 rounding). The device deltas are
rounding of the size the oracle has itself. Device gates: top-1 equal to the oracle (or a
near-tie: top-2 gap < 0.1), head <= 0.8, mean <= 0.3 against the oracle, head and mean <= 0.5
against the CPU reference.

**Greedy, 300 tokens** (5 fixtures): every prompt follows the reference until a near-tie (top-2
gap < 0.1 in the reference's distribution or ours), then diverges; identical alone and with all 5
sequences decoding in the same passes. At 9e17ce3: p700_chat step 37, p1500_prose 30, p100_code
40, p10_english 49, p10000_chat 78.

**Reproducibility and sensitivity.** What holds:

* For a given build, results are bit-reproducible: logit fingerprints (FNV over the f32 bits of
  the 11 dense rows) of one binary at 11:12 and 12:13 are identical.
* A row does not depend on its pass. The same prompts give the same bits evaluated 11 together,
  2 together or alone, and cut into chunks of 256, 16, 7 or 1 rows. Tiny-model forks are
  bit-identical to sequences alone.

What does not hold is invariance to rounding. This model is very sensitive to the last bit:

* Glue b5e6d07 changed only how the depth mix applies 1/n (a host-computed reciprocal times
  the sum, instead of a division). That changed all 11 fingerprints, p1_one_token included.
* The top-20 log-probabilities moved by 0.1-0.2, p10000_prose's top token flipped at a
  near-tie, and every greedy divergence step moved (p100_code from step 14 to 40).
* The cause is near-tied 8th experts flipping in the router and the change propagating through
  48 layer visits.

So any kernel change that alters rounding moves outputs within the stated band, exactly as
llama.cpp's CPU and GPU backends differ from each other. Merges that should not change bits are
checked by fingerprint: kern 6fa3feb and attn 941e76c gave identical fingerprints.

One event is not explained. Before about 09:45 the device gave a different, internally stable
result set: p100_prose head 0.64 instead of 0.51, and greedy p100_code diverging at step 82
instead of 14. The sensitivity above makes a one-ulp change anywhere a sufficient cause, but the
observed facts do not point at a merged commit:

* no source changed;
* a binary built at 09:08, before the shift, gives the new set when run after it.

Also ruled out: environment knobs, pool size and contents, host thread count, the model file,
JIT, and `top_candidates` (the gates read dense rows). No traces of the first period were kept,
so the op that moved is not known.

## 3. Performance (one RTX 3090)

`.claude/skills/gguf-port/scripts/bench_openai.py`, single stream, client side, 200 generated
tokens, median of 3, the reference's prompt file (`/data/cache/bonsai/inkling-ref/ref.json`);
prompt token counts match. Agentbench: `bench/agentbench.py` on the reference trace (generated for a 12.6K-token
prefix, about 12.0K by this tokenizer, a lead and 6 subagents, 34 requests), server `-np 8 -c 65536`.

| | llama.cpp (reference) | decodrs, first correct (44faa62) | decodrs, tuned (9e17ce3) | ceiling |
|---|---|---|---|---|
| prefill, 91 tokens | 373 tok/s | 1,186 | 1,260 | |
| prefill, 2,075 tokens | 1,386 | 2,003 | 2,064 | |
| prefill, 8,219 tokens | 1,558 | 1,853 | 1,900 | |
| decode, single stream | 78.4 / 75.9 / 74.2 | 108.0 / 105.6 / 104.0 | 115.8 / 112.8 / 111.0 | 220 (bandwidth) |
| decode, 8 rows per pass (`ink_bench`) | | 443 tok/s summed | 461 | |
| agentbench wall time | 103.3 s, 100.6 s (`-np 8`) | 41.2 s | 40.4 s | |
| agentbench ttft p50 / p95 | 4.9 / 41.3 s | 1.31 / 2.83 s | 1.24 / 2.74 s | |
| agentbench decode p50 per stream | 27.3 tok/s | 45.0 | 42.6 | |

Ceiling: a decoded token reads 3.76 GB (per layer visit 28.4 MB of Q8_0 attention matrices, 35.8
MB of 8 NVFP4 experts or 67.7 MB of 8 Q8_0 experts on layers 20-23, the 1.2 MB f32 router; 44 + 4
visits; the 492 MB output head); at the card's measured 828 GB/s that is 4.5 ms, 220 tok/s. The
tuned pass reaches half of it. No prefill ceiling was derived.

### Where a decode pass goes (9e17ce3, depth 512, a sync after every op)

| op | 1 row: ms (us/call) | 8 rows: ms |
|---|---|---|
| experts gate/up + situ (48) | 1.95 (40.6) | 5.05 |
| q, k, v, gate, rel + sink + conv taps (48) | 1.80 (37.6) | 2.10 |
| experts down (48) | 1.25 (25.9) | 2.87 |
| attn_output (48) | 0.81 (16.8) | 0.98 |
| attention, sliding (40) / full (8) | 0.73 / 0.30 | 1.38 / 0.34 |
| router (48) | 0.60 (12.5) | 0.82 |
| output head (1) | 0.57 | 0.58 |
| controllers: q/k/v in one call (24), ffn (24) | 0.53 / 0.40 | 1.06 / 0.60 |
| attention prep (48) | 0.42 (8.7) | 0.44 |
| conv + residual, attn and MoE (96) | 0.76 | 0.81 |
| depth mixes, 6 kinds (120) | 1.23 (~10.5) | 1.24 |
| total | 11.4 (8.94 without the syncs) | 18.8 (17.36) |

At one row about half of the pass is fixed per-launch cost: the glue ops (mix, conv, prep,
router, controllers) each take 8-22 us whatever their work. The next levers are fewer launches
per visit (mix into the following projection, router into the FFN mix, conv into attn_output's
epilogue) and the expert products at 8+ rows.

### Kernel work (the agents' ledgers)

* Weight kernels (`port/inkling2-kern`): few-row kernel `q_mv` (CTA per tile and expert, K split
  over warps, activations staged with cp.async, rounded in the kernel); tensor-core path for many
  rows with experts grouped by a device counting sort and 8/16/32/24-pair tile variants; ue4m3
  scales from a shared-memory table; `linear_q_many` (several products per launch), head on the
  tensor cores from 8 rows; fused experts + situ and projections + small linears. Measured at 1
  row: attn_q 12.4 us (73 % of the 828 GB/s ceiling), attn_output 78 %, the head 874 GB/s. Race
  fix 6fa3feb (a warp barrier in the activation staging; racecheck clean).
* Attention (`port/inkling2-attn`, `kloop-ink-attn/ledger.tsv`): kept one launch with absolute
  chunks of 128/512 keys and tiles of 4 rows (-33 %, -72 % at depth), a one-row variant (-7 %),
  fence-held K loads (-11 %); reverted loading 32 V rows at once (+8 %, register pressure),
  L2 prefetch (+30 %), cg loads (+6 %), an 8-row variant (+15 % at depth); `shared_keys` (shared
  prefix chunks read once) kept at -3.6 % on its own bench.
* Glue (`port/inkling2-glue`, `kloop-ink-glue/ledger.tsv`): kept unrolled dots and small/big
  variants (-34 %), controllers batched three per call (control at 256 rows 127 -> 106 us), wide
  router and controller-down dots for many rows; reverted 4-row tiles and 16-warp variants.

## 4. Integration results (port/inkling2 at fa818ca)

Measured by the PM on the merged branch. It contains this port, verified uploads (1c777e4), the
determinism harness, an attention warp barrier and `gpu_memtest`.

### Tests

* `cargo test --workspace`: 365 passed, 0 failed (75 binaries).
* First-model GPU regression (`DECODRS_MODEL` tests): 242 passed, 0 failed.
* decodrs-gpu release tests: 128 passed, 0 failed.
* Inkling device gates: `inkling_batch` 4/4, `inkling_batch_real` 4/4.
  * Run them with `--test-threads=1`.
  * In parallel, each test loads the 16.8 GiB model and they fail with out-of-memory on one card.

### Agentbench (same trace: a lead and 6 subagents, about 12.0K shared prefix, 34 requests)

Two runs per server. For the decodrs servers the second run started with the first run's cache
still in the pool, under a different salt.

| server | wall time | ttft p50 / p95 | decode p50 per stream | prompt tokens evaluated |
|---|---|---|---|---|
| llama.cpp, one card, `-np 8` (8 x 20,480) | 103.3 s / 100.6 s | 4.9 / 41.3 s, 3.9 / 42.0 s | 27.3 tok/s | 86,332 |
| llama.cpp, two cards (layers split), `-np 8 -c 262144` | 454.3 s / 453.9 s | 9.05 / 104.6 s | 1.6 tok/s | 86,362 |
| decodrs, one card, `-np 8 -c 65536` | 40.5 s / 60.0 s | 1.21 / 2.78 s, 3.78 / 9.43 s | 42.6 / 39.6 | 34,775 / 65,075 |
| decodrs, two cards, `--backend gpu2` | 31.4 s / 36.4 s | 0.49 / 2.49 s, 0.48 / 6.83 s | 75.6 / 74.3 | 34,020 / 38,925 |

* **llama.cpp on two cards** was far worse than on one. That configuration was not investigated
  or tuned, so one card is llama.cpp's better base here.
* **decodrs one card, second run:** it entered with a pool full of the first run's sequences
  and evaluated nearly twice the prompt tokens (65,075 against 34,775). Eviction under memory
  pressure costs prefix reuse on a 6.1 GiB pool. Not investigated further.
* Raw files: `/data/cache/bonsai/inkling-ref/agentbench/*.json`.

### opencode writing the game

Same task as section 11 of `docs/agentic-serving.md` (`bench/opencode_game`). One run each.
The agents take different paths, so the work differs between runs.

| server | wall time | requests | tokens generated | prompt tokens evaluated | decode per request min / median / max | outcome |
|---|---|---|---|---|---|---|
| llama.cpp, one card, `-np 4` (40,960 per slot) | 1,567 s | 82 | 98,719 | 245,634 | 12.0 / 48.8 / 67.5 tok/s | game complete; one completion hit the 16,384 cap |
| decodrs, one card, `-np 8 -c 65536` | 381 s | 47 | 39,577 | 50,604 | 18.9 / 64.5 / 106.3 tok/s | game complete |
| decodrs, two cards, `--backend gpu2 -np 8 -c 65536` | 238 s | 43 | 29,098 | 45,204 | 30.4 / 81.8 / 107.8 tok/s | game complete |

* decodrs generated 103.9 tok/s over the run on one card and 122.5 on two.
* Seconds with k requests in flight, one card: 0: 18, 1: 248, 2: 62, 3: 16, 4: 25, 5: 12; two cards:
  0: 1, 1: 184, 2: 17, 3: 5, 4: 23, 5: 7. Most of each run has one request in flight (the lead
  agent), so the second card helps mainly while the four subagents run.
* The games (one per run; `/data/cache/bonsai/gamebench-inkling-1card`, `-2card`, `-llamacpp`):
  5 modules each, about 500 lines of JS, `node --check` clean; the two decodrs games ran 20,000
  frames under a stubbed canvas without an exception. None was viewed or played in a browser.

## 5. Reliability findings

* **Shared-memory races.** compute-sanitizer racecheck found two warp-level write-after-read
  hazards: in the Q-format activation staging and in the attention online-softmax maximum. Both
  are fixed with `bar.warp.sync`. Neither was shown to have changed a result.
* **Determinism harness** (`examples/ink_hash`): 438 op-output hashes per run, 278 fresh
  processes, run under load and with moved addresses.
  * Every Inkling device op is a pure function of its inputs, except `top_candidates`.
  * `top_candidates`: the size and order of the returned superset depend on call history. The
    exact top-k does not, and the sampler sorts and truncates.
* **Weight bits changed in device memory.** Three runs saw a weight buffer on GPU 1 change while
  resident.
  * One was captured exactly: a 722 MB Q8_0 expert bank was correct by read-back right after
    upload. Later one bit was cleared at byte 12,763,555 (0xBD to 0xB9), with the card at 75 C.
    The RTX 3090 has no ECC.
  * Afterwards a 24-minute pattern test of 18 GiB on GPU 1 (`examples/gpu_memtest`, 3,510 GiB
    verified, 62-70 C) found no flip. The rate and conditions are not established.
  * GPU 0 was not tested.
* **Mitigation built: verified uploads.** Each weight buffer is read back and compared after
  upload, retried, and a mismatch fails loudly.
  * Costs 3.5 s at load. On by default for Inkling; `DECODRS_VERIFY_UPLOAD=0` turns it off.
  * It catches a bad transfer, not a flip that happens later. Periodic re-verification of
    resident weights is not built.
* **The 09:45 shift** (section 2) remains unexplained. One hypothesis fits it and is untested: a
  flipped bit in the host page cache of the model file. The file's sha256 was correct when
  checked at about 13:40.

## 6. Not supported, not measured

* Not supported: image or other media input (`inkling_split_media` upstream), the MTP / DSpark
  draft head (`dspark-Inkling-2-Mini-Q8_0.gguf`) and any drafting (`BatchCaps::draft` is false),
  a reasoning-off switch stronger than effort level `none` (the model still writes a short
  thinking block at level 0: "17*23" takes 55 tokens at none, 72 at max).
* Not measured:
  * contexts past 10,300 positions on the device;
  * why eviction under memory pressure cost the second one-card agentbench run its prefix reuse;
  * a prefill bandwidth or compute ceiling;
  * opencode more than once per server;
  * llama.cpp's two-card configuration beyond one setting;
  * the game in a browser;
  * whether GPU 0 has the bit flips seen on GPU 1, and how often they happen on either card.
* Unexplained: the 09:45 result shift (sections 2 and 5).
