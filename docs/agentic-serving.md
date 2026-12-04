# Agentic serving for decodrs: batched passes, a scheduler and a shared prefix cache

Status: design, 2026-12-02. Target model: Ternary-Bonsai-2-27B (`qwen35`) on the RTX 3080 (10 GB).
Sections 1-9 are the design as written for the 3080; section 10 is what was then built and
measured on two RTX 3090s. Nothing here was built when the design was written. Kernel work starts only after the Gemma 4 port has merged; the
pure-logic parts and the benchmark (phase 0) do not touch kernels and can start now.

## 1. What we are optimising for

A coding harness that runs subagents sends traffic with four properties:

- **Shared prefixes.** Every subagent starts from the same system prompt and tool definitions
  (10-20K tokens), then diverges.
- **Bursts.** Several subagents ask at once, then go quiet while their tools run.
- **Returning sessions.** A subagent comes back with its earlier conversation plus one tool result.
- **Short outputs.** Mostly tool calls of tens to a few hundred tokens.

The measure of success is the **wall time of the whole task** and tokens per second summed over
all subagents, not single-stream speed. Single-stream speed must not get worse.

Out of scope here: grammar-constrained output, eviction policy beyond the minimum needed for
correctness, more than one GPU, and other models (section 8 says what carries over).

## 2. What exists today

- `ModelEngine` holds one `Session` behind a mutex. A second request waits for the first.
- `Forward` is one sequence: `eval` appends tokens at `n_past`.
- The key/value cache is one contiguous array per attention layer, indexed by absolute position.
- A snapshot is a device copy of the recurrent state (156.9 MB). It shares the key/value rows
  below its position with the live sequence and goes stale if they are overwritten.
- `Session` already plans snapshots at the places agent traffic branches (after the system
  prompt, at the prompt end, at the last message boundary, every 4,096 tokens) and resumes a new
  prompt from the deepest usable one. That policy is kept; this design changes what a snapshot
  costs and lets several sequences be live at once.
- Kernels: decode evaluates one or two columns per weight read (the second is the drafted
  token); prefill evaluates up to 256 tokens of one sequence per pass.

## 3. The memory budget decides the design

From `crates/decodrs-model/src/gpu.rs` (measured to about 1 MiB on this card):

| Item | Size |
|---|---|
| Weights with the draft head | 5.66 GB + 0.36 GB |
| Recurrent state, per live sequence or checkpoint | 156.9 MB |
| Key/value cache, per token | 65.8 KB (16 layers x K and V x 1024 f16), + 4 KB for the draft head |
| Activation arena | about 0.39 MB per row in a pass |

With 9.0 GB free and 300 MiB reserved, today's largest single context is about 40,000 tokens.
That is the whole pool: **about 40,000 tokens of cache shared by all sequences, and each live
sequence or checkpoint costs another 2,400 tokens' worth of memory.**

Consequences:

1. Without sharing, six subagents with a 15K-token prefix each do not fit (90K tokens). With the
   prefix stored once they need 15K + 6 x private tokens + 6 states (14,400 token-equivalents):
   that fits at about 1,500 private tokens each and not at 3,000. **Sharing is what makes
   concurrency possible at all on this card**, not only what makes it fast, and admission still
   has to budget memory per request.
2. Checkpoints are expensive. A radix tree with a checkpoint at every node is not affordable;
   checkpoints go only where requests really branch.
3. A smaller cache element is the next lever after this design: the original server ran this
   model with a 4-bit cache. An 8-bit cache would double the pool. It needs attention-kernel
   work and a quality check, so it is listed under phase 3, not assumed.

## 4. Item 1: several sequences in one pass

### The row model

A pass evaluates `R` **rows**. A row is one token of one sequence at one position. Today a
decode pass has 1-2 rows of one sequence and a prefill pass up to 256 rows of one sequence. The
new pass mixes rows of different sequences.

Operations fall into three classes:

| Class | Operations | What changes |
|---|---|---|
| Row-independent | ternary linears, Hadamard, norms, gated folds, residual adds, output head | Nothing in the maths: `R` columns are `R` columns. Needs kernels that are good at `R` = 3-16, between today's two regimes |
| Position-dependent | RoPE | Position per row instead of `base + i` |
| Sequence-dependent | attention, the gated-delta-net update, the causal convolution | Each row reads and writes its own sequence's state. Rows of one sequence must be processed in position order |

### Interface

A new trait beside `Forward` (which stays, as the single-sequence view used by tests and tools):

```rust
pub struct SeqId(pub u32);

pub struct RowsIn<'a> { pub seq: SeqId, pub tokens: &'a [u32], pub want_logits: bool }

pub trait BatchForward: Send {
    fn caps(&self) -> BatchCaps;                       // max rows per pass, page size, state bytes
    fn seq_create(&mut self, from: Option<CheckpointId>) -> Result<SeqId, String>;
    fn seq_drop(&mut self, seq: SeqId);
    fn n_past(&self, seq: SeqId) -> usize;
    /// One pass. Each entry appends its tokens to its sequence. Returns the logits after the
    /// last token of every entry that asked for them. A sequence appears at most once.
    fn eval_batch(&mut self, rows: &[RowsIn]) -> Result<Vec<(SeqId, Logits)>, String>;
    fn checkpoint(&mut self, seq: SeqId) -> Result<CheckpointId, String>;
    fn checkpoint_drop(&mut self, id: CheckpointId);
}
```

Drafting stays inside the implementation: a decoding sequence may get a second, speculative row.
Whether it does is a scheduler policy (section 5), because the draft row competes with other
sequences' real rows once the pass is no longer limited by memory bandwidth.

### The correctness rule

**A sequence's output must not depend on what else is in the pass.** Otherwise results change
with load and no test can pin them down.

Today the linears switch arithmetic by row count: under 4 rows they are exact f32, from 4 rows up
they round the input activations to 16-bit fixed point for the integer tensor cores. A decode row
that lands in a pass of 6 would then compute differently from the same row alone. So the regime
must be a property of the row, not of the pass: decode rows always take the exact path, prefill
rows always take the fixed-point path, whatever the mix. That is the main constraint on the
kernel work, and it is why an exact kernel for 3-16 columns is needed rather than reusing the
prefill kernel at small sizes.

### Kernel work (after the Gemma port)

1. Exact ternary mat-vec for `R` = 3-16 columns. `ptq_matvec2` is the starting point; the Q6_K
   draft kernels already go to eight columns.
2. Attention that reads each row's cache through a page table (section 6).
3. Gated-delta-net and convolution kernels taking a state pointer per sequence.
4. RoPE with a position per row; device-side arg-max and top-k per row.
5. A pass that mixes exact decode rows with fixed-point prefill rows of other sequences.

### What to expect, and what must be measured first

Decode is limited by reading the weights (about 330 of the card's 673 GB/s today), and one read
can serve several rows, so total throughput should rise with `R` until arithmetic becomes the
limit. Where that happens is not known. The original server on this card reached 2.4x total
throughput at six streams. **Before any kernel is designed, measure the pass time of the existing
kernels at `R` = 1, 2, 4, 8, 16** (the `bench` example times them at 1 and 256 rows today and
needs the sizes in between); that curve says how much there is to win and sets the default cap on rows per pass.

### Measured: the exact regime saturates at two rows, a fixed-point regime does not

(2026-12-02, this card, real model, branch `serving/fixed-point`; `examples/multi_seq.rs`,
`examples/fx_quality.rs`, `bench -- fx`; host load 2-6.)

The exact multi-row kernel stops being limited by memory at two rows: from the third row each row
costs about 4.9 ms per pass in shared-memory table lookups, and the pass saturates near 165 tok/s
summed. The fixed-point arithmetic of the prefill path costs about 0.6 ms of linears per extra
row, but its kernel (`ptq_s4`) was built for 256-token chunks and had a floor of 22 ms per pass at
any row count. A small-row kernel with the same arithmetic, bit for bit per row
(`kernels/ptq_fx.ptx`), removes the floor:

| Rows R | exact: ms/pass, summed tok/s | fixed point: ms/pass, summed tok/s |
|---|---|---|
| 1 | 13.9, 72 | 14.5, 69 |
| 2 | 18.0, 111 | 15.9, 126 |
| 4 | 27.9, 143 | 18.2, 220 |
| 8 | 48.8, 164 | 23.3, 344 |
| 12 | 71.9, 167 | 33.3, 360 |
| 16 | 97.2, 165 | 37.4, 428 |

Every row of every pass is bit-identical to the same sequence evaluated alone in the same
regime. Single-stream decode with the draft head, which is how the server decodes, is 11 %
FASTER in the fixed-point regime (97 / 87 / 95 / 81 tok/s exact against 109 / 97 / 106 / 91 on
four prompts), because the `[token, draft]` pass has two rows; without drafting it is 4-5 %
slower.

Quality: over eight prompts and 2,481 greedily generated tokens the two regimes produced the
same tokens everywhere, with the same draft acceptance; teacher-forced, the log-probability of
the exact pass's top token moved by 1e-5 on average and 3e-4 at most. Both regimes are 1.7e-2
(mean over the recorded top-20) from the original server's log-probabilities, which is that
server's own 8-bit activation noise; they differ from each other by 3e-4.

What a 16-row fixed-point pass is made of (41 ms with a sync after every op): ternary linears
20.2, the gated-delta-net state 9.8 (every row reads and writes its 157 MB of state per pass: a
bandwidth cost no kernel removes), attention 4.3 (one launch per sequence and layer, at tiny
contexts here), the dense gate projections 2.8, norms and folds 2.5.

So the rule above stays, with one change: **the regime is a property of the server, not of the
row count.** `Backend::set_fixed_point` / `DECODRS_FIXED_POINT=1` selects it; prefill is
unchanged in both.

## 5. Item 2: the scheduler

One engine thread owns the device. Requests arrive on a queue; each has a sequence, tokens still
to prefill, and a sampler. The loop builds one pass at a time:

1. **Decode rows first.** Every sequence that is generating gets its row. Short outputs dominate
   this workload and each waiting client is a subagent that cannot proceed.
2. **Draft rows** for decoding sequences while the pass is under the bandwidth-bound row count
   measured in section 4; none above it.
3. **Prefill rows** fill the rest of the pass, up to a row cap, oldest request first, in chunks.
   When nothing is decoding, prefill takes whole 256-row passes as today.
4. A request whose prompt extends a prefix another request is prefilling right now **waits for
   that prefix** and then forks from it, instead of computing it twice. Bursts of subagents with
   the same system prompt are exactly this case.

Admission is by memory: a request starts only if a state slot and the pages it needs are free or
can be evicted; otherwise it queues. Cancellation (client gone, stop string) frees the sequence's
rows at the next pass boundary. Counters per request: queue time, cached tokens, time to first
token, tokens per second.

`Engine::generate` keeps its signature: it submits to the queue and blocks on a channel, so the
HTTP layer does not change. The single-request case produces the same passes as today.

The scheduler is pure logic over `BatchForward`. It is developed and tested against a fake
model, with no GPU.

## 6. Item 3: the shared prefix cache

### Paged key/value cache

The cache becomes a pool of fixed-size **pages** (256 positions; 16.8 MB across all layers). A
sequence is a **page table** (a list of page ids), a recurrent state slot, and `n_past`.

- A full page is immutable and shared by reference count.
- A fork copies the partly filled last page (at most 16.8 MB) and shares the rest.
- A page is freed when no sequence or checkpoint refers to it.

The attention kernel reads positions through the page table. That is the one kernel change the
prefix cache needs; everything else is host-side bookkeeping.

### Checkpoints and the prefix tree

The recurrent layers cannot be rewound, so a sequence can only be forked at a position where its
recurrent state was saved. A **checkpoint** is that saved state (156.9 MB) plus a page table and
the token prefix. The prefix tree is a radix tree over token ids whose nodes are checkpoints.

- **Lookup:** the deepest checkpoint whose tokens are a prefix of the prompt. Fork from it,
  prefill the rest.
- **Where to checkpoint:** the existing `Session` plan (system prompt end, prompt end, last
  message boundary, every 4,096 tokens), plus one new rule: when two live requests share a prefix
  that has no checkpoint, the scheduler makes one at the point they diverge.
- **A finished request** leaves its state as a checkpoint at its end, so the same subagent's next
  turn continues from it. This replaces today's "live state".
- **Eviction:** the checkpoint that saves the fewest prompt tokens goes first. A checkpoint
  saves the tokens between the nearest checkpoint above it and itself (what a request resuming
  from it would evaluate again), and its worth is that saving on top of the eviction floor at
  its last use; each eviction raises the floor to the victim's worth (GreedyDual). So a prompt
  end one token past another checkpoint goes before the trunk of a shared system prompt, and
  what a finished session left behind is overtaken by the checkpoints made since, once the
  pool has given up as many tokens as it saves. Pages follow their reference counts.
  (First version: classes by checkpoint kind, then least recently used. Measured on a pool
  one agentic run had filled, the next run evaluated 48% more prompt tokens than the first:
  Chunk checkpoints with a deeper checkpoint, the trunk every request of the run resumes
  from, went before the finished run's leaves.)
- **Budget:** state slots and pages come from one pool. The allocator trades them: each
  checkpoint held costs 2,400 tokens of cache.

For a model with no recurrent layers the state is zero bytes and a checkpoint is only a page
table, so the same tree works with far more nodes.

## 7. Plan

| Phase | Work | Needs the GPU kernels? | When |
|---|---|---|---|
| 0 | Workload benchmark (`bench/agentbench.py`): replay a multi-subagent session against any OpenAI-compatible server | No | Now |
| 0 | `crates/decodrs-sched`: page allocator, prefix tree, scheduler, `BatchForward`, all tested against a fake model | No | Now |
| 0 | Baselines: today's decodrs-server and the original server with `-np N` on the workload; pass time against row count for the existing kernels | Measurement only | When the GPU is free |
| 1 | Batched pass in `GpuModel`: exact 3-16 column linears, per-sequence state, per-row RoPE and sampling | Yes | After the Gemma port |
| 2 | Paged attention; `GpuModel` implements `BatchForward`; the server uses the scheduler | Yes | After phase 1 |
| 3 | Draft policy tuned on the workload; 8-bit or 4-bit cache; grammar-constrained tool calls | Partly | Later |

Acceptance for phases 1-2:

- Every sequence's tokens are identical to the single-stream server's at temperature 0, for any
  mix of concurrent requests.
- Single-stream decode and prefill no slower than today (93 / 92 / 89 tok/s decode, 850 / 1,262 /
  1,241 tok/s prefill at 83 / 2,066 / 8,210 prompt tokens).
- On the workload benchmark with a 15K-token shared prefix and six subagents: the shared prefix
  is computed once, requests that do not fit in memory queue instead of failing, and total task
  time beats both baselines.

## 8. Other models

The scheduler, the page allocator and the tree are model-independent. A pure attention model
(such as Gemma 4) has no recurrent state, so checkpoints are free and forking at any page
boundary is possible; its sliding-window layers need only the last window of pages per sequence.
The batched kernels are per weight format.

## 9. Open questions

1. Where does a decode pass stop being bandwidth-bound: at 4 rows, 8, 16? Answered: exact at
   two rows; fixed point is not bandwidth-bound at any row count (section 4, "Measured").
2. Is exact arithmetic for all decode rows affordable at 8-16 rows, or does the rule in section 4
   need a fixed-point decode regime that is used always, including single-stream? Answered: it
   is not affordable (165 tok/s summed at any row count from 8), and a fixed-point regime used
   always costs nothing measurable in quality and is faster single-stream with drafting. Open:
   a 9..16-row pass costs 7 ms more than an 8-row one at once (second fragment), and the
   per-sequence attention launches and the recurrent state traffic are now half of a 16-row pass.
3. Page size: 256 positions matches the prefill chunk; smaller pages waste less on forks but
   lengthen page tables.
4. How many checkpoints does real harness traffic need? The benchmark's recorded traces answer
   this.
5. Should a returning session's checkpoint be dropped early when memory is short, paying a
   re-prefill, or should new requests queue?

## 10. RTX 3090s: what is built and measured (2026-12-02, branch `serving/agentic-3090`)

Two RTX 3090s (24 GB, 82 SMs each, PCIe 4.0 x8). Everything below is measured on this
machine with the real model; host load 2-6 from other work. The branch also carries the
3090 single-sequence work (`docs/dual-3090.md`).

### Built

| Piece | Where | State |
|---|---|---|
| Attention through a page table | `kernels/attn2.inc`, `attn_mma.inc` (shared source, `_pg` entries), `nv/paged.rs`, `Backend::attention_paged` | Bit-identical to the contiguous kernels; the original entries expand to the same PTX |
| Pool of pages and state slots, page tables, forks | `decodrs-model/src/gpu/batch.rs`, `batch_seq.rs` | Any mix of pages and slots within the budget fits |
| The pass over rows of several sequences | `gpu/batch_pass.rs` | Decode rows batched (`*_rows` kernels), prompt entries per sequence |
| Attention that reads a shared prefix once | `kernels/attn_mma.inc` (`attn_mma_ck`), `attn_chunk.ptx`, `Backend::attention_shared` | On by default in the server (`--no-shared-attention` turns it off) |
| `BatchForward` on the device | `decodrs-sched/src/gpu.rs` (`GpuBatch`) | No drafting yet (`BatchCaps::draft` false) |
| Server on the scheduler | `decodrs-server -np N` (`src/sched_engine.rs`) | `-np 1` is today's single-request engine, unchanged |
| Two cards | `--backend gpu2 -np N`: a replica and a scheduler per card, a router, prefix mirroring | See "Two cards" |
| Server switches | `--route balance\|affinity`, `--no-mirror`, `--mixed-rows N` (default 128), `--no-shared-attention` | |

**Arithmetic.** The serving passes run in the fixed-point regime with per-row glue
(`set_fixed_point`, `set_rows_exact`). Prompt rows take the tensor-core attention kernel *at
every row count* (it gives a query the same bits whatever else is in the launch:
`tests/paged.rs`). Decode rows take the decode kernel while their sequence has at most
1,024 positions; beyond that their key range is cut into chunks of 1,024, each chunk's
partial softmax is computed on the tensor cores and the chunks are merged in order (with
`--no-shared-attention`: the decode kernel at every length). So a row's result depends on
its sequence and its kind only.

**Shared reads.** Chunks that lie in pages several sequences share are computed in one
launch for all of them: the keys and values of a shared prefix are read once per pass, not
once per sequence. A chunk's record depends on the row's query and the chunk's keys only,
so the row's bits do not depend on who shared the launch (`tests/paged.rs`: rows sharing
0, 1 and 3 chunks against the same rows alone). Checked: mixed passes equal sequences alone bit for bit, forks
included (CPU and NVIDIA backends, `decodrs-model/tests/gpu_batch.rs`); the scheduler over
the adapter gives every request the tokens it gets alone (tiny model on the CPU backend,
where it also equals the single-stream `Session`; real model on the device with eight
overlapping requests on a 700-token shared prefix, `decodrs-sched/tests/gpu.rs`).

Against the single-request server (exact regime, exact-score decode attention, drafting):
16 prompts of about 600 to 1,800 tokens, 200 greedy tokens each. All 3,215 generated tokens
are the same from the single-request server with and without drafting, from the scheduler
with per-sequence attention, and from the scheduler with shared attention. That is one
small set of prompts, not a guarantee: the regimes differ in rounding (section 4).

**A latent kernel fault found on the way.** `attention_g2` multiplies stale shared memory by
a zero key element for head dims below 256; when the stale words hold inf or NaN the
result is NaN. Only shapes with head dim below 256 are exposed (the tiny test models, not
this model). The paged entry stores zeros there; the unpaged kernel is unchanged and still
exposed.

### Measured: rows per pass (question 1)

`examples/multi_seq.rs` (the experiment of section 4, contiguous caches, contexts under 100
tokens), summed tokens per second:

| Rows R | 3080 exact | 3090 exact | 3080 fixed point | 3090 fixed point |
|---|---|---|---|---|
| 1 | 72 | 75.5 | 69 | 69.0 |
| 2 | 111 | 119.4 | 126 | 126.2 |
| 4 | 143 | 152.2 | 220 | 219.7 |
| 8 | 164 | 175.0 | 344 | 352.3 |
| 12 | 167 | 180.2 | 360 | 371.2 |
| 16 | 165 | 174.2 | 428 | 443.4 |

The 3090 is 2-7 % faster. The conclusions of section 4 hold: exact saturates near 175
tok/s, the fixed-point regime does not saturate up to 16 rows.

**Launch geometry.** `plan_fx` plans by SM count, so it already spreads the tiles over 82
SMs. A sweep of tiles per CTA (2..32) and block split (1..4) per matrix at 4, 8 and 16 rows
(`bench -- fx --warps W --ks K`) found nothing better than the automatic choice beyond
noise (the best alternative: 1-2 % on one matrix). No retune.

The serving pass itself (`examples/batch_bench.rs`: paged caches, sequences forked from one
prefix, top-40 logits read back per row):

| Rows R | context 512: ms/pass, summed tok/s | context 12,600, per-sequence attention | context 12,600, shared attention |
|---|---|---|---|
| 1 | 14.5, 69 | 17.0, 59 | 16.0, 62 |
| 2 | 16.1, 125 | 20.2, 99 | 18.5, 108 |
| 3 | | 24.0, 125 | 20.2, 149 |
| 4 | 18.8, 213 | 26.5, 151 | 21.9, 183 |
| 6 | | 33.4, 180 | 26.4, 228 |
| 8 | 23.9, 335 | 39.2, 204 | 29.5, 272 |
| 12 | | 56.5, 212 | 43.1, 278 |
| 16 | 37.7, 424 | 68.7, 233 | 49.1, 326 |

With per-sequence attention the pass is limited by attention at depth: every sequence
reads the shared prefix's keys and values again, about 2.4 ms per sequence per pass at
15,000 positions (profile at 6 rows, 15,000 positions, 36.9 ms: attention 14.2, ternary
linears 14.1, recurrent state 3.7, norms and folds 2.4, gate projections 1.5). Shared
attention takes that to 1.9 ms for the first sequence and about 0.8 ms for each further
one (6 rows at 12,600 positions: attention 6.5 of 29.1 ms). The 0.8 ms is launch overhead:
each sequence's own chunks and its merge are still a launch per layer. Prompt rows through
this path: 1,030-1,200 tok/s at 256 rows per pass (the single-request path: 1,190-1,290).

### Memory on 24 GB (question 2)

One card, after the weights (no draft head): **17,200 MiB of pool = 1,075 pages**.

| Item | Size |
|---|---|
| Page (256 positions, 16 layers, K and V, f16) | 16.0 MiB |
| State slot, per live sequence or checkpoint | 160 MiB = 10 pages (157 MB of state in page-sized pieces) |
| Positions if the pool held only pages | 275,000 |

What fits, with a 15,000-token prefix stored once (59 pages, plus its checkpoint):

| Private tokens per subagent | Subagents live at once |
|---|---|
| 1,500 (6 pages + a slot = 256 MiB) | 62 |
| 3,000 (12 pages + a slot = 352 MiB) | 45 |
| 8,000 (32 pages + a slot = 672 MiB) | 23 |

On the 3080 the same scenario fitted six subagents at 1,500 private tokens. Memory is no
longer what limits concurrency here; the row cap and pass time are. So:

- the page stays at 256 positions (a fork copies at most 16 MiB; smaller pages would save
  little and lengthen page tables);
- the default checkpoint cap (64, about 10 GB if all were held) is affordable;
- an 8-bit cache is not needed on this card.

Not built: the draft head's cache is not part of a page (no drafting in this path yet).

### Two cards (question 4)

Three ways to use the second card were considered:

1. **Split the layers** (the `gpu2` backend of the single-request server). Prefill is
   1.8x faster, decode is not. It would need the multi-row and paged kernels on the
   two-card backend. Not built.
2. **A replica per card, each with its own scheduler; a router places requests.** Decode
   rows of a burst are spread over both cards. A prefix is cached per card, so a card
   that has not seen the shared prefix computes it again.
3. **2 plus mirroring.** When a long prompt goes to one card while the other is idle and
   does not hold it, the idle card evaluates the same prompt at the same time (one token,
   thrown away). The burst that follows finds the prefix on both cards.

Measured on the reference scenario (`bench/agentbench.py`, a lead agent and six subagents,
shared prefix 12,594 tokens as the server counts them, 34 requests, 80 tokens each, 1.5 s
of tool time between turns, fixed replies):

| Server | Wall time | Time to first token p50 / p95 | Decode p50 per stream | Prompt tokens evaluated / cached |
|---|---|---|---|---|
| Single-request server, one card (drafting) | 76.5 s | 7.02 / 13.22 s | 89.3 tok/s | 45,832 / 412,851 |
| Scheduler, one card (`-np 8`) | 56.7 s | 1.20 / 3.46 s | 25.0 tok/s | 27,205 / 431,478 |
| Two cards, route by prefix (all requests land on one card) | 57.1 s | 1.21 / 3.45 s | 24.8 tok/s | 27,205 / 431,478 |
| Two cards, route by load, no mirroring | 57.2 s | 0.82 / 12.37 s | 42.9 tok/s | 42,217 / 416,466 |
| Two cards, route by load, mirroring | 46.1 s, 46.4 s | 0.78 / 2.84 s | 39.3 tok/s | 28,947 / 429,736 |

Those five rows were measured before shared attention, with 64 rows per mixed pass and
routing by load alone. With what the server now does by default (shared attention, 128
rows per mixed pass, routing by cost: prompt tokens a card does not hold plus 300 per
request in flight on it), two runs each:

| Server | Wall time | Time to first token p50 / p95 | Decode p50 per stream | Prompt tokens evaluated / cached |
|---|---|---|---|---|
| Scheduler, one card (`-np 8`) | 52.8 s, 53.0 s | 1.20 / 2.45 s | 28.2 tok/s | 27,205 / 431,478 |
| Scheduler, two cards (`--backend gpu2 -np 8`) | 43.9 s, 44.2 s | 0.76 / 1.39 s | 43.6 tok/s | 26,557 / 432,126 |

Rows per mixed pass on two cards, one run each: 24 rows 47.8 s, 64 rows 45.1 s, 128 rows
44.6 s, 256 rows 44.2 s. Decode per stream in this benchmark is set by mixed passes (a
subagent's tool result is evaluated while the others generate), not by attention.

Decision: **a replica per card, routing by load, with mirroring.** Without mirroring the
second card pays for the prefix when the burst arrives and the session is no faster than on
one card. The mirrored evaluation is not in the client's token counts: it costs one more
prefill of the prefix in energy, and no wall time.

About 12 s of every run is tool time on the critical path and 11.5 s is the first prefill
of the prefix, which no policy here shortens (splitting the layers would).

### Not built, not measured

- **Drafting in the serving path.** The scheduler supports draft rows; the device adapter
  does not offer them. Through the scheduler one stream decodes at 59-67 tok/s against
  89-100 through the single-request server, which is why `-np 1` keeps the old engine.
- **One launch for all sequences' own attention chunks.** Each decoding sequence still
  costs two small launches per attention layer (about 0.8 ms per sequence per pass).
- The original server with `-np 6` on this workload (the second baseline of section 7).
- More than one trace: one generated scenario, one run each (two for the default policy).
  No live-reply runs, no recorded harness traffic.
- Eviction and admission under memory pressure on the device (the pool was never full;
  the tiny-model test exercises both).
- The 3080: none of this was run there. The paged kernels do not depend on the SM count.

## 11. A real agent run: opencode writing a game (2026-12-02)

Section 10 measures a generated trace. This is one real coding agent, opencode 2.4.3, driving
the same server: a lead agent that has to write a contract, launch four subagents in one
message, integrate their files and verify. It was run twice, once per setting, so the numbers
are indicative and nothing here is a mean.

### Setup

Server, both cards, built from `serving/agentic-3090`:

```
decodrs-server -m Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf --backend gpu2 --parallel 8 \
    -c 32768 -a bonsai-27b            # run 1; run 2 used -c 65536
```

Reasoning effort was left at the server default (medium). opencode reads
`~/.config/opencode/opencode.json`:

```json
{
  "provider": {
    "decodr": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "bonsai-27b": {
          "tool_call": true,
          "reasoning": true,
          "limit": { "context": 65536, "output": 16384 }
        }
      }
    }
  },
  "model": "decodr/bonsai-27b",
  "small_model": "decodr/bonsai-27b"
}
```

Run 1 had `"limit": { "context": 32768, "output": 4096 }`. opencode 2.4.3 marks the `provider`
key as deprecated but accepts it; its background service has to be restarted
(`opencode service restart`) to pick up a changed file.

The task is `bench/opencode_game/PROMPT.md`: an original canvas game, "Tidewarden", in plain
ES modules. The lead writes `CONTRACT.md`, launches four General subagents in parallel (one
file each: `state.js`, `update.js`, `render.js`, `input.js`, under 200 lines), writes
`index.html` and `main.js` itself, then runs `node --check` on everything. It was started
with `opencode run --auto --thinking` (`bench/opencode_game/run.sh`).

The server logs each request's timings when it completes, without a timestamp.
`bench/opencode_game/tslog.py` follows the log and adds one; `stats.py` rebuilds each
request's start from its completion time minus its total time, which gives the number of
requests in flight over the run.

### Measured

| | Run 1 | Run 2 |
|---|---|---|
| Context, output cap (opencode) | 32,768, 4,096 | 65,536, 16,384 |
| Outcome | failed: 4 of 6 files written | completed: 6 files |
| Wall time | 1,325 s (22 min) | 2,771 s (46 min) |
| Requests | 95 | 87 |
| Tokens generated | 154,371 | 190,157 |
| Prompt tokens evaluated (not cached) | 161,731 | 134,353 |
| Generated tok/s over the run, all streams | 117 | 69 |
| Decode per request, min / median / max (tok/s) | 10.5 / 42.2 / 61.9 | 6.9 / 50.1 / 58.6 |
| Prompt evaluation, median (tok/s) | 754 | 735 |
| Requests that hit the output cap | 20 | 4 |
| Seconds with 1 request in flight | 457 (34%) | 1,855 (67%) |
| Seconds with 2 or 3 in flight | 303 | 761 |
| Seconds with 4 or more in flight | 565 (43%) | 153 (6%) |

opencode's own system prompt and tool definitions came to about 9,900 tokens on the first
request. The server's log line does not carry the cached-token count, so the cached share
of the prompts is not in the table; the evaluated count averages about 1,500-1,700 tokens
per request against prompts of 10K and more, so most of each prompt was served from the
cache.

### What happened

- **Run 1 failed because of the client's output cap, not the server.** With 4,096 output
  tokens, 20 requests stopped mid-reasoning or mid-tool-call. opencode reported "The tool
  call was not executed because the output token limit was reached" four times, the lead
  relaunched its subagents, and the run ended on "Compaction summary reached the output
  token limit" with `index.html` and `main.js` unwritten.
- **Run 2 completed.** `CONTRACT.md` (58 lines), `index.html` (16) and five modules, 597
  lines of JavaScript, each under 200. opencode rejected two tool calls for invalid
  arguments (`write` and `question`, once each); the model recovered both times. The lead
  found and fixed one cross-file bug itself (`state.harbour` against `state.harbor`).
- **The result has a display bug the model's summary did not report.** `main.js` sets the
  canvas size only inside a `resize` handler that is never called at start-up, so the
  canvas keeps the default 300 by 150 buffer while the game draws in window coordinates.
  Calling `resize()` once would fix it; the output was left as written.
- **Checks made here:** `node --check` passes on all five files, and `main.js` ran 20,000
  frames under a stubbed canvas and DOM in node with no exception.

### What it says about the serving path

- **The lead agent is mostly serial.** In run 2 one request was in flight for 67% of the
  wall time (writing, verifying, fixing). Batching does nothing for that part, and it is
  the path that has no drafting: 50-58 tok/s for one stream through the scheduler against
  89-100 through the single-request engine. Drafting in the scheduler path is the change
  this workload would notice most.
- **Parallel phases do use the batch.** Run 1 spent 43% of its time with four or more
  requests in flight and generated 117 tok/s summed over the whole run.
- **Reasoning tokens dominate.** Run 2 generated 190K tokens to deliver about 700 lines;
  four requests still reached 16,384 tokens. `--reasoning-effort low` was not tried.
- **Give the client room.** An output cap below what one reasoning-plus-tool-call turn
  needs turns into retries and a failed run; 32K of context leaves about 22K after
  opencode's own prompt.

### Not measured

- The game in a browser: headless Chromium had no display in the session, so it was never
  seen rendering and never played.
- Any repeat: one run per setting, and the two runs differ in two settings at once
  (context and output cap), so the wall times are not a comparison of either.
- The same task on the single-request server, on one card, or on the original server.
- Lower reasoning effort, time to first token, and the cached prompt-token counts.
- Contexts beyond what the runs reached; the 64K setting was not otherwise exercised.
