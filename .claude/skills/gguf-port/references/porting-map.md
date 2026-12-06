# Porting map: where each piece goes

Read the code named here before writing; it changes, and this file may lag it.

## What exists (`qwen35`, `inkling2_loop`, `qwen3`, `qwen4exp`)

| Piece | Where | Reusable for another model? |
|---|---|---|
| GGUF reader + 4 KiB host integrity sidecars (`DECODRS_VERIFY_HOST=1`) | `crates/decodrs-gguf/src/lib.rs`, `integrity.rs` | Yes |
| Host dequantisers: F32, F16, BF16, PTQ1_0, PQ2_0, Q8_0, NVFP4, Q2_0, Q3_K–Q6_K, Q4_0/Q5_0, IQ4_XS/IQ4_NL, IQ2_S/IQ3_S/IQ3_XXS | `crates/decodrs-gguf/src/quant*.rs`, `nvfp4.rs` | Yes; add other formats here first |
| Device quantized matrix packing (`32x128` lane-transposed cells) & arithmetic spec | `crates/decodrs-gpu/src/qmat/*.rs` | Yes — shared by Inkling, Qwen3 Q8_0, and Qwen4 |
| Few-row GEMV (`q_mv`, `kq_mv`, `q2_mv`, `kg_mv`), low-reg `*_r1`, Split-K `*_sk`, MoE riding (`ride_mv`), HC epilogues (`qhc_mv`), tensor-core `*_mma` | `crates/decodrs-gpu/kernels/`, `src/nv/q*.rs` | Yes — wire directly via `QMat` / `linear_q*` |
| CUDA-graph pass replay + direct greedy `k=1` argmax fast-path | `crates/decodrs-gpu/src/nv/replay.rs`, `spec.rs`, `rows_glue.rs` | Yes |
| Multi-architecture loaders & forward passes (`qwen35`, `inkling2_loop`, `qwen3`, `qwen4exp` + DFlash2 + Paged Experts) | `crates/decodrs-model/src/` (`hparams.rs`, `inkling/`, `qwen3/`, `qwen4/`) | Pattern to copy; ops & paged/spec helpers are reusable |
| Device operations (`Backend`, `Qwen3Ops`, `Qwen4Ops`, `InklingOps`) | `crates/decodrs-gpu/src/lib.rs`, `q3/`, `q4/` | Yes, see below |
| Continuous-batching & prefix-caching scheduler (with prefill-first option) | `crates/decodrs-sched/src/` | Yes |
| Tokenizer (BPE + pretokenizers) | `crates/decodrs-tok` | Check against the reference on real text |
| Chat template (minijinja, template read from the file) | `crates/decodrs-chat` | Probably; the tool-call parser is model-specific |
| Sampler (greedy, top-k/p/min-p, exact speculative rejection sampling) | `crates/decodrs-engine` | Yes |
| Server (OpenAI HTTP + SSE + metrics) | `crates/decodrs-server/src/` (`routes.rs`, `generate.rs`, `chat.rs`, `sched_*.rs`, `dflash_q4.rs`) | Yes |

## `Backend` operations by how general they are

- **General**: `alloc`, `upload`, `copy`, `norm` (RMS and L2), `add`, `silu_mul`, `sigmoid_mul`, `rope`, `attention` (grouped-query, with a quantised key/value cache), `linear_dense` (F32, F16, BF16; correct but never tuned as a hot path), `store_f16`.
- **Specific to the first model**: `linear_ptq1_0*`, `embed_ptq1_0`, `hadamard`, `norm_hadamard`, `gdn_delta`, `conv_silu`, `regroup_heads`, the `*_spec` draft ops, the Q6_K matvecs (draft head only, one to eight columns).
- **Fused ops** have a default body made of primitive ops. A backend overrides one only to do the same thing in fewer launches. Follow that pattern: define the fused op by its primitive sequence, so the CPU backend needs no extra code and the test is "fused equals unfused".

## Adding a weight format

1. Host dequantiser in `quant.rs` (if missing), with a test. Cross-check against llama.cpp's `gguf-py` the way `tools/check_dequant.py` does. Take the block layout from `ggml/src/ggml-quants.c` and `ggml-common.h` in the reference checkout, not from memory.
2. A handle type and `load_<fmt>` / `linear_<fmt>` on `Backend`. Copy the shape of `PtqMat` and `linear_ptq1_0`: weights uploaded once, `x: [n_tok, cols]`, `y: [n_tok, rows]`.
3. `CpuBackend` implementation by dequantising. This is the definition of correct.
4. `NvBackend`: a kernel file in `kernels/`, a wrapper in `src/nv/`, registered in `MODULES`. Start with the plain version.
5. A test in `crates/decodrs-gpu/tests/` against `CpuBackend`; a budget line in `tests/resources.rs`; an entry in `examples/bench.rs` on real shapes.

Decide early whether the weights stay packed on the device. For the first model they stay at their on-disk size, because decode is limited by bytes read; expanding them would have made every token slower. For a format with more bits per weight the same reasoning applies with a smaller margin: measure the plain packed kernel against the bandwidth ceiling before designing anything else.

Two regimes need two kernels, and they have different limits:

- **Decode** (one or a few tokens): limited by memory bandwidth and SM latency hiding. Use lane-transposed `32x128` cells (`qmat::to_device`) with coalesced `v4.u32` loads; use low-register `*_r1` streaming (`39–56` regs) for high-CTA batch-1 calls and single-launch self-resetting Split-K (`*_sk`, 8-way unrolled L2 reduction) for SM-starved skinny-`N` shapes (`tiles <= 24`, `ng >= 16`).
- **Prefill** (a 256-token batch): limited by arithmetic. Use the `*_mma` tensor-core path (int8 `dp4a`/MMA for quantized formats, f16/bf16 `m16n8k16` for 16-bit, or 4-bit integer tensor cores for ternary). Whether that suits another format depends on its weight range; it is a design question for the loop, not a given.

## Adding an architecture

1. Per-architecture hyper-parameters in `hparams.rs`. Read keys the way llama.cpp's loader for that architecture reads them; wrong defaults give plausible, wrong output.
2. CPU forward pass from dequantised weights. Get tensor orientation right first (GGUF dims are fastest-first: a `[cols, rows]` matrix).
3. Match the reference: top-20 next-token log-probabilities for a few prompts, then greedy continuations. The fixtures and tolerances in `crates/decodrs-model/tests/reference.rs` show the form. Explain any tolerance you set: for the first model it is the reference's own 8-bit activation quantisation.
4. Device forward pass as a sequence of `Backend` ops, tested against the CPU pass on a tiny synthetic model (`tests/gpu_synthetic.rs`) and on the real file (`tests/gpu_reference.rs`).
5. `Forward` semantics the engine relies on: `eval` appends at `n_past`, `snapshot` / restore for the prompt cache. A pure attention model can truncate its cache to any position; the first model cannot, because it has recurrent layers, which is why the trait is built on snapshots.
6. Drafting (`eval_k`, the `*_spec` ops) is optional. Leave it out until the plain path is correct and measured.

Things that have gone wrong before, worth checking early:

- A beginning-of-sequence token added or not added (`tokens_evaluated` on the reference tells you).
- Chat template output differing by whitespace, which changes every token count after it.
- A tied output head: `output.weight` absent means the embedding table is the output matrix.
- Per-layer differences: a layer list in the metadata (which layers are attention, which are something else).

## Launch overhead

A decode step of the first model was about 1,500 kernel launches with primitive ops alone, and a tiny kernel costs 2-5 µs whatever it computes. Once the matrix kernel is good, fusing glue ops is the next largest win. Count launches per token for the new model before tuning glue arithmetic.
