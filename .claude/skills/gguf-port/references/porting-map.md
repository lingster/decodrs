# Porting map: where each piece goes

Read the code named here before writing; it changes, and this file may lag it.

## What exists (first model: `qwen35`, ternary PTQ1_0)

| Piece | Where | Reusable for another model? |
|---|---|---|
| GGUF reader | `crates/decodrs-gguf/src/lib.rs` | Yes |
| Host dequantisers: F32, F16, BF16, PTQ1_0, PQ2_0, Q8_0, Q4_K, Q6_K | `crates/decodrs-gguf/src/quant.rs` | Yes; add other formats here first |
| Hyper-parameters, rejects any `general.architecture` but `qwen35` | `crates/decodrs-model/src/hparams.rs` | Extend: one loader per architecture |
| CPU reference forward pass | `crates/decodrs-model/src/cpu.rs`, `ops.rs` | Pattern to copy; ops are reusable |
| Device forward pass | `crates/decodrs-model/src/gpu.rs`, `gpu/draft.rs` | Pattern to copy |
| Device operations | `Backend` in `crates/decodrs-gpu/src/lib.rs` | Yes, see below |
| NVIDIA backend: host wrappers | `crates/decodrs-gpu/src/nv/*.rs` | Yes |
| Kernels | `crates/decodrs-gpu/kernels/*.ptx`, macro layer in `build.rs` | Per op, see below |
| Tokenizer (gpt2-style BPE, verified on one vocabulary) | `crates/decodrs-tok` | Check against the reference on real text |
| Chat template (minijinja, template read from the file) | `crates/decodrs-chat` | Probably; the tool-call parser is model-specific |
| Sampler, prompt cache, draft-and-verify loop | `crates/decodrs-engine` | Yes |
| Server | `crates/decodrs-server` | Yes |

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

- **Decode** (one or two tokens): limited by memory. What counts is bytes read and how much latency the resident threads hide.
- **Prefill** (a 256-token batch): limited by arithmetic. The first model's prefill kernels use integer tensor cores with 4-bit activations. Whether that suits another format depends on its weight range; it is a design question for the loop, not a given.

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
