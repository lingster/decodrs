# Qwen3-0.6B on decodrs: the port

Status 2026-12-04, branch `port/qwen3`. Files `qwen3-0.6b-bf16.gguf` and `qwen3-0.6b-q8_0.gguf`
(`general.architecture = qwen3`), served by `decodrs-server` through the multi-sequence scheduler on
one RTX 3090. Target: aggregate throughput with many concurrent requests (the brief's account of a
hand-built engine, and vLLM on the same card).

## 1. The computation (upstream `src/models/qwen3.cpp`)

```text
x = token_embd[tok]                                           [T][1024]
for each of 28 layers:
    h = rms_norm(x; attn_norm)
    q = rope(rms_norm_128(attn_q h; attn_q_norm))             16 heads x 128
    k = rope(rms_norm_128(attn_k h; attn_k_norm))             8 heads x 128
    v = attn_v h;  append k, v at the row's position
    x = x + attn_output(softmax(q K^T / sqrt(128)) V)         causal, GQA 16:8
    h = rms_norm(x; ffn_norm)
    x = x + ffn_down(silu(ffn_gate h) * ffn_up h)             1024 -> 3072 -> 1024
logits = output(rms_norm(x; output_norm))                     151,936
```

RMS eps 1e-6; RoPE NeoX-paired over the whole head, theta 1e6 (`rope_type NEOX`). No biases. The
GGUFs carry `output.weight` (the HF model ties it to the embedding; the converter writes a copy).
No BOS is prepended; the pre-tokenizer is `qwen2`.

Tensors per layer: `attn_norm`, `attn_q` [1024 -> 2048], `attn_k`, `attn_v` [1024 -> 1024],
`attn_q_norm`, `attn_k_norm` [128], `attn_output` [2048 -> 1024], `ffn_norm`, `ffn_gate`,
`ffn_up` [1024 -> 3072], `ffn_down` [3072 -> 1024]. BF16 (or Q8_0) matrices, F32 vectors.

## 2. State and what it simplifies

A sequence carries **only its K/V rows**: 28 layers x 8 heads x 128 x 2 (K, V) x f16 = **114,688 B
per position**. There is no recurrent state, so the model is prefix-pure: the rows of position p
depend on tokens 0..p only. Any position can be truncated to, and a fork can start at any position
of any cached sequence by sharing its full pages and copying the partly filled last one.

For the scheduler contract (`decodrs_sched::BatchForward`) this means `state_bytes = 0`: no state
slots, `save_state` is never called, a checkpoint costs nothing beyond the pages it pins, and
`seq_open(pos)` needs no copy. The scheduler already supported this (`BatchCaps::has_state`), so its
behaviour for the other models is unchanged; the adapter is `decodrs-sched/src/q3.rs`.

## 3. What was built

| piece | where |
|---|---|
| CPU reference (plain f32), `Forward` | `decodrs-model/src/qwen3/{hparams,weights,model,forward}.rs` |
| device pass for many sequences | `decodrs-model/src/qwen3/batch/` (`Qwen3Batch`): pool of pages, row table, the 6-op layer schedule, the output head |
| device ops (`Qwen3Ops`) | `decodrs-gpu/src/q3/` (contract), `cpu_q3/` (definition), `nv/q3.rs`, `nv/q3_linear.rs` |
| kernels | `kernels/q3_gemm.ptx` (bf16/f16 tensor cores), `q3_glue.ptx` (prep, row norms, embedding), `q3_attn*.ptx` (the Inkling attention kernel in plain mode) |
| scheduler adapter | `decodrs-sched/src/q3.rs` (`Q3Batch`) |
| serving | `decodrs-server/src/sched_q3.rs`, `completions.rs` (`/v1/completions`, `ignore_eos`) |
| tokenizer | `decodrs-tok`: `PreType::Qwen2` |

### A layer is six launches (plus the linears' input prep)

```text
qkv = q3_linear(Wq|Wk|Wv, x, norm = attn_norm)     [R][4096]   rows of q, k, v concatenated at load
q3_prep                                            per-head norms, RoPE (table), f16 K/V append
o   = q3_attention                                 paged, causal, one launch for all sequences
x  += q3_linear(Wo, o)                             residual in the epilogue
a   = q3_linear(Wgate|Wup, x, norm = ffn_norm)     SwiGLU in the epilogue
x  += q3_linear(Wdown, a)
```

### Weight formats

* **16-bit**: kept as stored. bf16 -> f16 is not exact for every value: 120,378 of 751.6 M weights
  (all |w| < 7.6e-6) change, 708 flush to zero, none overflow. So BF16 matrices run bf16 mma: the
  input row is rounded to bf16 (as llama.cpp's cuBLAS / mmf paths do for bf16 weights), exact
  products, f32 accumulation in a fixed order per row (`kernels/q3_gemm.ptx` header).
* **Q8_0**: the existing `QMat` kernels (int8 activations per 32 columns, `qmat::arith`).

### Attention

The Inkling kernel (`ink_attn_body.inc`) gained two compile-time switches, `G` (query heads per KV
head) and `PLAIN` (no relative bias, no sink logit, no gate). `q3_attn.ptx` / `q3_attn_r1.ptx`
instantiate it with G = 2, PLAIN = 1. The expanded PTX of `ink_attn` and `ink_attn_r1` is
code-identical to before (only comment lines differ), so Inkling is untouched.

### Page size: 16 positions

A page is 16 positions x 114,688 B = 1.75 MiB. Chosen for the throughput workload: hundreds of
short sequences, each wasting half a page on average (0.9 MiB at 16; 14 MiB at 256, i.e. 3.6 GB
for 256 sequences); per-pass page tables of at most n_ctx / 16 u32 per sequence (only as long as the
pass's longest sequence); prefix sharing at 16-token granularity. The attention kernel's cost does
not depend on the page size (one table read per key row).

## 4. Correctness (see the test files for the numbers)

* CPU reference against the bf16 oracle (`tests/qwen3_reference.rs`): head max |d| <= 0.048, mean
  <= 0.031 on 8 prompts of 1-1500 tokens; llama.cpp's own CPU vs GPU: 0.115 / 0.029.
* Device pass (`tests/qwen3_batch_real.rs`, both files): next-token top-20 with all 8 prompts in
  shared passes; teacher-forced greedy over 6 x 300 steps with all sequences decoding together;
  rows bit-identical alone vs together and chunks of 31 vs 256; forks bit-identical to sequences
  alone. The Q8_0 file is checked against its own oracle (`fixtures/qwen3/q8_*.json`, upstream
  llama-server on the Q8_0 file): its 8-bit activations move e.g. the one-token logprobs by 1.2
  against the bf16 oracle.
* Tiny random model (`tests/qwen3_batch.rs`, CPU backend or `DECODRS_Q3_BACKEND=nv`), scheduler
  (`decodrs-sched/tests/q3.rs`: requests equal alone, `ignore_eos`), ops (`decodrs-gpu/tests/q3_*.rs`).

## 5. Performance

See `/data/cache/bonsai/q06-logs/timing.md` for the per-change log; the report table is in the
final report.
