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

* **Decode rows** (`RowKind::Decode`, one generated token per sequence): `q3_attn_dm.ptx` on the
  tensor cores (the default since window w6), keys in chunks of 512 absolute positions merged in
  order (`q3_attn_dec_merge`), q and P as two f16 parts like the prompt kernel; a chunk every
  decode row holds in the same pages (below `Q3Attn::shared_keys`) is loaded once per group of 8
  rows, which changes loads only, never a row's bits (`tests/q3_attn_dm.rs`).
  `DECODRS_Q3_ATTN_DEC=old` selects the earlier f32 kernel `q3_attn_dec.ptx`: one CTA per (row,
  KV head, chunk), 4 warps over interleaved 8-key slices, queries in registers; near bandwidth at
  256 rows without a prefix (11.4 ms for 8.8 GB of K/V), but it reads a shared prefix once per row.
  Launches of at most one CTA per SM (`DECODRS_Q3_ATTN_FEW=0` turns this off) (1-8 rows without
  a shared prefix, 1-3 rows past one) take the variant `q3_attn_dmf` (same body,
  `kernels/q3_attn_dm_body.inc`): the chunk's page-table entries read once in one batch and the
  next block's K | V copies in flight during the current block's arithmetic; loads only, so the
  bits of `q3_attn_dm` (`tests/q3_attn_dmf.rs`: every position 0..2047 in calls of 1-16 rows,
  shared-prefix groups, poisoned registers, 400 repetitions; compute-sanitizer racecheck,
  initcheck, synccheck clean). Measured (GPU 1, 2026-12-04 18:15-18:22, with the recorded pass):
  a decode pass of 1 / 8 rows 2.61 / 2.87 -> 2.49 / 2.72 ms, 1 row past a 1000-token prefix 2.95
  -> 2.73 ms; served c1 364 -> 383 tok/s (prefix: 325 -> 350), c8 2,086 -> 2,115 (prefix: no
  change). Larger grids stay on `q3_attn_dm`: 70 KB of shared memory lets one CTA run per SM, and
  16 rows, or 8 rows past a prefix, were 2% slower on the variant.
  Where one row's attention time goes (per pass of 28 launches at ~300 positions, per-op profile,
  normal -> variant): launch, queries and chunk end 0.25 -> 0.26 ms, K | V loads 0.21 -> 0.13, S
  and the softmax 0.20 -> 0.14, P V 0.08 -> 0.08.
  The chunk is the unit of a decode row's arithmetic (one record per chunk, merged in order), so
  its size is a definition, not a load choice: `DECODRS_Q3_DM_CHUNK=256|128`
  (`NvBackend::set_q3_dm_chunk`) selects kernels with 256- or 128-key chunks for every decode row
  alike (default 512 until the real-file gates and a sweep decide). A row's chunks depend on its
  own position only, so its bits never depend on the pass. A smaller chunk is a shorter serial
  chain of 64-key blocks, which is what a call of few rows waits for (the old f32 kernel served c1
  / c8 5% / 8% faster with 256-key chunks: 349 / 2,165 against 333 / 2,001 tok/s), and more
  records per row. Which CTA computes a chunk is about loads only: calls of few rows give every
  chunk its own CTA; beyond `DECODRS_Q3_DM_SPAN1` CTAs (default 16 per SM) a CTA walks 512 keys'
  worth of consecutive chunks, writing a record for each (`q3_attn_dm_k256s`: the chunk's code
  once per chunk walked, unrolled, since around a loop ptxas kept 208-234 registers per thread
  live instead of 168, i.e. two CTAs per SM instead of three). A position-dependent chunk
  size (256 below some position, 512 beyond, or doubling) would also be pass-independent but is
  not needed for the CTA count once CTAs may span chunks; it would only save records and merge
  reads for long rows. `tests/q3_attn_dm.rs`: every load choice gives a row's bits alone.
  Measured in window w10 (section 5): 256 buys 3% at c1 and 6-7% at c8 for 1-2.5% at 64-256
  concurrent requests; 128 buys 6% / 7% for 2.5-6%. The default stays 512 until the many-row
  cost of 256 is gone: a spanning CTA now merges a two-chunk row itself (`q3_attn_dec_merge`'s
  instructions on the two records, chunk 0's kept in registers), so rows between one chunk and
  512 positions write no records and need no merge launch when nothing is shared.
* **Prompt rows**: `q3_attn_pf.ptx` on the tensor cores, tiles of 32 absolute positions, keys in
  blocks of 64 absolute positions, q and P each carried as two f16 parts (high + low, ~2^-22),
  f32 accumulation; a row's bits do not depend on how its prompt was cut (tested at cuts of
  1/7/31/all rows). 2.5 ms against 6.3 ms on CUDA cores in a 1024-row prefill pass.
  `DECODRS_Q3_ATTN_PF=0` selects the CUDA-core kernel below.
* The arithmetic is chosen by the row's kind, never by the pass: the decode entries go first in
  the row table and the two kernels split the rows.

The CUDA-core prompt kernel is Inkling's (`ink_attn_body.inc`), which gained two compile-time switches, `G` (query heads per KV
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
  against the bf16 oracle. Its tolerances are 3.5x the bf16 ones, from a measured noise floor:
  llama.cpp's own CPU vs GPU backends on the Q8_0 file differ by 0.44 (head) / 0.149 (mean),
  against 0.115 / 0.029 on bf16 (`q06-logs/q8_cpu_ref.sh`).
* The bf16 arithmetic of the linears: the input row rounded to bf16, exact products, f32
  accumulation in 1024-column segments in a fixed order (`kernels/q3_gemm.ptx`); measured on the
  real file within head 0.053 / mean 0.022 of the oracle (bf16 CPU reference in plain f32: 0.048 /
  0.031).
* Tiny random model (`tests/qwen3_batch.rs`, CPU backend or `DECODRS_Q3_BACKEND=nv`), scheduler
  (`decodrs-sched/tests/q3.rs`: requests equal alone, `ignore_eos`), ops (`decodrs-gpu/tests/q3_*.rs`).

## 5. Results (one RTX 3090 per window; per-change log: `/data/cache/bonsai/q06-logs/timing.md`)

Server workload: `bench/throughput.py`, 256 requests (32 at c1), prompts 16-512 tokens, 64-256
generated, greedy, `ignore_eos`; aggregate tok/s and median time to first token. vLLM: bf16,
`--gpu-memory-utilization 0.35` (about the same memory as decodrs' 6 GiB pool plus weights),
the PM's clean runs, mean of 2.

### Current: window w10 (GPU 1 exclusive, 2026-12-04 19:05-19:35, build 2420e87, bf16, 6 GiB pool)

Defaults of this build: tensor-core decode attention with 512-key chunks, its few-row variant,
the recorded pass for passes of at most 16 rows, the feed-forward activation carried rounded.
Host load 1.0-2.2 during the runs; 2 runs each (r1 / r2), 512 and 256 interleaved; values marked
* ran while a foreign job loaded the host (3-12) and are contended. "old 256": the f32 decode
kernel with 256-key chunks (`DECODRS_Q3_ATTN_DEC=old DECODRS_Q3_DEC_CHUNK=256`). SGLang and vLLM:
the PM's runs on the same card, mean of 2.

| no prefix, tok/s | 512 keys (default) | 256 keys | 128 keys | old 256 | SGLang | vLLM |
|---|---|---|---|---|---|---|
| c1 | 390 / 390 | 403 / 403 | 415 / 415 | 385 / 385 | 399 | 358 |
| c8 | 2,150 / 2,116 | 2,287 / 2,234 | 2,311 / 2,315 | 2,341 / 2,341 | 2,177 | 2,068 |
| c32 | 4,569 / 4,575 | 4,594 / 4,564 | 4,621 / 4,606 | | 4,246 | 3,928 |
| c64 | 5,770 / 5,684 | 5,719 / 5,642 | 5,607 / 5,572 | | 3,352 | 5,072 |
| c128 | 6,281 / 6,161 | 6,208 / 6,117 | 6,063 / 5,912 | | 5,114 | 6,087 |
| c256 | 6,218 / 6,095 | 6,125 / 6,073 | 6,015 / 5,767* | | 5,870 | 5,847 |

| 1000-token prefix, tok/s | 512 keys (default) | 256 keys | 128 keys | old 256 | SGLang | vLLM |
|---|---|---|---|---|---|---|
| c1 | 357 / 357 | 380 / 380 | 376 / 355* | 364 / 364 | 388 | 335 |
| c8 | 1,885 / 1,884 | 1,874 / 1,879 | 1,884 / 1,798* | 1,764 / 1,764 | 1,995 | 1,465 |
| c32 | 3,425 / 3,408 | 3,393 / 3,365 | 3,287 / 3,269* | | 3,505 | 2,442 |
| c64 | 4,073 / 4,001 | 3,999 / 3,936 | 3,836 / 3,782* | | 3,179 | 2,784 |
| c128 | 4,315 / 4,227 | 4,219 / 4,086 | 4,041 / 4,005* | | 4,364 | 2,985 |
| c256 | 4,176 / 4,117 | 4,089 / 4,067 | 3,929 / 3,902* | | 4,360 | 2,812 |

Median TTFT of the default, ms: no prefix 15 / 22 / 32 / 52 / 156 / 1,750; prefix 23 / 31 / 46 /
75 / 212 / 2,430 (c128-c256 still 2-3x SGLang's).

In process (`q3_bench`, prompt 256, 64 steps, recorded pass on), ms per decode pass. Rows sit at
256-320 positions here, the worst case for a 256-key chunk (a nearly empty second one):

| rows | 1 | 8 | 16 | 64 | 256 |
|---|---|---|---|---|---|
| 512 keys | 2.44 | 2.67 | 3.25 | 6.65 | 19.5 |
| 512, activation not carried | 2.50 | 2.72 | 3.31 | 6.73 | 19.6 |
| 256, a CTA per chunk | 2.44 | 2.88 | 3.38 | 6.55 | 20.4 |
| 256, CTAs spanning 512 keys | 2.60 | 2.82 | 3.30 | 6.79 | 19.8 |
| 128, a CTA per chunk | 2.34 | 2.86 | 3.36 | 6.65 | 21.1 |
| 128, CTAs spanning 512 keys (from 246 CTAs) | 2.33 | 2.85 | 3.33 | 6.86 | 20.1 |

With the 1000-token prefix, rows 1 / 8 / 64 / 256: 512 keys 2.69 / 3.34 / 8.96 / 31.1; 256 keys
2.53 / 3.41 / 9.20 / 31.7; 128 keys 2.54 / 3.52 / 9.61 / 33.2.

Gates at this build (`DECODRS_REQUIRE_GPU=1`, one thread): `qwen3_batch_real` 5/5 on both files
for 512 (output identical line for line to window w6's), 256 and 128; greedy near-ties over
6 x 300 steps 2 / 4 / 3 on bf16 and 10 / 13 / 11 on Q8_0 for 512 / 256 / 128.

Window w11 (GPU 1, 2026-12-04 20:55-21:09, build 83262a1: attention output carried rounded, and
spanning CTAs merging two-chunk rows): gate output for 512 and for 256 identical line for line to
window w10's. Both carries against none, ms per decode pass at 1 / 8 / 16 / 64 / 256 rows: 2.50 /
2.72 / 3.31 / 6.76 / 20.1 -> 2.40 / 2.62 / 3.18 / 6.59 / 19.8. 256-key chunks with the in-CTA
merge against 512, served tok/s (512 / 256; 2 runs without the prefix, 5 with it, interleaved):
c32 4,599 / 4,720, c64 5,680 / 5,731, c128 6,196 / 6,190, c256 6,138 / 6,108; with the
1000-token prefix c32 3,422 / 3,402, c64 4,023 / 3,989 (-0.9%), c128 4,253 / 4,193 (-1.4%), c256
4,138 / 4,108 (-0.7%). So without a prefix the many-row cost of 256 is gone; with a shared prefix
about 1% remains (attention of a 256-row pass 24.1 -> 24.6 ms), and the default stays 512.

Window w13 (GPU 1, 2026-12-04 21:52-22:05, build 739f246: the spanning kernel unrolled, 168
registers, three CTAs per SM; a foreign job loaded the host to 2-12 during the server runs).
Gate output for 512 and 256 again identical line for line. In process, ms per decode pass, 512
/ 256: 64 rows 6.57 / 6.48, 256 rows 19.4 / 19.7 (+1.6%; was +2.0% with the 234-register
kernel); with the prefix 64 rows 9.01 / 9.11, 256 rows 31.3 / 31.9 (+1.7%). Served, 512 / 256:
c32 4,584 / 4,729, c64 5,751 / 5,738, c128 6,229 / 6,212, c256 6,163 / 6,148; with the prefix
(5 runs) c64 3,996 / 3,977, c128 4,225 / 4,199, c256 4,128 / 4,055. So 256-key chunks still cost
about 1.5% of a 256-row pass: what is left is the second chunk end per CTA (the four warps'
states merged once per chunk), which belongs to the definition. The default stays 512.

### Window w6 (GPU 1 exclusive, 2026-12-04 13:27-13:38, build 20ce785, bf16, 6 GiB pool)

Decode attention old (`q3_attn_dec`, f32) against new (`q3_attn_dm`, tensor cores, the default
from 71d1848), same server arguments, 2 runs each (they agree within 2%), mean tok/s; vLLM and
SGLang are the PM's runs on the same card.

| concurrency | 1 | 8 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| 1000-token shared prefix, decodrs new | 304 | 1,764 | 3,370 | 3,979 | 4,169 | 4,088 |
| 1000-token shared prefix, decodrs old | 295 | 1,631 | 2,981 | 3,457 | 3,776 | 3,688 |
| 1000-token shared prefix, SGLang | 388 | 1,995 | 3,505 | 3,179 | 4,364 | 4,360 |
| 1000-token shared prefix, vLLM | 335 | 1,465 | 2,442 | 2,784 | 2,985 | 2,812 |
| new, median TTFT with the prefix, ms | 23 | 32 | 46 | 77 | 240 | 2,430 |
| no prefix, decodrs new | 338 | 1,986 | 4,485 | 5,605 | 6,094 | 6,034 |
| no prefix, decodrs old | 333 | 2,005 | 4,475 | 5,526 | 5,964 | 5,901 |
| no prefix, SGLang | 399 | 2,177 | 4,246 | 3,352 | 5,114 | 5,870 |
| no prefix, vLLM | 358 | 2,068 | 3,928 | 5,072 | 6,087 | 5,847 |
| new, median TTFT without prefix, ms | 15 | 23 | 33 | 52 | 160 | 1,770 |

With the prefix the new kernel gains 3% (c1) to 15% (c64); SGLang still leads at c1 (22%), c8
(12%), c32, c128 and c256 (4-6%). Without a prefix the kernels are within 2% of each other.

In process (`q3_bench`, prompt 256, 32 steps, 16 GiB pool, `--shared=N`), decode tok/s old -> new:
no prefix R=64 9,713 -> 9,630, R=256 13,049 -> 13,257; 1000 shared R=64 5,660 -> 7,066, R=256
6,908 -> 8,195. A 256-row decode pass with the prefix, ms, old -> new: attention 28.18 -> 23.48,
gate_up 2.34 -> 2.37, down 1.71 -> 1.74, qkv 1.68 -> 1.71, head 1.45 -> 1.47, attn_output 1.27 ->
1.29, read logits 0.65 -> 0.66, prep 0.37 -> 0.37; the pass 37.1 -> 31.2 (without prefix 19.6 ->
19.3, attention 11.4 -> 10.7). Attention is still 75% of the pass with the prefix: a shared chunk
is read once per 8 rows, 32 times per 256-row pass.

Gates at 71d1848 (`DECODRS_REQUIRE_GPU=1`, one thread): ops 25/25 (the decode tests on both
kernels), tiny model 3/3 and real files 5/5 with either kernel. The new kernel moves a few greedy
near-ties (bf16: one each in p100_prose and p100_code, one fewer in p3000_chat), inside the gates.

### Window w3 (GPU 1 exclusive, 2026-12-04 09:03-09:35, build 112bda7, bf16, 6 GiB pool)

| concurrency | 1 | 8 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| decodrs, tok/s | 347 | 2,152 | 4,421 | 5,548 | 6,003 | 6,054 |
| vLLM, tok/s | 358 | 2,068 | 3,928 | 5,072 | 6,087 | 5,847 |
| decodrs / vLLM median TTFT, ms | 15 / 11 | 22 / 19 | 33 / 39 | 52 / 51 | 320 / 107 | 1,664 / 713 |
| 1000-token shared prefix, decodrs | 317 | 1,582 | 3,006 | 3,542 | 3,755 | 3,619 |
| 1000-token shared prefix, vLLM | 335 | 1,465 | 2,442 | 2,784 | 2,985 | 2,812 |
| Q8_0 file, decodrs | 447 | 2,318 | 4,558 | 5,595 | 5,740 | 5,592 |

In process (`examples/q3_bench`, prompt 256, 64 decode steps, 16 GiB pool), decode tok/s at R
rows per pass, bf16 / Q8_0: R=1 305 / 449, 8 2,536 / 2,795, 32 6,733 / 6,636, 64 9,275 / 9,196,
128 10,005 / 11,111, 256 11,736 / 12,231; prefill 29-30k (bf16, 256-row passes), 36k (Q8_0),
37k (bf16, 1024-row passes).

### Window w4 (GPU 0, 11:18-11:36, build 26cdbf9: K split off, decode chunks of 512 keys, 32 positions reserved at admission), POSSIBLY CONTENDED

A foreign process (~0.3 GB) was on the card during the timed part. Gates: all 5 real-file device
gates pass (bf16, and Q8_0 at its measured-noise tolerance). Server, 6 GiB pool, tok/s (median
TTFT ms): c1 313 (15), c64 5,404 (55), c128 5,722 (174), c256 5,915 (1,820); with the 1000-token
prefix c1 270 (25), c64 3,521 (86), c128 3,800 (237), c256 3,727 (2,702). The smaller admission
reservation halved TTFT at c128 (320 -> 174 ms; 646 -> 237 with the prefix). In process bf16:
341 / 2,481 / 6,927 / 8,925 / 10,453 / 12,144 tok/s at R = 1..256.

### History: window w1 (GPU 1 exclusive, 08:31-08:46, build b3c030e + c0e62a8: decode-attention kernel, CUDA-core prompt attention, bf16 tensor-core GEMMs)

Server bf16, 6 GiB pool: c1 320, c8 1,773, c32 4,550, c64 5,435, c128 5,820, c256 5,800 tok/s;
prefix 1000: 213, 1,244, 2,745, 3,311, 3,531, 3,533. In process bf16 (16 GiB): 338 / 2,260 /
6,852 / 9,754 / 11,385 / 12,917 at R = 1..256. (Before the schedule existed, at d1dd6a2 with a
20 GB pool and the first decode attention, in process at prompt 128 gave 380 / 2,840 / 8,694 /
11,328 / 12,593 / 12,623; not comparable: shorter contexts.)

### SGLang on the same card (the PM's run, SGLang 1.0.0, bf16, same script and arguments)

| concurrency | 1 | 8 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| no prefix, SGLang / decodrs (w3) | 399 / 347 | 2,177 / 2,152 | 4,246 / 4,421 | 3,352 / 5,548 | 5,114 / 6,003 | 5,870 / 6,054 |
| 1000-token prefix, SGLang / decodrs (w3) | 388 / 317 | 1,995 / 1,582 | 3,505 / 3,006 | 3,179 / 3,542 | 4,364 / 3,755 | 4,360 / 3,619 |

SGLang's median TTFT: 0.07 s at c128, 0.62 s at c256. With the shared prefix SGLang leads at every
concurrency but 64 (by 14-21%), and at c1 without it (13%).

Why the shared prefix costs decodrs more: every decode row reads its own K/V, the 1000 shared
positions included (114,688 B each): at 256 rows of ~1,360 positions that is ~40 GB per pass
against ~9 GB without the prefix, so decode attention, 12 of 20 ms of a pass without the prefix,
becomes the whole pass. The decode kernel now launches all rows' CTAs of one 512-key chunk
together (fb513e9) so the shared chunks are served from L2; reading the shared keys once per
group of 8 rows is `q3_attn_dm` (20ce785; measured in window w6 above: attention 28.2 -> 23.5 ms
of a 256-row pass).

### The account in the brief

The hand-built engine reached 2,143 tok/s on an RTX 3060 (vLLM 2,176, SGLang 2,187 there). On one
RTX 3090 with this workload vLLM reaches 5.8-6.1k and decodrs 5.9-6.1k at 128-256 streams; the
two cards differ in bandwidth (360 vs 936 GB/s nominal) and tensor throughput, so only the
same-card comparison is meaningful.

Where the time goes (in process, `examples/q3_bench`): a 256-row decode pass is ~20 ms, of which
attention ~12 ms (bandwidth: every sequence reads its own K/V), the linears ~7 ms, the head 1.5 ms;
a 1024-row prefill pass is ~27 ms (gate_up 7.2, down 5.7, qkv 5.2, attn_output 4.1, attention 2.5,
prep 1.4). At 1-8 rows a pass is ~3 ms against a weight-read floor of 1.4 ms: launch- and
latency-bound (~170 launches). The host path (scheduler, sampling, HTTP) is 2-4% of a step,
measured with a null model (`DECODRS_Q3_NULL`, `examples/host_bench`, `DECODRS_SCHED_PROFILE`).

Attention output carried rounded, the same way: in a pass of decode rows only, the tensor-core
decode kernels (and the chunk merge kernel) store the output already rounded for `attn_output`
(`Q3Attn::carry`); passes with prompt rows and the f32 decode kernel write f32 as before
(`tests/q3_attn_dm.rs`). Not timed yet.

Feed-forward activation carried rounded: `gate_up`'s GLU epilogue stores `silu(gate) * up`
already rounded to the matrix's 16-bit type for `down` (its only reader), which then needs no
input-prep launch (`Q3Linear::y_carried` / `x_carried`; the same rounding of the same f32
values, so the same bits: `tests/q3_linear_carry.rs`). 28 of a pass's 287 launches; the prep was
measured at 1.6-2.5 us per launch at one row. Measured (same window, in process, off -> on): a
decode pass of 1 / 8 / 64 / 256 rows 2.50 / 2.72 / 6.73 / 19.6 -> 2.44 / 2.67 / 6.65 / 19.5 ms.

Knobs: `DECODRS_Q3_POOL_MIB` (default 4096), `DECODRS_Q3_ROWS` (rows per pass, 512),
`DECODRS_Q3_RESERVE`, `DECODRS_Q3_ATTN_PF`, `DECODRS_Q3_ATTN_DEC` (`old`: the f32 decode kernel), `DECODRS_Q3_REPLAY=0` (server: the recorded pass below off; `DECODRS_PASS_REPLAY=1` turns it on for any NVIDIA backend, where it is off by default), `DECODRS_Q3_REPLAY_ROWS` (16), `DECODRS_Q3_SPLIT` (K split, off: measured slower),
`DECODRS_Q3_FUSE` (fused input prep, off: measured slower).

The recorded pass (`decodrs-gpu/src/nv/replay.rs`; on in the Qwen3 server for passes of few rows): `NvBackend::launch` appends
to a list instead of calling the driver; the list goes out before any other stream-ordered driver
call (a copy, a sync, an allocation) as one driver-API graph, built the second time a sequence of
kernels and shapes is seen (so one graph per pass shape: rows, key chunks, prompt/decode mix),
arguments that changed rewritten in place, 64 graphs kept (least recently replayed dropped). Same
kernels, arguments and order as direct launches, so the same bits (`tests/qwen3_replay.rs`: tiny
model, changing row counts, the real file; `decodrs-gpu/tests/pass_replay.rs`). A launch is
counted once either way.

Measured (GPU 1, 2026-12-04 15:24-16:10, bf16, off -> on, same tokens): a decode pass of 1 / 8 /
32 / 64 / 256 rows 2.81 / 3.10 / 4.58 / 6.83 / 20.4 -> 2.60 / 2.88 / 4.41 / 6.67 / 20.4 ms in
process (287 launches, one graph, 1-3 nodes' arguments rewritten per pass): about 0.2 ms per pass
whatever its size. Served with every pass recorded: c1 337 -> 361 tok/s but 1-3% slower at 64-256
concurrent requests, where passes rarely repeat a shape (28,000 flushes: 8,430 replays, 1,426
graphs built, 1,362 evicted); building graphs later (after 16 sightings) did not help. The loss is
not explained: a graph of 287 nodes costs about 1 ms to build and an argument update 0.2 us, which
together are well under 1% of that run, and in process replay never loses at any row count. So the
Qwen3 ops record only passes of at most 16 rows (`Qwen3Ops::q3_begin_pass`,
`DECODRS_Q3_REPLAY_ROWS`), and with that the server has it on by default (`DECODRS_Q3_REPLAY=0`
turns it off; the backend-wide default stays off): off -> on, interleaved, c1 336 -> 353 (1000-token
prefix 298 -> 317), c8 1,970 -> 2,020 (1,705 -> 1,779), c32 4,318 -> 4,350, c64 5,414 -> 5,440,
c128 5,969 -> 6,014, c256 5,780 -> 5,842 (run-to-run spread at c32 and above 1-3%: no change).
What a one-row pass still spends above the 1.43 ms weight-read floor is kernel latency, not
launches: attention 0.75 ms for 28 launches reading almost nothing, and each of the four linears
per layer about 0.3 ms above its weight read.

### Next steps (decided 2026-12-04; none started)

Where the time is, from the windows above and the saved per-request files:

* One row past a 1000-token prefix (c1 357 against SGLang 388): 2.80 ms per token = the pass
  2.64 ms + about 0.16 ms outside it (scheduler, sampling, uploads, readback, HTTP). Floor of the
  pass 1.61 ms (weights 1.43, K/V of ~1,300 keys 0.18). Above it: attention 0.49 ms (per launch
  fixed 0.16, loads 0.23, q K^T and softmax 0.11, P V 0.17; the two full chunks are serial
  chains of 8 blocks), the four linears 0.38 (two normed prep launches 0.12, the GEMMs 0.26),
  prep 0.07, logits read 0.04. 256-key chunks are the measured fix (2.64 -> 2.51 ms, c1 357 ->
  380) and stay a switch.
* Time to first token: at c256 the three engines' tails agree (p90 4.45 s here, 4.36 SGLang, 4.87
  vLLM: a second wave waiting for memory); the medians differ through the first wave (p25 / p50
  0.69 / 1.74 s here, 0.39 / 0.78 SGLang). At c128 (34k prompt tokens admitted at once) SGLang
  has every first token by 0.73 s, decodrs by 1.70 s (p50 0.07 / 0.15, p90 0.60 / 1.24): 20k
  tok/s effective against 37k tok/s of the prefill passes alone, because a mixed pass gives
  prompts 128 rows once sequences decode. With 1,024 mixed rows (window w3): c128 p95 1.51 ->
  1.01 s at -7% throughput; no change at c256, where the 56k-position pool admits.
* A 1,024-row prefill pass, 27 ms: gate_up 7.2 (53 TFLOPS), down 5.7 (30), qkv 5.2 (49),
  attn_output 4.1 (28), attention 2.5, prep 1.4, head and read 1.1; the kernels' own ceiling is
  71 TFLOPS, where the linears would take 12.7 instead of 22.2 ms.

In this order:

1. Prefill-first while a prompt backlog exists (a mixed pass takes prompt rows up to the row
   cap), a per-model setting like the admission reserve: the null-model check first, then TTFT
   and throughput at c64-c256. Estimate at c128: last first token 1.7 -> 0.9-1.0 s, p90 1.24 ->
   about 0.8 s, a few percent of throughput during the burst; little at c256.
2. The 0.16 ms outside the pass at c1: measure with `DECODRS_SCHED_PROFILE`, then overlap what
   does not need the device idle (the next pass's uploads). Estimate 0.05-0.08 ms, 2-3% at c1.
3. Truncation profile of `down` and `attn_output` at many rows (few outputs, long K: 40% of the
   ceiling). At 50 TFLOPS: -4.4 ms of the 27 ms prefill pass (37k -> 44k tok/s) and 2-3% of a
   256-row decode pass.
4. After those: a few-row attention variant for calls of 83-246 CTAs (c8 past a prefix: 136)
   with only the page-table-once half of `q3_attn_dmf`. Estimate 2-3% at c8 with the prefix.

All estimates, not measurements.

Not done: Q8_0 timing of the current defaults; GEMMs beyond the 71 TFLOPS ceiling (another
arithmetic for every linear).
