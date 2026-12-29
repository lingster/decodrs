# decodrs kernels on an NVIDIA L4 (`sm_89`): measured results

> **Measured** on Google Colab, 2026-12-29: **NVIDIA L4** (AD104, `sm_89`, 58 SMs,
> 22.0 GiB, 300 GB/s spec), driver 580.82.07 (driver API 13000), CUDA 13.0 `ptxas`
> (V13.0.88), kernels assembled to native SASS with `DECODRS_CUDA_ARCH=sm_89`.
> Branch `port/sm120-rtx6000pro` at `227d7ee`. Baseline for comparison:
> `crates/decodrs-gpu/bench/baseline-rtx3090.json` (RTX 3090, `sm_86`, 82 SMs).
> All numbers are from synthetic weights at the models' real shapes (the `bench`
> examples), not from a served model.

## 1. Summary

| | L4 | RTX 3090 | L4 / 3090 |
|---|---|---|---|
| Decode, extrapolated 64-layer token (`bench`) | 28.66 ms = **34.9 tok/s** | 13.31 ms = 75.1 tok/s | 0.46x |
| Prefill, 256-token batch (`bench`) | **837 tok/s** | 1393 tok/s | 0.60x |
| Large-matrix read bandwidth | 225-258 GB/s | ~828 GB/s | ~0.3x |
| Kernel launch, direct / graph node | 2.5 / 1.05 us | | |

* Every kernel built for `sm_89` and passed `tests/resources.rs` (register budget,
  **0 stack spills**).
* Decode is bandwidth-bound. The L4 has about a third of the 3090's DRAM bandwidth
  but decode is only 2.15x slower: its 48 MB L2 holds the smaller per-layer matrices
  (they read at 400-570 GB/s). The 278 MB LM head reads at 229 GB/s and is 3.5x slower.
* The `% ceil` columns of `bench q`, `bench muse`, `bench nemochonk` and
  `bench_gemma4_q40` divide by fixed 3090 / 3080 ceilings (828 / 675 GB/s), so
  they read over 100% for L2-resident shapes and about 31% for DRAM-bound ones on
  this card. Use the GB/s column.

## 2. Ceilings

`bench ceiling` (DRAM read kernel): 221 GB/s at 256 threads/CTA. The `q8/head`
(492 MB) and LM-head mat-vecs read faster (250-258 GB/s), so the ceiling kernel
underestimates this card by about 15%.

`prefill_tune mma-ceiling`: f16 m16n8k16 60.3 TMAC/s, s8 m16n8k32 120.6 TMAC/s,
s4 m16n8k64 241.3 TMAC/s (4 CTAs x 8 warps per SM).

`launch_floor`: 2.5 us per direct launch, 1.04-1.10 us per node replayed from a
CUDA graph (100-1000 kernels).

## 3. PTQ1_0 mat-vec (decode, n_tok = 1) before and after the L4 table

The L4 had no geometry table, so it used the generic planner. `bench sweep3`
found better launches; they are now `L4` in `crates/decodrs-gpu/src/nv/tuned.rs`
(picked by `sm_count == 58`).

| Matrix | Default plan | us (default) | sweep3 one-column | us (sweep3) | Change |
|---|---|---|---|---|---|
| ffn_up+gate 5120->34816 | 256x8x6 | 83.0 | kc 4, 512x7 | 67.8 | **-18%** |
| ffn_up 5120->17408 | 256x8x3 | 41.8 | kc 3, 768x6 | 35.0 | **-16%** |
| lm_head 5120->248320 | 256x8x40 | 1214.9 | kc 40, 512x5 | 1088.0 | **-10%** |
| ssm_out/attn_out 6144->5120 | 256x8x1 | 18.0 | kc 1, 768x7 | 16.5 | -8% |
| attn q+k+v 5120->14336 | 256x8x2 | 31.1 | kc 3, 512x7 | 29.6 | -5% |
| ffn_down 17408->5120 | 256x8x4 | 40.4 | kc 3, 768x7 | 38.5 | -5% |
| gdn qkv+gate 5120->16384 | 256x8x3 | 32.2 | kc 3, 512x8 | 33.2 | none |

A/B on one machine: `DECODRS_MV_TUNED=0` ignores the tables in `tuned.rs`.

Expected decode gain: about 5% (projection from these kernel times, not yet
measured end to end). `kc` changes the order in which a row's blocks are summed,
so outputs on the L4 change in the last bits; the one- and two-column kernels
still agree bit for bit because they share `kc`.

## 4. Ada FP8 E4M3 path (`kernels/fp8_sm89.ptx`)

Accuracy (`tests/sm89_fp8.rs`, relative L2 error against the CPU reference):
NVFP4 dense 1.75-1.99%, NVFP4 experts 2.14%, MXFP4 dense 1.22-1.95%, MXFP4
experts 1.66%. All within the test's tolerance.

Speed, 4096x4096, n = 512:

| Format | INT8 `q_mma` | FP8 E4M3 | Change |
|---|---|---|---|
| NVFP4 | 0.425 ms (40.4 TFLOPS) | 0.401 ms (42.8 TFLOPS) | **-6%** |
| MXFP4 | 0.274 ms (62.7 TFLOPS) | 0.290 ms (59.2 TFLOPS) | +6% |

`bench q` with FP8 on every eligible product (Inkling NVFP4 expert stacks):

| Product | Rows | INT8 us | FP8 us | Change |
|---|---|---|---|---|
| fp4/exp_gate_up 2304->2304 | 64 | 1530.4 | 1897.1 | +24% |
| fp4/exp_gate_up 2304->2304 | 256 | 1918.6 | 1995.6 | +4% |
| fp4/exp_down 1152->2304 | 64 | 798.7 | 950.6 | +19% |
| fp4/exp_down 1152->2304 | 256 | 1047.8 | 1064.6 | +2% |

Rows 1-16 take the mat-vec path and are unchanged.

So `DECODRS_SM89_FP8` now has two modes (`crates/decodrs-gpu/src/nv/sm89_fp8.rs`):

* `1`: FP8 only for **NVFP4 dense** products, the one case measured faster.
* `all`: every eligible NVFP4 / MXFP4 product (the earlier behaviour), for A/B
  timing and for the accuracy test.

It stays off by default. `tests/sm89_fp8.rs` now times n = 64, 128, 256, 512 and
1024 to find the token count from which FP8 wins on NVFP4 dense, if it wins at all.

## 5. Model kernel benchmarks (L4, us per call)

Decode (rows = 1) is DRAM- or L2-bound; prefill (rows = 256) is compute-bound.

| Kernel | rows = 1 | rows = 256 |
|---|---|---|
| muse/q4k_ffn_glu | 629.4 (251 GB/s) | 3015.4 |
| muse/q4k_ffn_down | 316.6 (249 GB/s) | 1573.2 |
| muse/q4k_lm_head | 3143.5 (254 GB/s) | - |
| nemo/moe_iq3xxs | 49.9 | 5880.9 |
| nemo/lm_head_q5k | 2236.3 (259 GB/s) | 16354.9 |
| q40_decode_lm_head 262144x2816 (Gemma 4) | 1612.4 (258 GB/s) | - |
| attention, n_kv = 8192, attention_g | 98.8 | 1754.7 |

`DECODRS_A100_Q4K_S4=0` made no difference on the L4 (that kernel is used only on
`sm_80`), as expected. The A100 kernel (`q4k_a100.ptx`) is still unmeasured.

## 6. Reproduce

Colab notebook (no Drive mount needed; outputs are saved into the notebook):
build from GitHub at a commit, then

```bash
export DECODRS_CUDA_ARCH=sm_89 PTXAS=/usr/local/cuda/bin/ptxas
cargo test --release -p decodrs-gpu --test resources --test sm89_fp8 -- --nocapture
cargo run --release -p decodrs-gpu --example bench -- --json full.json
cargo run --release -p decodrs-gpu --example bench -- sweep3
cargo run --release -p decodrs-gpu --example bench -- q
DECODRS_SM89_FP8=1   cargo run --release -p decodrs-gpu --example bench -- q
DECODRS_SM89_FP8=all cargo run --release -p decodrs-gpu --example bench -- q
```

CUDA 13.0 `ptxas` rejects any non-ASCII character in a kernel file, even in a
comment (fixed in `227d7ee`; CUDA 13.4 accepts it).
