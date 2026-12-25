# Qwen4-35B-A3B MTP & 1M Context: `decodrs` vs `sudoingX/qwen4-35b-mtp` (`llama.cpp`)

Head-to-head, like-for-like benchmark and architectural comparison of **`decodrs`** against
[`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) on a single **24 GB NVIDIA RTX 3090**
using the **exact same GGUF file** (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ4_XS`, 2 shards), including
built-in NextN/MTP (`blk.40`), `sudoingX`'s unmodified `probe.py`, a real-code context-depth ladder
across FP16 and `q4_0` KV caches up to 263K, and the **1,048,576 (1M) context** configuration with
Needle-in-a-Haystack retrieval evaluation.

---

## Executive Summary

| Benchmark (same `UD-IQ4_XS` GGUF, 1× RTX 3090) | `sudoingX` (`llama.cpp b13042`) | `decodrs` (built-in MTP `n2`) | `decodrs` (DFlash2) | `decodrs` vs `llama.cpp` |
|---|---:|---:|---:|---:|
| **`probe.py` — Plain (MTP off)** | 115.4 tok/s | 158.8 tok/s *(plain)* | — | **+37.6%** (`1.38×`) |
| **`probe.py` — Built-in MTP `n-max 2`** | 186.8 tok/s *(82% acc)* | **257.7 tok/s** *(81% acc)* | **439.5 tok/s** *(72% acc)* | **+37.9% MTP** / **2.35× DFlash2** |
| **FP16 KV @ 49–63K deep** *(code prompt)* | 136.2 tok/s *(MTP n2)* | **201.2 tok/s** *(MTP n2)* | 125.2 tok/s *(2K win)* | **+47.7%** (`1.48×`) |
| **121.6K deep** *(128K class, all-resident)* | 134.8 tok/s *(f16 MTP n2)* | **196.7 tok/s** *(q4_0 MTP n2)* | — | **+45.9%** (`1.46×`) |
| **263.0K deep (`q4_0` KV, plain)** | 35.4 tok/s *(dense fallback)* | **121.1 tok/s** *(plain, sparse QSA)* | — | **+242.1%** (`3.42×`) |
| **263.0K deep (`q4_0` KV, MTP `n-max 2`)** | 71.5 tok/s *(66% acc)* | **150.3 tok/s** *(cache=240, 61% acc)* | — | **+110.2%** (`2.10×`) |
| **1M Setup (`-c 1048576`, `q4_0` KV) @ 1K** | 63.3 tok/s\* *(MTP off)* | **106.6 tok/s** *(plain, cache=160)* | — | **+68.4%** (`1.68×`) |
| **1M Setup (`-c 1048576`, `q4_0` KV) @ 261K** | 30.6 tok/s\* *(256K)* | **86.3 tok/s** *(needle PASS)* | — | **+182.0%** (`2.82×`) |
| **1M Setup (`-c 1048576`, `q4_0` KV) @ 622K** | 19.8 tok/s\* *(512K)* | **68.9 tok/s** *(needle PASS)* | — | **+248.0%** (`3.48×`) |
| **Greedy exactness (512 tok vs plain)** | Diverges at char 655 | **100% bit-identical (`n1..n4`)** | **100% bit-identical** | Strict batch invariance |

*\* `llama.cpp` 1M rows are `sudoingX`'s published RTX 3090 numbers (`sweeps/rtx-3090.md`, `b12974`, `--n-cpu-moe 16`). All other `llama.cpp` rows were measured fresh on this exact machine with upstream `b13042`.*

### Where each setup wins (honest trade-offs)

- **`decodrs` wins decisively on decode throughput everywhere (`+38%` to `3.48×`)**:
  - **+38% faster baseline & built-in MTP** (`257.7` vs `186.8 tok/s` on `probe.py`) from hand-written sm_86 PTX kernels, CUDA-graph pass replay for both verify (`K = n_max + 1`) and O(1) recurrent rollback, and skipping redundant MTP catch-up on token 0 (which draft step 0 already computed).
  - **2.1× to 3.5× faster at long context on `q4_0` KV** (`121.1` plain / `150.3` MTP vs `35.4` plain / `71.5` MTP at 263K; `68.9` vs `19.8 tok/s` at 512K–622K in the 1M preset), because `decodrs`'s planar `q4_0` KV kernels (`q4_prep_q4.ptx` + `q4_attn_q4_*.ptx`) **keep QSA sparse top-2048 selection active**, whereas `llama.cpp` falls back to dense attention on quantized KV.
  - **439.5 tok/s on short-context code generation with DFlash2** (optional 287 MiB parallel block-8 drafter), `2.35×` `llama.cpp` MTP `n2`.
  - **100% bit-identical greedy output** across all speculative modes (`MTP n1..n4` and `DFlash2`) vs plain autoregressive decode.
- **`llama.cpp` (`sudoingX`) wins on two specific axes**:
  - **Higher all-resident FP16 context ceiling on 1× 24 GB card (`131K` vs `~78K` MTP / `~105K` plain)**: `decodrs` pre-repacks `IQ4_XS` from 136 B on-disk blocks into 144 B aligned device blocks (`+1.0 GiB` VRAM) and stores QSA raw+pooled indexer keys in the page pool (`23.1 KiB/tok` FP16). With `q4_0` KV (`-ctk q4_0 -ctv q4_0`), `decodrs` removes this bottleneck and fits `202K` with MTP (`330K+` plain) all-in-VRAM — and runs `196.7 tok/s` at 122K (`+45.9%` faster than `llama.cpp` FP16 MTP).
  - **Faster long-prompt prefill in the 1× 3090 1M preset (`~780 tok/s` vs `~435–440 tok/s`)**: Under `DECODRS_Q4_EXPERT_CACHE=160` (GPU LRU Paged Experts), decode hits the cache heavily (`68.9–106.6 tok/s`), but 256-token prefill chunks activate nearly all 256 experts per layer and trigger synchronous PCIe DMA uploads. `llama.cpp --n-cpu-moe 16` instead runs 16 layers of MoE in parallel on host CPU AVX/OpenMP during prefill (`~780 tok/s` prefill, at the cost of `11.6–63.3 tok/s` decode). On 2× RTX 3090 (`--backend gpu2 --placement split -c 1048576`), `decodrs` holds 1M context in **lossless FP16 KV with 100% GPU-resident experts**.

---

## Hardware, Model & Software Versions

| Component | Exact Specification |
|---|---|
| **GPU** | 1× NVIDIA GeForce RTX 3090 (24,576 MiB GDDR6X, 936 GB/s, sm_86), quiet (`0%` util, `26 MiB` idle before each run) |
| **Model GGUF** | `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`, 18.26 GiB shard 1 + 10.7 GiB PLE n-gram table shard 2, 40 trunk layers + built-in MTP `blk.40`) |
| **Optional DFlash2 GGUF** | `RadixArk/Qwen4-35B-A3B-Dflash2.gguf` (287 MiB GPU weights, block size 8, 2K sliding window) |
| **Reference (`sudoingX`)** | [`sudoingX/qwen4-35b-mtp`](https://github.com/sudoingX/qwen4-35b-mtp) presets & unmodified `probe.py`, backed by upstream `llama.cpp` **`b13042`** (`90a6562`, built with `CUDA 13.3`, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`) |
| **`decodrs`** | `main` (built `--release`, sm_86 PTX→SASS cubins via `ptxas -O3`, zero CUDA runtime libraries) |
| **Measurement Date** | 2026-12-07 |

### Features added to `decodrs` for a true like-for-like comparison

1. **Native Qwen4 Built-in MTP (`blk.40`, `--spec-type draft-mtp --spec-draft-n-max N`)** ([`crates/decodrs-model/src/qwen4/mtp/`](../crates/decodrs-model/src/qwen4/mtp/)):
   - Implements the exact `qwen4exp::graph_mtp` math (`enorm`, full-width `8192`-dim `hnorm`, per-stream `eh_proj`, 1-layer QSA attention + MoE `blk.40`, `nextn.hc_head_*`, shared target `lm_head` with zero weight duplication).
   - Reuses `Qwen4Batch`'s CUDA-graph `eval_verify` + O(1) `commit_verify` recurrent rollback (for all 30 GDN layers + PLE conv state).
   - Avoids `llama.cpp`'s redundant MTP catch-up on verify token 0 (draft step 0 already populated MTP KV cell `pos` with `(pending_h, cur_tok)`), running `0` catch-up rows on rejection and `a` rows when `a` drafts are accepted.
2. **Planar `q4_0` Sparse QSA KV Cache (`-ctk q4_0 -ctv q4_0` / `DECODRS_Q4_KV=q4_0`)** ([`q4_prep_q4.ptx`](../crates/decodrs-gpu/kernels/q4_prep_q4.ptx), [`q4_attn_q4_body.inc`](../crates/decodrs-gpu/kernels/q4_attn_q4_body.inc)):
   - Stores K and V in 16-byte-aligned planar `Q4_0` (`144 bytes` per 256-dim head = `128 B` packed signed nibbles + `16 B` of 8 `f16` scales; `3.56×` smaller than FP16, exact same byte size as GGML `Q4_0`) while keeping indexer raw/pooled keys in FP16 and **QSA sparse top-2048 selection 100% active**.
   - Verified bit-exact against `CpuBackend` (`0` cache byte mismatches, `< 5.4e-7` attention diff) with `0` stack spills in [`q4_kv_q4.rs`](../crates/decodrs-gpu/tests/q4_kv_q4.rs) and [`resources.rs`](../crates/decodrs-gpu/tests/resources.rs).
3. **32 MiB Weight Slab Allocator** ([`nv/mod.rs`](../crates/decodrs-gpu/src/nv/mod.rs)) & **64 MiB HTTP Body Limit** ([`lib.rs`](../crates/decodrs-server/src/lib.rs)):
   - Recovers `~330 MiB` of VRAM previously lost to CUDA's 2 MiB per-allocation page rounding across small dense weights and norms, and allows full 1M-token JSON payloads over HTTP (Axum's default 2 MiB limit rejects `>~650K`-token prompts with HTTP 413).

---

## 1. `probe.py` Head-to-Head & `n-max` Sweep

Exact `sudoingX/qwen4-35b-mtp/probe.py` workload (`"Write a Python function is_prime(n), then say in one sentence how it works."`, `max_tokens=512`, `temperature=0`, `top_k=1`, 1 warmup of 32 tokens + **median of 3 runs**):

| Server & Mode | KV / Context | Median tok/s | Mean tok/s | Drafts Accepted | Idle VRAM | vs `llama.cpp` same mode |
|---|---|---:|---:|---:|---:|---:|
| `llama.cpp b13042` plain (`--no-mtp`) | f16 / 131K | 115.4 | 115.7 | off | 22,562 MiB | baseline |
| `llama.cpp b13042` MTP `n-max 1` | f16 / 131K | 168.3 | 167.3 | 251 / 260 (97%) | 23,730 MiB | baseline |
| `llama.cpp b13042` MTP `n-max 2` *(default)* | f16 / 131K | 186.8 | 186.9 | 317 / 386 (82%) | 23,732 MiB | baseline *(b12974: 177.7)* |
| `llama.cpp b13042` MTP `n-max 3` | f16 / 131K | 184.9 | 185.1 | 343 / 503 (68%) | 23,732 MiB | baseline |
| `llama.cpp b13042` MTP `n-max 4` | f16 / 131K | 173.0 | 172.5 | 346 / 656 (53%) | 23,734 MiB | baseline |
| **`decodrs` plain** | f16 / 64K | **158.8** | 158.3 | off | 23,356 MiB | **+37.6%** (`1.38×`) |
| **`decodrs` MTP `n-max 1`** | f16 / 64K | **232.7** | 231.0 | 251 / 261 (96%) | 23,582 MiB | **+38.3%** (`1.38×`) |
| **`decodrs` MTP `n-max 2`** *(default)* | f16 / 64K | **257.7** | 255.1 | 317 / 389 (81%) | 23,584 MiB | **+37.9%** *(+45.0% vs b12974)* |
| **`decodrs` MTP `n-max 3`** | f16 / 64K | **252.1** | 249.7 | 339 / 516 (66%) | 23,586 MiB | **+36.3%** (`1.36×`) |
| **`decodrs` MTP `n-max 4`** | f16 / 64K | **232.4** | 230.5 | 346 / 659 (53%) | 23,586 MiB | **+34.3%** (`1.34×`) |
| **`decodrs` MTP `n-max 2` (`q4_0` KV)** | `q4_0` / 131K | **255.9** | 253.6 | 316 / 391 (81%) | 23,582 MiB | **+37.0%** *(vs llama f16)* |
| **`decodrs` DFlash2** *(optional 287 MiB)* | f16 / 64K | **439.5** | 430.5 | 427 / 595 (72%) | 23,206 MiB | **2.35×** *(vs llama MTP n2)* |
| **`decodrs` DFlash2 (`q4_0` KV)** | `q4_0` / 131K | **387.0** | 382.2 | 416 / 672 (62%) | 23,206 MiB | **2.07×** *(vs llama MTP n2)* |

**Key observations:**

- **Identical MTP acceptance curve**: Both engines peak at **`n-max 2`** with literally the same `317` accepted drafts (`81–82%` acceptance, `+62.3%` speedup over plain on `decodrs`, `+61.9%` on `llama.cpp`), confirming our `blk.40` implementation matches upstream mathematically.
- **Strict greedy exactness**: All five `decodrs` speculative configurations (`MTP n1`, `n2`, `n3`, `n4`, and `DFlash2`) produced **100% character-for-character identical 512-token outputs** to plain `decodrs`. `llama.cpp` plain vs `llama.cpp` MTP `n2` matched for the first 655 characters and then broke a single punctuation tie (`i=5 (` vs `i=5:`) due to batch-1 vs batch-3 GEMM floating-point differences.

---

## 2. Context-Depth Ladder (FP16 & `q4_0` KV, 1K → 263K)

Real non-repetitive Rust/C++/PTX source-code corpus prompt asking for 5 architectural patterns and a summary (`max_tokens=256`, `temperature=0`, `top_k=1`, `cache_prompt=false`, 1× RTX 3090).

### 2A. FP16 KV Cache

| Actual Depth | `llama.cpp` Plain (f16) | `llama.cpp` MTP `n2` (f16) | `decodrs` Plain (f16) | `decodrs` MTP `n2` (f16) | `decodrs` DFlash2 (f16) |
|---:|---:|---:|---:|---:|---:|
| **~1K** *(984 tok)* | 114.2 tok/s | 137.9 *(49%)* | **152.7 tok/s** *(+34%)* | **188.1** *(50%, +36%)* | 127.6 *(16%)* |
| **~24–30K** | 107.7 *(29.9K)* | 138.9 *(29.9K, 58%)* | **151.5** *(29.9K, +41%)* | **202.4** *(23.6K, 63%, +46%)* | 136.0 *(29.9K, 23%)* |
| **~49–63K** | 103.5 *(62.5K)* | 136.2 *(62.5K, 58%)* | **151.0** *(62.5K, +46%)* | **201.2** *(48.6K, 63%, +48%)* | 125.2 *(62.5K, 21%)* |
| **121.6K** *(128K class)* | 96.1 tok/s | 134.8 *(67%)* | *(use `q4_0` below)* | *(use `q4_0`: **196.7**)* | — |

**Prefill throughput (FP16, 30K–63K):** `llama.cpp` plain `3,350–3,368 tok/s` (`2,725–2,955` with MTP catch-up); `decodrs` plain `2,774–2,798 tok/s` (`2,631–2,663` with MTP catch-up; `3,147 tok/s` at 1K vs `llama.cpp`'s `2,100 tok/s`).

**Crucial finding — Built-in MTP vs DFlash2 at long context:**
On short prompts (`probe.py`), DFlash2's 7-token parallel block drafting reaches **439.5 tok/s** (72% accepted). On long-context summarization (`30K–63K` deep), DFlash2's **2,048-token sliding window** cannot see the earlier codebase, dropping acceptance to `16–23%` (`125–136 tok/s`, slower than plain `151 tok/s`). Built-in MTP (`blk.40`) has **full QSA sparse attention over the entire context**, sustaining `63–67%` acceptance and **201.2 tok/s** — making built-in MTP the clear choice for long-context RAG and repository-scale coding, while DFlash2 dominates short-context generation.

### 2B. `q4_0` KV Cache (`-c 278528 -ctk q4_0 -ctv q4_0`, `long` preset, 1× RTX 3090)

| Actual Depth | `llama.cpp` Plain (`q4_0`) | `llama.cpp` MTP `n2` (`q4_0`) | `decodrs` Plain (`q4_0`, 100% GPU) | `decodrs` MTP `n2` (`q4_0`, 100% GPU) | `decodrs` MTP `n2` (`q4_0`, `cache=240`) |
|---:|---:|---:|---:|---:|---:|
| **984** *(1K)* | 111.9 tok/s | 153.9 *(63%)* | **155.4 tok/s** *(+39%)* | **178.1** *(53%, +16%)* | — |
| **29,901** *(30K)* | 91.7 tok/s | 142.6 *(71%)* | **148.9 tok/s** *(+62%)* | **200.2** *(61%, +40%)* | — |
| **121,568** *(122K)* | — | — | — | **196.7** *(66%)* | **173.1** *(66%)* |
| **159,249** *(159K)* | 49.0 tok/s | 88.2 *(63%)* | **132.1 tok/s** *(2.70×)* | **188.7** *(at 184.2K, 67%)* | — |
| **263,009** *(263K)* | **35.4 tok/s** | **71.5** *(66%)* | **121.1 tok/s** (**3.42×** plain / **+69%** vs MTP) | *(ceiling ~202K all-res)* | **150.3** (**4.25×** plain / **2.10×** MTP, 61%) |

**Why `decodrs` pulls away so dramatically on `q4_0` KV:**
As documented in [`sudoingX/sweeps/rtx-3090.md`](https://github.com/sudoingX/qwen4-35b-mtp/blob/main/sweeps/rtx-3090.md), `llama.cpp`'s single-token decode on quantized `q4_0` KV falls back to a **dense attention kernel**, scanning all `263,009` KV rows per layer instead of Qwen4's sparse top-2,048 selection — collapsing plain decode from `111.9 → 35.4 tok/s` (`-68%`). `decodrs`'s planar `q4_0` attention kernels (`q4_attn_q4_h4.ptx`) **preserve QSA sparse top-2,048 selection at every depth**, reading only `2,048 × 576 B = 1.12 MiB` of K/V per layer even at 263K deep — keeping plain decode at **121.1 tok/s** (`3.42×` faster than `llama.cpp` plain, and `+69%` faster than `llama.cpp` even with MTP enabled) and reaching **150.3 tok/s** with built-in MTP (`2.10×` `llama.cpp` MTP).

---

## 3. 1,048,576 (1M) Context Setup & Needle-in-a-Haystack Retrieval Eval

Like-for-like **1M context (`-c 1048576 -ctk q4_0 -ctv q4_0`)** on a **single 24 GB RTX 3090**:

- **`sudoingX` `./serve.sh 1m`**: `llama-server -c 1048576 -ctk q4_0 -ctv q4_0 --n-cpu-moe 16 --parallel 1 --fit off` (offloads 16 whole MoE layers to CPU; MTP off; `23,788 MiB` VRAM, `17.6 GiB` Host RAM).
- **`decodrs` 1× 3090 1M**: `DECODRS_Q4_EXPERT_CACHE=160 decodrs-server -c 1048576 -ctk q4_0 -ctv q4_0 --placement replica` (keeps **160 / 256 = 62.5%** of experts per layer in a GPU LRU cache across all 40 layers, pre-packed in host RAM, with a **`9,156 MiB` KV pool** where a full `1,048,576`-token sequence needs `9,027 MiB` and fits cleanly on-GPU; `23,356 MiB` idle VRAM, `21.2 GiB` Host RSS).
- **`decodrs` 1× 3090 1M + Built-in MTP `n2`**: `DECODRS_Q4_EXPERT_CACHE=136 decodrs-server -c 1048576 -ctk q4_0 -ctv q4_0 --placement replica --spec-type draft-mtp --spec-draft-n-max 2` (loads full 1M context **plus** `blk.40` MTP inside 24 GB: `23,328 MiB` idle VRAM, `26.4 GiB` Host RSS).

Each depth embeds a unique passkey (`ORION-XXXX-ALPHA`) at the **50% midpoint** of the source-code archive and checks exact passkey recovery alongside decode/prefill throughput (`max_tokens=160`, greedy):

| Context Depth | `sudoingX` 1M (`llama.cpp --n-cpu-moe 16`)\* | `decodrs` 1× 3090 1M (`q4_0` + `EXPERT_CACHE=160`) | `decodrs` Prefill / TTFT | Needle Retrieval | `decodrs` Decode Speedup |
|---:|---:|---:|---:|---:|---:|
| **~1K** *(828 tok)* | 63.3 tok/s | **106.6 tok/s** *(MTP `cache=136`: 102.6, 60% acc)* | 300.5 tok/s (`2.8s`) | **PASS** | **+68.4%** (`1.68×`) |
| **~256–261K** *(260,643 tok)* | 30.6 tok/s | **86.3 tok/s** | 440.2 tok/s (`592.1s`) | **PASS** | **+182.0%** (`2.82×`) |
| **~512–622K** *(621,804 tok)* | 19.8 tok/s *(512K)* | **68.9 tok/s** *(at 621.8K, +21% deeper)* | 434.7 tok/s (`1,430.4s`) | **PASS** | **+248.0%** (`3.48×`) |
| **1,048,576** *(full 1M)* | 11.6 tok/s *(22m TTFT)* | *Capacity verified (`9,027 / 9,156 MiB` pool); see note below* | ~435 tok/s *(~38m est.)* | — | — |

*\* `sudoingX` 1M numbers are from [`sweeps/rtx-3090.md`](https://github.com/sudoingX/qwen4-35b-mtp/blob/main/sweeps/rtx-3090.md) (`b12974`, `--n-cpu-moe 16`, 23,788 MiB VRAM).*

**Notes on the 1M run:**

1. **100% Needle-in-a-Haystack accuracy on planar `q4_0` KV**: `decodrs` retrieved the exact midpoint passkey (`ORION-7429-ALPHA`, `ORION-7540-ALPHA`, `ORION-7651-ALPHA`) at `828`, `260,643`, and `621,804` tokens deep with zero corruption, proving planar `q4_0` KV preserves long-range retrieval fidelity.
2. **HTTP payload limit caught & fixed**: During the run, the `1,020K`-token prompt (`~2.73 MB` JSON) hit Axum's default 2 MiB body cap (`HTTP 413: Payload Too Large`). We raised `DefaultBodyLimit` to `64 MiB` in [`crates/decodrs-server/src/lib.rs`](../crates/decodrs-server/src/lib.rs) so 1M-token prompts work out of the box over HTTP.
3. **Decode vs prefill trade-off at 1M on 1 card**:
   - **Decode (`2.8×–3.5×` faster on `decodrs`)**: Single-token decode activates only 8 of 256 experts per layer (with strong temporal locality across consecutive tokens), so the 160-slot GPU LRU cache stays hot and `q4_0` sparse QSA reads only 2,048 keys/layer.
   - **Prefill (`~435 tok/s` on `decodrs` vs `~780 tok/s` on `llama.cpp`)**: A 256-token prefill chunk touches almost all 256 experts per layer, causing ~96 synchronous PCIe DMA uploads per layer. A straightforward future optimization for `decodrs` is adding a host-CPU GEMM fallback for evicted experts during large prefill chunks (or double-buffered async DMA).
   - **2× RTX 3090 lossless 1M option**: With two 24 GB cards (`--backend gpu2 --placement split -c 1048576`), `decodrs` fits the full `1,048,576`-token context in **lossless FP16 KV with 100% GPU-resident experts** (`~9.85 GiB` weights + `11.56 GiB` FP16 KV per card < 24 GB), avoiding both KV quantization and expert paging altogether. Measured 2026-12-08: each card gets a KV pool of `12,432 MiB` (4,301 units), and a full 1M sequence takes 4,111 units per card. Built-in MTP does **not** fit at 1M on two cards (its head and KV take `2,972 MiB`, leaving 3,330 units); with MTP the largest context that fits is about 840K, and `-c 819200` (800K) leaves room for about 20 checkpoints (see [section 4](#4-how-to-replicate)).

---

## 4. How to replicate

These steps reproduce the two drafting setups (built-in MTP and DFlash2) on one RTX 3090, then
check them with the same benchmarks. They assume Linux, an NVIDIA driver, and the CUDA toolkit's
`ptxas` (optional, see the [README](../README.md#installation)).

### 4.1 Build `decodrs`

```bash
git clone https://github.com/lingster/decodrs.git && cd decodrs
PTXAS=/opt/cuda/bin/ptxas cargo build --release -p decodrs-server
export PATH="$PWD/target/release:$PATH"
```

### 4.2 Download the model (both setups)

`pip install -U huggingface_hub` gives the `hf` command. Both shards are needed; pass the first
to `-m`, and the server finds the second beside it.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ4_XS/*' --local-dir models   # 32 GB
MODEL=$PWD/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

The built-in MTP head (`blk.40`) is inside this GGUF: MTP needs nothing else.

### 4.3 Convert the DFlash2 drafter (DFlash2 only)

DFlash2 is a separate 287 MiB drafter published as safetensors. Convert it once (about 3 s):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch safetensors numpy
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir hf/dflash2
python3 tools/convert_dflash2_gguf.py --hf-dir hf/dflash2 --out models/Qwen4-35B-A3B-Dflash2.gguf
```

### 4.4 Launch: built-in MTP, 128K-class context (best at long context)

```bash
decodrs-server -m "$MODEL" -c 200704 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --port 8080
```

- `--spec-type draft-mtp --spec-draft-n-max 2` drafts with the model's own MTP head, two tokens
  per step (the fastest `n-max` in [section 1](#1-probepy-head-to-head--n-max-sweep)).
- `-ctk q4_0 -ctv q4_0` stores the KV cache as planar `q4_0`. It is required for 128K and more
  on one card: with an FP16 cache and MTP, one 24 GB card fits about 78K. With `q4_0` it fits
  about 202K, so `-c 200704`; use `-c 131072` if you want exactly 128K.

### 4.5 Launch: DFlash2, 128K context (best on short prompts)

```bash
DECODRS_Q4_DFLASH=$PWD/models/Qwen4-35B-A3B-Dflash2.gguf \
  decodrs-server -m "$MODEL" -c 131072 -ctk q4_0 -ctv q4_0 --port 8080
```

- Setting `DECODRS_Q4_DFLASH` turns DFlash2 on and MTP off: a `--spec-type draft-mtp` flag is
  ignored while it is set. The two drafters cannot run together.
- DFlash2 drafts a block of 7 tokens but only sees the last 2,048 tokens of context, so on long
  prompts its acceptance falls to about 24% and it is slower than MTP (table below).

Load takes about 40 to 80 s (18 GiB of weights). The server is ready when its log prints
`listening on http://127.0.0.1:8080`.

### 4.6 Measure

Short prompt: `sudoingX`'s unmodified `probe.py` (the `is_prime` chat, greedy, 512 tokens out, one
warmup, then the median):

```bash
git clone https://github.com/sudoingX/qwen4-35b-mtp.git
python3 qwen4-35b-mtp/probe.py http://127.0.0.1:8080 --runs 5
```

Deep context: [`bench/depth_bench.py`](../bench/depth_bench.py) cuts the `.rs`, `.ptx` and `.py`
files of a decodrs checkout to an exact token count with the server's `/tokenize`, asks for a
summary (greedy, 256 tokens out, `cache_prompt: false`) and prints the server's timings for each
run. The prompt is built from the files, so check out the commit used below to get the same
121,651-token prompt:

```bash
git worktree add --detach ../decodrs-a6d4bc4 a6d4bc4
python3 bench/depth_bench.py http://127.0.0.1:8080 ../decodrs-a6d4bc4 121600 3
```

Keep the card idle (`nvidia-smi` shows only the server) and the host quiet (1-minute load under 2)
while timing. The prompt text changes the share of drafts accepted and with it the speed, so
compare setups on the same prompt and the same commit.

### 4.7 Re-measured results (2026-12-09, one RTX 3090 each, `main` at `a6d4bc4`)

| Setup | Short prompt (`probe.py`, median of 5) | 121.6K deep (`depth_bench.py`) |
|---|---:|---:|
| Built-in MTP `n-max 2`, `q4_0` KV, `-c 200704` | **257.6 tok/s** (81% accepted) | **190.3 tok/s** (61% accepted) |
| DFlash2, `q4_0` KV, `-c 131072` | **385.8 tok/s** (62% accepted) | 135.4 tok/s (24% accepted) |

- The short-prompt numbers match the earlier runs in [section 1](#1-probepy-head-to-head--n-max-sweep)
  (257.7 and 387.0 tok/s).
- MTP at 121.6K is below the 196.7 tok/s in [section 2B](#2b-q4_0-kv-cache--c-278528--ctk-q4_0--ctv-q4_0-long-preset-1-rtx-3090)
  because the prompt differs: this repository's source accepts 61% of drafts, the earlier corpus
  66%. Run alone on an idle host it gave 189.5 / 190.3 / 190.3 tok/s; run beside the DFlash2
  setup on the second card, 187.0 / 190.5.
- Prefill at 121.6K: 2,570 to 2,680 tok/s for both setups (about 46 s to the first token).
- Pick MTP when prompts are long (agents, repository-scale coding), DFlash2 when they are short.

### 4.8 Two RTX 3090s

```bash
# A whole copy per card, two requests at once (about 155-163 tok/s each, short prompts)
decodrs-server -m "$MODEL" --backend gpu2 -np 2 -c 65536 \
  --spec-type draft-mtp --spec-draft-n-max 2 --port 8080

# One copy split over both cards, 800K context with MTP (FP16 KV)
decodrs-server -m "$MODEL" --backend gpu2 --placement split -c 819200 \
  --spec-type draft-mtp --spec-draft-n-max 2 --port 8080

# One copy split over both cards, full 1M context (FP16 KV; MTP does not fit at 1M)
decodrs-server -m "$MODEL" --backend gpu2 --placement split -c 1048576 --spec-type none --port 8080
```

These two-card speeds were checked on single short requests only (2026-12-08: 800K with MTP about
182 tok/s, 1M without drafting about 157 tok/s); no deep-context runs were made.

### All `decodrs` presets used in this comparison

```bash
MODEL=/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Fast (short/medium context, FP16 KV, built-in MTP n-max 2 — 257.7 tok/s on probe.py)
decodrs-server -m "$MODEL" -c 65536 --spec-type draft-mtp --spec-draft-n-max 2 --port 8080

# Fastest short-context coding (optional DFlash2 drafter — 439.5 tok/s on probe.py)
DECODRS_Q4_DFLASH=/path/to/Qwen4-35B-A3B-Dflash2.gguf \
  decodrs-server -m "$MODEL" -c 65536 --port 8080

# Long context (131K–200K all-in-VRAM, planar q4_0 sparse KV + built-in MTP — 196.7 tok/s @ 122K)
decodrs-server -m "$MODEL" -c 200704 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --port 8080

# 278K context (1x RTX 3090, planar q4_0 sparse KV, plain 121.1 tok/s or MTP 150.3 tok/s @ 263K)
decodrs-server -m "$MODEL" -c 278528 -ctk q4_0 -ctv q4_0 --port 8080
# With built-in MTP at 278K:
DECODRS_Q4_EXPERT_CACHE=240 decodrs-server -m "$MODEL" -c 278528 -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --port 8080

# 1M context on a SINGLE 24 GB RTX 3090 (planar q4_0 sparse KV + GPU LRU Paged Experts)
DECODRS_Q4_EXPERT_CACHE=160 decodrs-server -m "$MODEL" -c 1048576 -ctk q4_0 -ctv q4_0 \
  --placement replica --port 8080

# 1M context on 2x RTX 3090 (lossless FP16 KV, 100% GPU-resident weights)
decodrs-server -m "$MODEL" -c 1048576 --backend gpu2 --placement split --port 8080
```

### Reference `llama.cpp b13042` (`sudoingX/qwen4-35b-mtp`) commands tested

```bash
# fast (131K f16, MTP n-max 2)
llama-server -m "$MODEL" -ngl 99 -fa on -c 131072 -ctk f16 -ctv f16 \
  --parallel 1 --fit off --spec-type draft-mtp --spec-draft-n-max 2 --port 8080

# long (278K q4_0, MTP n-max 2)
llama-server -m "$MODEL" -ngl 99 -fa on -c 278528 -ctk q4_0 -ctv q4_0 \
  --parallel 1 --fit off --spec-type draft-mtp --spec-draft-n-max 2 --port 8080

# 1m (1M q4_0, --n-cpu-moe 16, MTP off)
llama-server -m "$MODEL" -ngl 99 -fa on -c 1048576 -ctk q4_0 -ctv q4_0 \
  --n-cpu-moe 16 --parallel 1 --fit off --port 8080
```
