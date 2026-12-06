# vLLM, SGLang and llama.cpp compared

A short reference for choosing an inference server, and for understanding
where decodrs sits. vLLM and SGLang are both moving quickly; treat the
relative claims as a snapshot and benchmark on your own workload before
committing.

## Summary

| | vLLM | SGLang | llama.cpp |
|---|---|---|---|
| Designed for | Many concurrent users on server GPUs | Many concurrent users; agent and structured workloads | One or a few users on modest hardware |
| Weight formats | fp16/bf16, plus AWQ, GPTQ, bitsandbytes and similar | Similar to vLLM, narrower | GGUF: 1.6–8 bit quantisation, including custom formats |
| Memory needed | Roughly the unquantised model size | Same | A fraction of it |
| Batching | Continuous batching; requests join mid-flight | Continuous batching | Fixed number of slots set at start-up, batched together |
| KV cache | Paged, allocated on demand | Paged, with a radix tree for prefix sharing | Fixed context reserved per slot |
| Prefix reuse | Automatic prefix caching (block hashes) | Core design goal; strongest on heavily shared prefixes | Per-slot prompt cache; very effective for one conversation |
| Structured output | Pluggable grammar backends | Core design goal; fast constrained decoding | GBNF grammars; JSON schema support |
| Hardware | NVIDIA first; AMD and others supported | NVIDIA first | CPU, NVIDIA, AMD, Apple, Vulkan, and more |
| Ecosystem | Largest; most deployment guides and integrations | Smaller, growing fast | Very large on the desktop / local side |
| Multi-GPU and distributed | Yes | Yes | Limited (layer splitting across devices) |

## Why the server engines win at multi-user throughput

1. **Continuous batching.** All active requests are merged into one batch at
   every decode step, and new requests join without waiting.
2. **Paged KV cache.** Memory follows actual usage. llama.cpp reserves a full
   context per slot up front, so adding slots shrinks each slot's context.
3. **Dense batched maths.** Unquantised weights run through tuned batched
   matrix multiplies whose throughput rises almost linearly with batch size
   until the GPU saturates. Quantised kernels built for low memory scale worse.
4. **Scheduling.** Queues, preemption and fairness designed for many users.

## Why llama.cpp wins on small hardware

- Aggressive quantisation makes large models fit at all.
- It runs anywhere, including CPU-only.
- Its per-slot prompt cache makes a single long conversation cheap.

## vLLM versus SGLang

They are close peers; published benchmarks trade the lead by model, hardware
and version.

- Choose **vLLM** for the safest, best-supported option, or for an unusual
  model or quantisation format.
- Choose **SGLang** for agent-style traffic with long shared prefixes, or
  heavy use of constrained output.
- If throughput matters, benchmark both on real traffic.

## Measurements from this machine

RTX 3080 10 GB, Ternary-Bonsai-2-27B, original llama.cpp fork, from
`profiletest/RUNBOOK.md` (2026-12-01):

| Observation | Figure |
|---|---|
| Prefix cache, 16K prompt, cold vs warm prefill | 14,922 ms vs 106 ms (141×) |
| Total throughput at 6 concurrent streams vs 1 | 2.40× |
| Per-stream speed at 6 streams vs 1 | 32.9 vs 86.8 tok/s |
| Usable total context at 1 / 2 / 4 / 6 slots | 73,728 / 65,536 / 40,960 / 16,384 tokens |
| Context per slot at 6 slots | 2,816 tokens |

These show both llama.cpp traits: prefix caching is the highest-value feature
for a single agent, and adding slots costs context faster than it adds
throughput.

## Why neither server engine applies here

- The model's weights are in a ternary format (ggml type 143) that only the
  llama.cpp fork and decodrs can read.
- Converted to fp16 the 27B model needs about 54 GB, against 10 GB of VRAM.

## Where decodrs sits (updated 2026-12-06)

`decodrs` combines the low-VRAM quantized path of llama.cpp with the continuous-batching and
prefix-sharing primitives of vLLM/SGLang, built in pure Rust with hand-written `sm_86` PTX kernels
and only `libcuda.so.1` (no `libcudart` / `cuBLAS` / `NVRTC`):

- **All-in-VRAM throughput & latency:** lane-transposed `32×128` weight cells, low-register batch-1
  streaming GEMV (`39–56` regs), single-launch self-resetting Split-K for skinny-`N` shapes, fused
  GDN/HC epilogues, and unbroken CUDA-graph pass replay.
- **Agentic & concurrent serving (`decodrs-sched`):** paged KV cache with a shared prefix tree,
  single-read shared-prefix tensor-core attention, prefill-first burst scheduling, and optional
  host-backed LRU Paged Experts (`DECODRS_Q4_EXPERT_CACHE`) for 16 GB cards.
- **Speculative decoding:** 1-token MTP on Bonsai and 7-token DFlash2 block drafting with O(1)
  GDN/PLE/KV rollback, exact rejection sampling, and O(1) multi-turn prefix caching on Qwen4-35B-A3B.

## Peer local-first engines: Basalt, Gufo, and Strata (2026-12-06)

Four open-source local-first engines share `decodrs`'s focus on running frontier MoE and hybrid
models (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini) on a single workstation:

| Dimension | `decodrs` | [Basalt](https://github.com/jesdga95/basalt) (`v0.7.0`) | [Gufo](https://github.com/gufo-org/gufo) (`v0.40.0`) | [Strata](https://github.com/Niko1221/Strata) (`v0.2.28`) | [RustingStrata](https://github.com/RustingStudio/RustingStrata) (`v1.6.1`) |
|---|---|---|---|---|---|
| **Language & Runtime** | Pure Rust single binary + hand-written PTX | C++20 + CUDA 13 + Python server | C++20 + HIP + Rust C-ABI single binary | C++20 + CUDA/HIP/SYCL/Metal + Python server | Pure Rust single binary |
| **GPU Stack** | `libcuda.so.1` driver API only (`sm_86`), zero cuBLAS/runtime | `cudart`, `cuBLAS`, TMA, Blackwell FP4 (`sm_120a`) | ROCm/HIP (`hipBLAS`/`rocWMMA`) + AMD XDNA NPU (`libxrt`) | `cudart`, `cuBLAS`, `cuBLASLt` / ROCm / SYCL / Metal | `cudarc` + dynamic `libnvrtc` CUDA (`sm_70+`, zero cuBLAS) + Vulkan 1.3 + HIP |
| **Target Hardware** | NVIDIA `sm_86` (RTX 3080/3090) | **Blackwell `sm_120`/`sm_121` only** (+ optional `sm_89` peer) | **AMD Strix Halo (`gfx1151`) only** (rejects CUDA) | Multi-vendor GPU + AVX-512/AVX2 CPU | NVIDIA `sm_70+`, Vulkan, HIP + CPU |
| **Weight Format** | GGUF directly | Custom `.basalt` v2 packs (converted offline) | GGUF + BF16 safetensors | `.strata` packs + GGUF | GGUF directly |
| **Model Overlap** | `qwen35`, `inkling2_loop`, `qwen3`, `qwen4exp` | `qwen4exp`, `inkling2`, `qwen35`, `deepseek41`, `gemma4`, `glm5next` (**no `qwen3`**) | `qwen4exp`, `inkling2`, `deepseek4` + vision/ASR/TTS/image/video (**no `qwen3` LLM**) | `qwen4exp`, `qwen35moe`, `inkling2`, `hy4flash`, `ling32` (**no `qwen3`**) | Covers every `decodrs` architecture + `gemma4`, `deepseek41`, `glm5next`, `hy4` |
| **MoE Offloading** | GPU-resident + optional LRU Paged Experts (GPU compute over PCIe) | Core design: VRAM + peer GPU + CPU RAM + SSD | Unified 128 GiB Strix Halo RAM | Core design: VRAM hot cache + concurrent CPU expert compute + SSD PLE | Core design: adaptive VRAM hot cache + concurrent CPU expert worker + mmap |
| **Speculative Decoding** | MTP (Bonsai), DFlash2 (Qwen4-35B-A3B, O(1) rollback + exact sampling) | MTP, DFlash2, DSpark, DFly2 (works across batch slots) | DFlash2, MTP, prompt-lookup copying | MTP, prompt-lookup, DFlash2 packs, DSpark | MTP, n-gram/suffix, `--draft-model` socket (registered candidate on Qwen4 DFlash2) |
| **HTTP API** | OpenAI (`/v1/chat/completions`, `/v1/completions`), `/metrics`, hot-reload key file, CORS, RPM/concurrency limits | OpenAI + Anthropic + Responses + vision/video + WebUI | OpenAI + Anthropic + Responses + multimodal | OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (no `/v1/completions`) | OpenAI (`/v1/chat/completions`) + Anthropic + built-in WebUI (no `/v1/completions`) |

### Build & Hardware Gates Verified on This Host (2× RTX 3090 `sm_86`, Ryzen 5950X Zen 3)

- **Basalt (`a942f448`):** Configuring with `-DCMAKE_CUDA_ARCHITECTURES=86` fails cleanly at
  `cmake/target_arch.cmake:28` (`basalt builds for one compute capability, 12.0 or 12.1`), and
  `src/program/gpu_select.cpp` enforces `sm_120`/`sm_121` at runtime. Building with default `sm_120`
  succeeded in 11m 08s (`-DBASALT_MODELS=qwen4exp`), confirming the blocker is strictly hardware
  architecture rather than toolchain.
- **Gufo (`v0.40.0`):** Hard-requires ROCm/HIP targeting `gfx1151` plus `libxrt_coreutil.so` (AMD
  XDNA NPU) and explicitly rejects CUDA at source, link, and runtime boundaries; not buildable for
  GPU on an NVIDIA host.
- **Niko1221/Strata (`209be8e6`, `v0.2.28`):** Built cleanly for `sm_86-real` in 3m 29s
  (`build-sm86/strata`), but running `Qwen3.8-Flash-Next Q2_0` exited at startup because the
  canonical `Q2_0` pack's CPU expert kernel requires `AVX512F + AVX512BW + AVX512VL + AVX512-VNNI +
  AVX512-VBMI` (absent on our Zen 3 Ryzen 5950X), and the HTTP wrapper requires a pre-built
  `pack/full/tokenizer` setup directory.
- **RustingStrata (`f7375279`, `v1.6.1`):** Built cleanly in 4m 26s (`cargo build --release`) and
  ran every local GGUF directly on RTX 3090 with 100% VRAM expert residency (first run NVRTC-compiled
  `kernels.cu` for `sm_86` in ~98 s and cached the cubins).

### Head-to-Head Measurements vs. RustingStrata v1.6.1 (2026-12-06)

Measured on quiet RTX 3090s with identical GGUF files, `--ctx 16384`, FP16 KV cache, `temperature=0`,
and `bench_openai.py run --text bench/prompt.md` (prompts ~90 / 2,000 / 8,200 tokens, 200 generated
tokens, median of 3 runs). Raw logs are stored under `/data/cache/bonsai/opt-logs/compare/`.

**Single-stream HTTP (`bench_openai.py`):**

| Model | GPU | Server | Decode tok/s | decodrs vs. RS | Prefill tok/s | decodrs vs. RS |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (`UD-IQ4_XS`) | 1× 3090 | RustingStrata v1.6.1 | 125.4 / 118.8 / 122.0 | | 669 / 3,320 / 3,528 | |
| | | decodrs (plain) | **155.7 / 151.4 / 151.3** | **+24% / +27% / +24%** | 2,025 / 3,121 / 2,948 | +203% / -6% / -16% |
| | | decodrs + DFlash2 | **257.8 / 189.7 / 169.4** | **+106% / +60% / +39%** | 2,053 / 3,088 / 2,936 | +207% / -7% / -17% |
| Inkling-2-Mini (`UD-Q4_K_XL`) | 1× 3090 | RustingStrata v1.6.1 | 84.5 / 83.2 / 77.4 | | 565 / 1,322 / 1,102 | |
| | | decodrs | **118.6 / 115.6 / 113.6** | **+40% / +39% / +47%** | **1,259 / 2,050 / 1,892** | **+123% / +55% / +72%** |
| Qwen3.8-Flash-Next (`Q2_0`) | 2× 3090 | RustingStrata v1.6.1 | 80.2 / 80.3 / 78.2 | | 442 / 1,973 / 2,667 | |
| | | decodrs | **104.2 / 102.5 / 102.8** | **+30% / +28% / +31%** | **1,699 / 3,239 / 2,254** | **+284% / +64% / -15%** |
| Qwen3-0.6B (`BF16`) | 1× 3090 | RustingStrata v1.6.1 | **460.4 / 385.8 / 291.7** | | 2,894 / 11,768 / 9,422 | |
| | | decodrs | 437.2 / 374.2 / 288.9 | -5% / -3% / -1% | **8,137 / 21,984 / 13,078** | **+181% / +87% / +39%** |
| Qwen3-0.6B (`Q8_0`) | 1× 3090 | RustingStrata v1.6.1 | **600.7 / 482.8 / 345.2** | | 3,089 / 9,857 / 8,951 | |
| | | decodrs | 560.0 / 466.2 / 335.3 | -7% / -3% / -3% | **10,295 / 23,006 / 13,528** | **+233% / +133% / +51%** |

**Multi-concurrency HTTP (`Qwen3-0.6B BF16`, 1× 3090, `/v1/chat/completions`, 128 generated tokens per request, `--parallel 64`, `ctx=4096`):**

| Server | c = 1 | c = 8 | c = 32 | c = 64 |
|---|---|---|---|---|
| RustingStrata v1.6.1 | 356.4 tok/s | 1,713.4 tok/s | 4,887.2 tok/s | 6,734.7 tok/s |
| **decodrs** | **447.8 tok/s** | **3,221.1 tok/s** | **8,153.0 tok/s** | **12,090.8 tok/s** |
| **decodrs vs. RS** | **+26%** | **+88%** | **+67%** | **+80%** |

**Takeaways:**
- On large MoE/hybrid models (Qwen4-35B-A3B, Inkling-2-Mini, Qwen3.8-Flash-Next), `decodrs`'s
  hand-written `sm_86` PTX kernels, Split-K HC mixers, and CUDA-graph pass replay deliver
  **`+24%` to `+47%`** higher plain decode throughput (and up to **`2.06×`** with DFlash2).
- On tiny dense single-stream decode (Qwen3-0.6B `c = 1`), RustingStrata is `1%–7%` faster at
  decode (less per-step scheduler overhead), while `decodrs` is **`1.4×–3.3×` faster on prefill**
  and **`1.67×–1.88×` faster under concurrent batching (`c = 8..64`)**.
- Choose **RustingStrata** when you need Vulkan/HIP portability, hybrid CPU+GPU offloading for models
  far larger than VRAM, or a built-in WebUI; choose **Basalt** on Blackwell (`sm_120`) or **Gufo**
  on AMD Strix Halo (`gfx1151`); choose **`decodrs`** for maximum all-in-VRAM throughput,
  concurrent agentic serving, and minimal dependencies on NVIDIA Ampere GPUs.
