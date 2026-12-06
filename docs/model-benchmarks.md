# Model benchmarks: every model served by decodrs, side by side

One record per model ported to this engine, measured the same way, so a new model can be put
next to the others. Numbers are copied from the per-model reports named in each section; a cell
that was not measured says so. Nothing here is estimated unless it is marked as an expectation.

Hardware for everything below: two RTX 3090 (GA102, 82 SMs, 24 GB, no ECC), PCIe Gen 4 x8 each
under load, Ryzen 5950X, 62 GB of host RAM. Measured read ceiling: 828 GB/s per card
(`cargo run --release -p decodrs-gpu --example bench -- ceiling`).

## 1. How each number is measured

| Metric | Tool and settings |
|---|---|
| Single-stream prefill and decode | Client-side timing of one request at three prompt sizes (short, about 2K, about 8K tokens), 200 generated tokens, temperature 0, prompt cache off. Bonsai: `bench/qbench.py`, second of two runs. Inkling: `.claude/skills/gguf-port/scripts/bench_openai.py`, median of 3, prompt token counts checked equal to the reference's. |
| Decode ceiling | Bytes of weights read per decoded token divided into 828 GB/s. |
| Rows per pass | The model's bench example (`batch_bench` for Bonsai, `ink_bench` for Inkling): R sequences each decoding one token per pass, summed tokens per second, top-40 logits read back per row. |
| Agentbench | `bench/agentbench.py run URL --trace TRACE.json`: a lead agent and six subagents, 34 requests, 80 tokens each, 1.5 s of tool time between turns, fixed replies, a shared prefix generated for 12.6K tokens (12,594 by Bonsai's tokenizer, about 12.0K by Inkling's). Headline: wall time of the whole session. Server `-np 8`. |
| opencode game | `bench/opencode_game/run.sh` with its `PROMPT.md` (opencode 2.4.3 `run --auto`: a lead writes a contract, four subagents each write one module of a small canvas game, the lead integrates and checks). Server log timestamped by `tslog.py`, summarised by `stats.py`. opencode limits: context 65,536, output 16,384. |
| Base server | The reference llama.cpp build that runs the same GGUF, on one card unless stated. Bonsai: fork `sudoingX/llama.cpp` 285542d. Inkling: upstream llama.cpp 8c447d5. |

To add a model, fill one column in each table of sections 2 to 4, add its lines to sections 5
and 6, and name the report the numbers come from:

| Row to fill | Where it comes from |
|---|---|
| Model facts (section 2) | `gguf_inspect.py`, the server's start-up memory plan |
| Single stream: prefill short / 2K / 8K, decode | `bench_openai.py run` then `compare` against the base |
| Decode ceiling and share reached | bytes per token from the port's report |
| Rows per pass at 1 / 8 / 16 | the model's bench example |
| Agentbench: base, one card, two cards (two runs each) | `agentbench.py run`, `compare` |
| opencode game: base, one card, two cards | `bench/opencode_game` |
| Correctness and caveats | the port's report |

## 2. Model facts

| | Ternary-Bonsai-2-27B | Inkling-2-Mini | Qwen3.8-Flash-Next | Qwen4-35B-A3B (provisional) |
|---|---|---|---|---|
| GGUF architecture | `qwen35` | `inkling2_loop` | `qwen4exp` | `qwen4exp` |
| Parameters | 27B (name) | 26.4B in the original checkpoint, vision tower included | 180B in the original checkpoint | 35B total, ~3B active |
| File served | `Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf` | `Inkling-2-Mini-UD-Q4_K_XL.gguf` | general: GSQ-RCO Q2_0; Coder: GSQ-RCO, 256 of 512 experts | `UD-IQ4_XS` or `RadixArk/Qwen4-35B-A3B-NVFP4` (converted) |
| Weight formats that carry the bytes | PTQ1_0 ternary | NVFP4 (experts of 20 layers), Q8_0 (attention, head, experts of 4 layers) | general: Q2_0; Coder: IQ4_NL, IQ3_XXS, IQ2_S, IQ3_S | `UD-IQ4_XS`: IQ4_XS + Q8_0; `NVFP4`: NVFP4 routed + Q8_0 shared/dense |
| Structure | recurrent and attention layers, MTP draft head | MoE, 128 experts, 8 used; 24 layers run as 48 visits (a looped core); 40 sliding-window and 8 full-attention cache slots | 48 blocks (36 GDN, 12 QSA), MoE 512/256 experts, 10 used, PLE n-gram table | 40 blocks (30 GDN, 10 QSA), MoE 256 experts, 8 used, PLE n-gram table |
| Weights on a card | about 5.6 GB (8,236 MiB in use with the draft head and a 28,672 context) | 16,801 MiB | general 37.6 GB file, Coder 29.6 GB file, split across two cards; 28.8 GB PLE on host | `UD-IQ4_XS`: 18.23 GiB; `NVFP4`: 19.22 GiB (+287 MiB optional DFlash2); 10.7 GiB PLE on host |
| Cache pool left on one 24 GB card | 17,200 MiB = 1,075 pages | 6,112 MiB = 764 units | split across two cards | `UD-IQ4_XS`: 2,277 MiB; `NVFP4`: 2,711 MiB (2,000+ MiB with DFlash2) |
| Cache per 256 positions (a page) | 16 MiB | 8 MiB | QSA sparse KV + GDN state | QSA sparse KV + GDN state |
| Fixed cost per live sequence or checkpoint | 160 MiB | 208 MiB | see `docs/qwen4exp-port.md` | see `docs/qwen4exp-port.md` |
| What fits on one card | 45 subagents with 3,000 private tokens over a 15K shared prefix | two unshared 65,536-position sequences, or 18 of 4,096 | split across two cards (does not fit one) | `-np 8 -c 20480` or `-np 1 -c 32768` (+DFlash2) |
| Two-card mode in serving | a replica per card | a replica per card | one model split across two cards (`--backend gpu2`) | a replica per card (`--backend gpu2`) |
| Drafting | MTP draft on the single-request path; none in the scheduler path | none | none | DFlash2 7-token block drafting (`DECODRS_Q4_DFLASH`, `-np 1`) |

## 3. Speed

### Single stream, one card (tok/s at short / 2K / 8K prompts)

| | Bonsai, base (fork, MTP drafting) | Bonsai, decodrs (drafting) | Bonsai, decodrs `--no-draft` | Inkling, base (llama.cpp) | Inkling, decodrs |
|---|---|---|---|---|---|
| Prompt sizes (tokens) | 83 / 2,066 / 8,210 | same | same | 91 / 2,075 / 8,219 | same |
| Prefill | 574 / 1,193 / 1,200 | 865 / 1,288 / 1,248 | 890 / 1,325 / 1,285 | 373 / 1,386 / 1,558 | 1,259 / 2,050 / 1,892 |
| Decode | 95.8 / 91.7 / 87.5 | 101.5 / 100.5 / 97.2 | 76.6 / 74.8 / 70.5 | 78.4 / 75.9 / 74.2 | 118.6 / 115.6 / 113.6 |
| Decode ceiling from bandwidth | | not derived for 3090 | | | 220 tok/s (3.76 GB read per token) |
| Share of ceiling reached | | not measured | | | 54% (446 GB/s of 828 GB/s) |
| Measured | 2026-12-02 | 2026-12-02 | 2026-12-02 | 2026-12-03 | 2026-12-06 |

Bonsai through the scheduler path (`-np` above 1, no drafting) decodes one stream at 59-67 tok/s;
Inkling's and Qwen4's single stream above already go through the scheduler path.

### Single stream, Qwen4 family (tok/s at short / 2K / 8K prompts, measured 2026-12-05 on `main`)

| Model & server | Prompt sizes | Prefill tok/s | Decode tok/s | Notes |
|---|---|---|---|---|
| Qwen3.8-Flash-Next General (2x 3090 split), llama.cpp | 128 / 2,111 / 8,255 | 531 / 1,751 / 1,983 | 77.8 / 75.7 / 73.5 | reference |
| Qwen3.8-Flash-Next General (2x 3090 split), decodrs | same | 1,699 / 3,239 / 2,254 | 104.2 / 102.5 / 102.8 | fused GDN + pass replay |
| Qwen3.8-Flash-Next Coder (2x 3090 split), llama.cpp | 128 / 2,111 / 8,255 | 368 / 1,615 / 2,029 | 70.4 / 69.1 / 68.4 | reference |
| Qwen3.8-Flash-Next Coder (2x 3090 split), decodrs | same | 1,583 / 2,908 / 2,073 | 87.7 / 85.3 / 86.3 | quiet host |
| Qwen4-35B-A3B UD-IQ4_XS (1x 3090), llama.cpp | 98 / 2,081 / 8,225 | 586 / 2,760 / 3,358 | 110.3 / 109.0 / 107.1 | reference |
| Qwen4-35B-A3B UD-IQ4_XS (1x 3090), decodrs | same | 2,025 / 3,121 / 2,948 | 155.7 / 151.4 / 151.3 | fused GDN + pass replay + q4_hc_epi + Split-K + k=1 argmax (2026-12-06) |
| Qwen4-35B-A3B UD-IQ4_XS (1x 3090), decodrs + DFlash2 | same | 2,053 / 3,088 / 2,936 | 257.8 / 189.7 / 169.4 | exact match vs plain; peak 278.1 tok/s; in-proc 209.2 tok/s (2026-12-06) |
| Qwen4-35B-A3B NVFP4 (1x 3090), decodrs + DFlash2 | same | 2,038 / 3,062 / 2,907 | 242.3 / 163.3 / 164.7 | `RadixArk/Qwen4-35B-A3B-NVFP4`; in-proc 222.8 tok/s (math 260.4, plain 154.3; 2026-12-06) |
| Qwen4-35B-A3B NVFP4 + DFlash2 (16 GB paged mode, 160/256) | in-proc | — | 122.1 avg (142.9 math) | `DECODRS_Q4_EXPERT_CACHE=160` (12.90 GiB GPU weights + 287 MiB draft) |

### Head-to-head vs. RustingStrata v1.6.1 (2026-12-06, quiet RTX 3090s, FP16 KV, `ctx=16384`)

Same GGUF files and `bench_openai.py run --text bench/prompt.md` (100% VRAM expert residency on
both servers; see [`docs/serving-engines-compared.md`](serving-engines-compared.md) for Basalt,
Gufo, and Niko1221/Strata build/hardware findings):

| Model & GPU | Server | Prompt sizes | Prefill tok/s | Decode tok/s | Notes |
|---|---|---|---|---|---|
| Qwen4-35B-A3B `UD-IQ4_XS` (1× 3090) | RustingStrata v1.6.1 | 98 / 2,081 / 8,225 | 669 / 3,320 / 3,528 | 125.4 / 118.8 / 122.0 | warm run (`--draft-model` registered as socket candidate only) |
| Qwen4-35B-A3B `UD-IQ4_XS` (1× 3090) | decodrs (plain / DFlash2) | same | 2,025 / 3,121 / 2,948 | **155.7 / 151.4 / 151.3** (DFlash2: **257.8 / 189.7 / 169.4**) | +24%..+27% plain, +39%..+106% with DFlash2 |
| Inkling-2-Mini `UD-Q4_K_XL` (1× 3090) | RustingStrata v1.6.1 | 91 / 2,075 / 8,219 | 565 / 1,322 / 1,102 | 84.5 / 83.2 / 77.4 | 100% GPU resident |
| Inkling-2-Mini `UD-Q4_K_XL` (1× 3090) | decodrs | same | **1,259 / 2,050 / 1,892** | **118.6 / 115.6 / 113.6** | +39%..+47% decode, +55%..+123% prefill |
| Qwen3.8-Flash-Next `Q2_0` (2× 3090) | RustingStrata v1.6.1 | 98 / 2,081 / 8,225 | 442 / 1,973 / 2,667 | 80.2 / 80.3 / 78.2 | `--device 0,1`, 100% GPU resident |
| Qwen3.8-Flash-Next `Q2_0` (2× 3090) | decodrs | same | **1,699 / 3,239 / 2,254** | **104.2 / 102.5 / 102.8** | +28%..+31% decode |
| Qwen3-0.6B `BF16` (1× 3090) | RustingStrata v1.6.1 | 84 / 2,068 / 8,211 | 2,894 / 11,768 / 9,422 | **460.4 / 385.8 / 291.7** | single-stream c=1 |
| Qwen3-0.6B `BF16` (1× 3090) | decodrs | same | **8,137 / 21,984 / 13,078** | 437.2 / 374.2 / 288.9 | +39%..+181% prefill; c=1/8/32/64 chat: **448/3,221/8,153/12,091** vs RS 356/1,713/4,887/6,735 tok/s |
| Qwen3-0.6B `Q8_0` (1× 3090) | RustingStrata v1.6.1 | 84 / 2,068 / 8,211 | 3,089 / 9,857 / 8,951 | **600.7 / 482.8 / 345.2** | single-stream c=1 |
| Qwen3-0.6B `Q8_0` (1× 3090) | decodrs | same | **10,295 / 23,006 / 13,528** | 560.0 / 466.2 / 335.3 | +51%..+233% prefill |

### Rows per pass, one card (summed tok/s)

| Rows | Bonsai, context 512 | Bonsai, context 12,600, shared attention | Inkling, depth 512 |
|---|---|---|---|
| 1 | 69 | 62 | 111.8 |
| 8 | 335 | 272 | 461 |
| 16 | 424 | 326 | not measured |
| Prompt rows, 256 per pass | 1,030-1,200 | | 2,636 |

### Agentbench (lead and six subagents, 34 requests)

| Server | Wall time | Time to first token p50 / p95 | Decode p50 per stream | Prompt tokens evaluated |
|---|---|---|---|---|
| **Bonsai** (2026-12-02), single-request server, one card, drafting, one run | 76.5 s | 7.02 / 13.22 s | 89.3 tok/s | 45,832 |
| Bonsai, decodrs one card, `-np 8` | 52.8 s, 53.0 s | 1.20 / 2.45 s | 28.2 tok/s | 27,205 |
| Bonsai, decodrs two cards, `--backend gpu2 -np 8` | 43.9 s, 44.2 s | 0.76 / 1.39 s | 43.6 tok/s | 26,557 |
| Bonsai (2026-12-03), original fork one card, `-np 8` (8 x 20,480), no drafting | 130.0 s, 132.8 s | 5.26 / 51.71 s, 6.13 / 43.17 s | 18.0 tok/s | 90,174 |
| Bonsai (2026-12-03), original fork one card, `-np 8`, MTP drafting | 147.2 s, 148.7 s | 8.61 / 54.91 s, 8.69 / 46.29 s | 21.1 tok/s | 90,168 |
| **Inkling** (2026-12-03), llama.cpp one card, `-np 8` (8 x 20,480) | 103.3 s, 100.6 s | 4.9 / 41.3 s, 3.9 / 42.0 s | 27.3 tok/s | 86,332 |
| Inkling (2026-12-03), decodrs single-request (`-np 1`), one card | 69.8 s, 136.5 s | 6.87 / 14.05 s, 9.20 / 44.27 s | 106.8 tok/s | 63,374 then 186,335 |
| Inkling, llama.cpp two cards (layers split), `-np 8` | 454.3 s, 453.9 s | 9.05 / 104.6 s | 1.6 tok/s | 86,362 |
| Inkling, llama.cpp two cards, rerun with the shell's `LLAMA_ARG_*` variables cleared (2026-12-04) | 437 s, 445 s | not recorded here | | |
| Inkling, decodrs one card, `-np 8 -c 65536` (2026-12-03, pre-eviction rewrite) | 40.5 s, 60.0 s | 1.21 / 2.78 s, 3.78 / 9.43 s | 42.6, 39.6 tok/s | 34,775, 65,075 |
| Inkling, decodrs one card, `-np 8 -c 65536` (2026-12-05, eviction rewrite, 3 runs) | 40.1 s, 38.2 s, 39.0 s | 1.41 / 3.02 s, 1.41 / 2.85 s, 1.45 / 3.26 s | 49.2, 50.5, 51.2 tok/s | 34,346, 30,541, 31,564 |
| Inkling, decodrs two cards, `--backend gpu2` | 31.4 s, 36.4 s | 0.49 / 2.49 s, 0.48 / 6.83 s | 75.6, 74.3 tok/s | 34,020, 38,925 |
| **Qwen3.8-Flash-Next General** (2026-12-04), llama.cpp split over two cards, `-np 8` | 68.2 s | 2.10 / 21.35 s | 33.8 tok/s | |
| Qwen3.8-Flash-Next General, decodrs split over two cards, `--backend gpu2 -np 8` | 31.3 s | 0.55 / 1.72 s | 50.0 tok/s | |
| **Qwen3.8-Flash-Next Coder** (2026-12-04), llama.cpp split over two cards, `-np 8` | 71.7 s | 2.30 / 21.88 s | 30.3 tok/s | |
| Qwen3.8-Flash-Next Coder (2026-12-05), decodrs split over two cards, `--backend gpu2 -np 4 -c 65536` | 33.9 s, 33.7 s | 0.56 / 1.93 s, 0.56 / 1.91 s | 42.4, 42.3 tok/s | 24,338, 24,342 |
| **Qwen4-35B-A3B** (2026-12-04), llama.cpp one card, `-np 8` | 50.1 s, 53.8 s | 1.38 / 12.80 s | 39.8, 32.5 tok/s | |
| Qwen4-35B-A3B (2026-12-05), decodrs one card, `-np 8 -c 20480` (provisional) | 27.1 s, 26.9 s | 0.64 / 1.68 s, 0.87 / 2.08 s | 78.6, 79.5 tok/s | 33,023, 34,516 |

Bonsai's base row is its own single-request server, not llama.cpp with slots, so it is not the
same kind of base as Inkling's. About 12 s of every run is tool time on the critical path.

### opencode writing a game (one run per row)

| Server | Wall time | Requests | Tokens generated | Prompt tokens evaluated | Decode per request, min / median / max | Outcome |
|---|---|---|---|---|---|---|
| **Bonsai** (2026-12-02), decodrs two cards, opencode output cap 4,096, context 32,768 | 1,325 s | 95 | 154,371 | 161,731 | 10.5 / 42.2 / 61.9 tok/s | failed: 4 of 6 files, 20 requests hit the cap |
| Bonsai, decodrs two cards, cap 16,384, context 65,536 | 2,771 s | 87 | 190,157 | 134,353 | 6.9 / 50.1 / 58.6 | complete; canvas not sized until a window resize; 4 requests hit the cap |
| Bonsai, base server | not measured | | | | | |
| Bonsai, decodrs one card | not measured | | | | | |
| **Inkling** (2026-12-03), llama.cpp one card, `-np 4` (40,960 per slot) | 1,567 s | 82 | 98,719 | 245,634 | 12.0 / 48.8 / 67.5 | complete; one request hit the cap |
| Inkling, decodrs one card, `-np 8 -c 65536` | 381 s | 47 | 39,577 | 50,604 | 18.9 / 64.5 / 106.3 | complete |
| Inkling, decodrs two cards, `--backend gpu2 -np 8 -c 65536` | 238 s | 43 | 29,098 | 45,204 | 30.4 / 81.8 / 107.8 | complete |
| **Qwen3.8-Flash-Next** (2026-12-04), llama.cpp split over two cards, `-np 4` (40,960 per slot) | did not finish; stopped after 1,760 s of completed requests | 104 | 90,135 | 191,212 | 3.7 / 58.8 / 71.7 | game files complete at 1,147 s; the lead then tried to read a PNG, llama-server rejected image input and opencode retried until stopped; I/O pressure about 10% at the start (just after the model load) |
| Qwen3.8-Flash-Next, decodrs two cards (split), `--backend gpu2 -np 4 -c 65536` (branch port/qwen4exp, two-part mixer) | 327 s | 44 | 31,465 | 31,596 | 17.5 / 83.1 / 87.7 | complete; 266 of 327 s with one request in flight; I/O pressure 3% before, 0% after |
| **Qwen4-35B-A3B** (2026-12-04), llama.cpp one card, `-np 4` (40,960 per slot) | 588 s | 37 | 21,509 | 57,022 | 0.8 / 38.7 / 99.1 | complete; figures computed from the timing lines (stats.py does not parse this log format) |
| Qwen4-35B-A3B, decodrs one card, `-np 4 -c 65536` (branch port/qwen4exp, provisional: accuracy checks open) | 335 s | 49 | 44,235 | 113,295 | 29.9 / 75.4 / 122.9 | complete; pool 2.3 GiB, no preemptions; other CPU work on the host during both 35B runs |

Generated tokens per second over the whole run: Bonsai 117 (failed run) and 69; Inkling 103.9 on
one card and 122.5 on two. In every run most of the time has one request in flight (the lead
agent): 67% for the completed Bonsai run, 248 of 381 s and 184 of 238 s for Inkling.

## 4. One model per card, or one model split across two cards

Measured:

| Case | One card | Two cards | What changed |
|---|---|---|---|
| Bonsai, layers split across the cards (`--backend gpu2`, single-request server) | decode 102.6 / 101.7 / 98.3, prefill 869 / 1,293 / 1,254 | decode 102.4 / 101.4 / 98.0, prefill 885 / 2,087-2,290 / 2,209 | decode unchanged, prefill about 1.8x at 2K and 8K |
| Bonsai, a replica per card (agentbench) | 52.8 s, 53.0 s; decode p50 per stream 28.2 | 43.9 s, 44.2 s; 43.6 | wall time 0.83x, per-stream decode 1.5x |
| Inkling, a replica per card (agentbench, first runs) | 40.5 s; 42.6 | 31.4 s; 75.6 | wall time 0.78x, per-stream decode 1.8x |
| Inkling, a replica per card (opencode game) | 381 s | 238 s | one run each, different agent paths |
| Inkling on llama.cpp, layers split across the cards (agentbench) | 103.3 s, 100.6 s | 454.3 s, 453.9 s | 4.4x slower; a rerun with the login shell's `LLAMA_ARG_*` settings cleared gave 437 s and 445 s, so it is not an artefact of those settings; cause not investigated |

Why, for this engine:

- **Split layers.** A decoded token still reads every weight once, half on each card, one card at
  a time, so decode is limited by one card's memory bandwidth and the second card adds nothing.
  A hand-off between cards costs 26 us for 20 KiB and about 46 us for 136 KiB, four per pass in
  Bonsai's split. Prefill overlaps chunks (card 0 starts the next chunk while card 1 finishes the
  previous one) and gets close to two cards' throughput.
- **A replica per card.** One stream is no faster. Concurrent streams are spread over two cards,
  so each pass carries fewer rows and each stream decodes faster. The prefix cache is per card:
  without warming the idle card with a long prompt the other card is evaluating, two Bonsai
  replicas were no faster than one (57.2 s against 56.7 s in the earlier runs); with it, 46 s.
- **Memory.** A replica per card needs the whole model on each card and leaves each card its own
  pool. A split model leaves the pool that remains after half the weights on each card.

Expectation for a model that only fits split (Qwen3.8-Flash-Next), not a measurement: single
stream decode near what one card of that bandwidth would give if the model fitted, prefill up to
about 1.8x one card, and no gain in concurrent decode from the second card beyond what a larger
pass gives, because there is one replica. The multi-row and paged kernels do not exist on the
two-card backend yet.

## 5. Correctness evidence

- **Bonsai.** Greedy output through the scheduler equals the single-request server token for
  token on 16 prompts (3,215 tokens), with and without drafting and with shared attention on and
  off. Output at fixed seeds is byte-identical across one card and two cards with split layers.
  A row's result is bit-identical alone and in any mixed pass.
- **Inkling.** The top next token equals llama.cpp's on all 11 fixture prompts (1 to 10,011
  tokens); one flips at a near-tie in the final build. Log-probabilities are within 0.8 (confident
  tokens) and 0.3 (mean) of the reference, the size of llama.cpp's own CPU-against-GPU difference
  (0.61 / 0.32). Greedy continuations of 300 tokens diverge only where the top two candidates are
  within 0.1. Results are bit-identical between runs of one build and a row is independent of its
  pass; a last-bit change in one glue kernel moves outputs within that band.
- **Qwen3.8-Flash-Next (General & Coder).** All real-model next-token and greedy checks pass on
  two cards with `DECODRS_Q4_STRICT_FINGERPRINTS=1` (General: 17/17 next-token + greedy; Coder: 4/4
  next-token + greedy; differences vs llama.cpp at near-ties only). Results are bit-identical across
  batching and with fused GDN + CUDA-graph pass replay.
- **Qwen4-35B-A3B (provisional).** 17/17 next-token prompts pass with strict fingerprints;
  `greedy_a3b` disagrees on 3 of 1,717 teacher-forced steps (`p100_prose` steps 10, 83, 298) against
  a llama.cpp reference that itself changes outputs with batching (`docs/qwen4-35b-accuracy.md`).
  Native NVFP4 agrees on top-1 for 13/13 confident next-token prompts (4 remaining are high-entropy
  ties). DFlash2 speculative decoding is verified 100% greedy token-for-token identical to plain
  decodrs across all 768 benchmark tokens (code, prose, math) and all HTTP single-stream prompts, on
  both `UD-IQ4_XS` and `NVFP4`.

Reports: `docs/dual-3090.md`, `docs/agentic-serving.md` (sections 10 and 11),
`docs/inkling2-port.md`, `docs/inkling2-architecture.md`, `docs/qwen4exp-port.md`,
`docs/qwen4-35b-accuracy.md`.

## 6. Caveats and what was not measured

- **Single runs.** Every opencode row is one run, and the agents take different paths, so the
  work differs between rows: the llama.cpp Inkling run generated 2.5 times the tokens of the
  decodrs one-card run. Wall-time ratios between servers overstate per-token differences.
  Agentbench rows are two runs on one generated trace.
- **Models are not compared on quality.** One small game each says little about which model
  writes better code. No game was viewed or played in a browser; the Inkling games ran 20,000
  frames under a stubbed canvas without an exception.
- **Bonsai spends far more tokens thinking** at the server's default effort (190,157 generated
  for the game against 29,098 to 39,577 for Inkling). No other reasoning effort was tried.
- **Second runs.** Each decodrs Inkling server's second agentbench run started with the first
  run's cache in the pool and was slower; on one card it evaluated nearly twice the prompt
  tokens. Eviction under memory pressure costs prefix reuse. Not investigated.
- **llama.cpp on two cards** was one untuned setting.
- **Hardware.** A weight buffer on the second 3090 was caught with one bit changed while resident
  (correct after upload, card at 75 C); a 24-minute pattern test afterwards found nothing, and
  the first card was not tested. Inkling's loader verifies uploads; a later flip is not caught.
- **Not measured:** Bonsai's base server and one-card server on the opencode game; the original
  fork with `-np 6` on agentbench; Bonsai's decode ceiling on the 3090; Inkling at 16 rows per
  pass; a prefill ceiling for either model; device contexts past about 10,300 positions for
  Inkling; eviction and admission under pressure on the device; anything on the RTX 3080 for the
  serving path; Basalt (requires Blackwell `sm_120`/`sm_121`), Gufo (requires AMD Strix Halo
  `gfx1151`), and Niko1221/Strata `Q2_0` (requires AVX-512-VNNI/VBMI).
