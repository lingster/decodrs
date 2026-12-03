# decodrs

Rust inference server for GGUF models on NVIDIA cards, with hand-written PTX kernels and no CUDA
runtime libraries. It began as a from-scratch replacement for the `bonsai2` llama.cpp fork's
server path on an RTX 3080 and was first called bonsai-rs after that model. Models it runs:

- Ternary-Bonsai-2-27B (GGUF arch `qwen35`, PTQ1_0 ternary weights)
- Inkling-2-Mini (GGUF arch `inkling2_loop`, NVFP4 and Q8_0 weights)

Crates (`crates/*`):
- `decodrs-api`    shared `Engine` trait
- `decodrs-gguf`   GGUF reader, dequantisers, tokenizer
- `decodrs-gpu`    thin GPU adapter trait + NVIDIA sm_86 backend (PTX -> SASS cubin, driver API only)
- `decodrs-model`  qwen35 forward pass (CPU reference + GPU)
- `decodrs-chat`   chat template, tool-call/reasoning parsing
- `decodrs-server` OpenAI-compatible HTTP server

## Measured speed

Single stream, one card, tokens per second at prompts of about 90 / 2,000 / 8,200 tokens
(`bench_openai.py`, 200 generated tokens, timed from the client). The reference server is the
llama.cpp build that runs the same GGUF file.

| Model | GPU | Engine | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3080 | llama.cpp fork, MTP drafting | 366-454 / 1107-1160 / 1131-1177 | 91.2 / 89.4 / 85.5 |
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3080 | this engine | 850 / 1262 / 1241 | 93.7 / 92.6 / 89.7 |
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3090 | llama.cpp fork, MTP drafting | 574 / 1193 / 1200 | 95.8 / 91.7 / 87.5 |
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3090 | this engine | 865 / 1288 / 1248 | 101.5 / 100.5 / 97.2 |
| Ternary Bonsai 2 27B (PTQ1_0) | 2x RTX 3090, layers split | this engine (`--backend gpu2`) | 881 / 2254 / 2290 | 100.8 / 99.8 / 96.7 |
| Inkling-2-Mini (UD-Q4_K_XL) | RTX 3090 | llama.cpp | 373 / 1386 / 1558 | 78.4 / 75.9 / 74.2 |
| Inkling-2-Mini (UD-Q4_K_XL) | RTX 3090 | this engine | 1260 / 2064 / 1900 | 115.8 / 112.8 / 111.0 |

![Decode and prefill speed per model, this engine against its reference server](docs/speeds.svg)

The chart shows the 2,000-token column (the RTX 3080 reference prefill is drawn at the middle of
its measured range). Bonsai decodes with one drafted token per pass in both engines; Inkling has
no drafting in either. Several sequences at once, the agent benchmarks, two-card serving and how
each number was measured are in [`docs/model-benchmarks.md`](docs/model-benchmarks.md). Regenerate
the chart with `python3 tools/plot_speeds.py` after adding a row.

## Build and run

Needs Rust, an NVIDIA driver (`libcuda.so.1`), and optionally `ptxas` (set `PTXAS`, default
`/opt/cuda/bin/ptxas`; without it the driver JIT-compiles the PTX). No CUDA runtime libraries are used.

```bash
cargo build --release -p decodrs-server
./target/release/decodrs-server -m MODEL.gguf -c 28672 --snapshots 4 --host 127.0.0.1 --port 8899
```

The llama-server flags used by the original launch scripts are accepted. `--backend cpu` runs the
slow CPU reference; `--mock` runs without a model.

## Status (RTX 3080 10 GB, 2026-12-01)

- Greedy output matches the original llama.cpp fork token for token on the prompts tested.
- Measured through the server: decode 62–70 tok/s, prefill about 530–700 tok/s
  (original fork: 85–100 and about 1100).
- One sequence only (`-np` > 1 is not supported); no grammar-constrained output.
- MTP speculative drafting (`--spec-type draft-mtp`, on by default when the model has an MTP block;
  `--spec-type none` / `--no-draft` turns it off): one token drafted and verified per pass, same output.
  Decode with it, 200 tokens after prompts of 83 / 2066 / 8210 tokens: 93 / 92 / 89 tok/s greedy
  (original fork with `--spec-draft-n-max 1`: 91 / 89 / 86).

## Agentic serving (in progress, branch `serving/agentic`)

Serving a coding harness that runs subagents: several sequences per GPU pass, a scheduler, and a
prefix cache shared between requests. Design: `docs/agentic-serving.md`.

- `crates/decodrs-sched`: page allocator, prefix tree of checkpoints, scheduler, and the
  `BatchForward` trait they sit on, tested against a fake model (every request must produce the
  tokens it produces alone, under any interleaving). Not wired to the GPU model or the server yet.
- `bench/agentbench.py`: replays a lead agent and a burst of subagents against any
  OpenAI-compatible server and reports the wall time of the whole session.
- Kernels: an exact multi-row ternary mat-vec (`ptq_rows3`..`16`), bit-identical per row to the
  one-row kernel, plus per-row RoPE and arg-max. Measured on the real model (RTX 3080, no
  drafting), tokens per second summed over the sequences in a pass: 72 at one sequence, 140 at
  four, 158 at eight, flat beyond. Exact arithmetic therefore tops out near 2.2x one stream.
- A fixed-point decode regime (`ptq_fx`, selected with `DECODRS_FIXED_POINT=1`; exact stays the
  default): 69 at one sequence, 221 at four, 346 at eight, 430 at sixteen, with every row
  bit-identical to the same sequence alone in that regime. Against exact decode it produced the
  same token at all 5,481 teacher-forced steps tested (greedy, contexts up to about 3,400 tokens),
  and it is as close to the original server's outputs as exact decode is. Single stream: about 4%
  slower without drafting, about 11% faster with it.
- On the RTX 3090s (branch `serving/agentic-3090`): attention through a page table (reading a
  prefix that sequences share once per pass), the GPU model behind `BatchForward`, and
  `decodrs-server -np N` on the scheduler (`--backend gpu2`, a replica per card, is wired but not yet measured). A lead agent and
  six subagents on a 12.6K-token shared prefix: 76.5 s on the single-request server, 53 s on one
  card, 44 s on two. Greedy output matched the single-request server token for token
  on the 16 prompts tried. No drafting in this path yet, so `-np 1` keeps the single-request
  engine. Section 10 of `docs/agentic-serving.md` has the numbers and what was not measured.
- A real agent on that server (opencode 2.4.3, a lead and four subagents writing a small canvas
  game, `bench/opencode_game/`): completed in 46 minutes with a 16K output cap after failing with
  a 4K one; 67% of that time had one request in flight, at 50-58 tok/s. One run per setting;
  section 11 has the numbers, the bug in the result and what was not checked.

## Inkling-2-Mini (2026-12-03)

`decodrs-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -np 8 -c 65536` serves Inkling-2-Mini
(`inkling2_loop`: an NVFP4 / Q8_0 MoE with a looped core of 48 layer visits) through the agentic
scheduler on one RTX 3090. `--backend gpu2` runs one replica per card.

* Single stream on one card: prefill 1,260-2,064 tok/s against llama.cpp's 373-1,558; decode
  111-116 tok/s against 74-78.
* Agentbench trace: 40.5 s on one card and 31.4 s on two, against 101-103 s for llama.cpp on
  one card.
* opencode writing the game: 381 s on one card, against 1,567 s for llama.cpp. One run each;
  the work differs between runs.
* Weights are verified after upload. A bit flip in resident weights was seen once on GPU 1 (no
  ECC). See the reliability section of `docs/inkling2-port.md`.
* Built, checked and measured: `docs/inkling2-port.md`. The model itself:
  `docs/inkling2-architecture.md`. No vision input, no drafting.

## Porting another GGUF

Other models do not load yet: each needs a forward pass for its architecture and kernels for its
weight formats. The `gguf-port` skill in `.claude/skills/` walks Claude Code through that. Open
Claude Code in this repo and run `/gguf-port path/to/model.gguf llama.cpp` (or `vllm`). It
inspects the file and sizes the job, records the reference server's speed and outputs, builds the
CPU and GPU forward passes with plain kernels checked against that reference, then tunes one
kernel at a time: `scripts/kloop.py` runs the tests, measures, and logs keep / revert in a ledger,
and `scripts/bench_openai.py` runs the same end-to-end benchmark on both servers.

## RTX 3090s (2026-12-02)

- One 3090 uses its own measured launch geometries: decode 101 / 100 / 97 tok/s with drafting.
- Two 3090s: `--backend gpu2` splits the layers between the cards. Prefill of long prompts runs at
  about 2,300 tok/s (1.8x one card); decode is the same as on one card.
- Details, the comparison table and what was not measured: `docs/dual-3090.md`.

Every model's measurements side by side, and how to add one: `docs/model-benchmarks.md`.

See `docs/kernel-optimisation.md` and `docs/serving-engines-compared.md`.
For a learner's reference to every PTX kernel and the decode and prefill flows, open
`docs/ptx-kernels/decodrs-ptx-kernels.html` in a browser (regenerate with `python3 docs/ptx-kernels/gen.py`).
