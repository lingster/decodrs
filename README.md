# decodrs

Rust inference server for GGUF models on NVIDIA cards, with hand-written PTX kernels and no CUDA
runtime libraries. It began as a from-scratch replacement for the `bonsai2` llama.cpp fork's
server path on an RTX 3080 and was first called bonsai-rs after that model. Models it runs:

- Ternary-Bonsai-2-27B (GGUF arch `qwen35`, PTQ1_0 ternary weights)
- Inkling-2-Mini (GGUF arch `inkling2_loop`, NVFP4 and Q8_0 weights)
- Qwen3-0.6B, 16-bit and Q8_0 (arch `qwen3`); see [`docs/qwen3-port.md`](docs/qwen3-port.md)

Ported on branches, not yet on `main` (measured 2026-12-04; see the tables below):

- Qwen3.8-Flash-Next, GSQ-RCO Q2_0 and Coder builds (arch `qwen4exp`; one copy split across two
  cards) on `port/qwen4exp`
- Qwen4-35B-A3B, UD-IQ4_XS (arch `qwen4exp`; one copy per card): CPU reference and loading done,
  runs on a GPU, accuracy checks against the reference still open, on `port/qwen4exp`

Crates (`crates/*`):
- `decodrs-api`    shared `Engine` trait
- `decodrs-gguf`   GGUF reader, dequantisers, tokenizer
- `decodrs-gpu`    thin GPU adapter trait + NVIDIA sm_86 backend (PTX -> SASS cubin, driver API only)
- `decodrs-model`  qwen35 forward pass (CPU reference + GPU)
- `decodrs-chat`   chat template, tool-call/reasoning parsing
- `decodrs-server` OpenAI-compatible HTTP server

## Measured speed

### One request at a time

Tokens per second at prompts of about 90 / 2,000 / 8,200 tokens (`bench_openai.py`, 200 generated
tokens, timed from the client). The reference server is the llama.cpp build that runs the same
GGUF file. The change is decodrs against the reference at each prompt size.

| Model | GPU | Server | Decode tok/s | Change | Prefill tok/s | Change |
|---|---|---|---|---|---|---|
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3080 | reference: llama.cpp fork, MTP drafting | 91.2 / 89.4 / 85.5 | | 366-454 / 1107-1160 / 1131-1177 | |
| | | decodrs | 93.7 / 92.6 / 89.7 | +3% / +4% / +5% | 850 / 1262 / 1241 | +107% / +11% / +8% |
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3090 | reference: llama.cpp fork, MTP drafting | 95.8 / 91.7 / 87.5 | | 574 / 1193 / 1200 | |
| | | decodrs | 101.5 / 100.5 / 97.2 | +6% / +10% / +11% | 865 / 1288 / 1248 | +51% / +8% / +4% |
| | 2x RTX 3090, layers split | decodrs `--backend gpu2` (reference not measured) | 100.8 / 99.8 / 96.7 | | 881 / 2254 / 2290 | |
| Inkling-2-Mini (UD-Q4_K_XL) | RTX 3090 | reference: llama.cpp | 78.4 / 75.9 / 74.2 | | 373 / 1386 / 1558 | |
| | | decodrs | 115.8 / 112.8 / 111.0 | +48% / +49% / +50% | 1260 / 2064 / 1900 | +238% / +49% / +22% |
| Qwen3.8-Flash-Next (GSQ-RCO Q2_0) | 2x RTX 3090, layers split | reference: llama.cpp | 77.8 / 75.7 / 73.5 | | 531 / 1751 / 1983 | |
| | | decodrs (branch `port/qwen4exp`) | 98.7 / 95.4 / 95.7 | +27% / +26% / +30% | 1711 / 3247 / 2241 | +222% / +85% / +13% |
| Qwen3.8-Flash-Next Coder (256 experts) | 2x RTX 3090, layers split | reference: llama.cpp | 70.4 / 69.1 / 68.4 | | 368 / 1615 / 2029 | |
| | | decodrs | not measured yet | | not measured yet | |
| Qwen4-35B-A3B (UD-IQ4_XS) | RTX 3090 | reference: llama.cpp | 110.3 / 109.0 / 107.1 | | 586 / 2760 / 3358 | |
| | | decodrs (branch `port/qwen4exp`, provisional) | 130.2 / 126.9 / 127.1 | +18% / +16% / +19% | 2038 / 3077 / 2916 | +248% / +11% / -13% |

![Decode and prefill speed per model, decodrs against its reference server](docs/speeds.svg)

The chart shows the 2,000-token column. Where the RTX 3080 reference prefill was measured as a
range, the change and the bar use the middle of the range. Bonsai decodes with one drafted token
per pass in both servers; Inkling and Qwen have no drafting in either. The Qwen3.8-Flash-Next
decodrs row was taken with identical prompts (`--reasoning-effort default`) on the build whose
real-model checks pass (17 of 17 next-token prompts, greedy differences at near-ties only). The
Qwen4-35B-A3B decodrs rows are provisional: on that model 14 of 17 next-token prompts are inside
the limits and one greedy check fails, and llama.cpp itself gives different answers there
depending on how it batches the same tokens, so how to check it is not settled.

### Many short requests (Qwen3-0.6B)

`bench/throughput.py`: 256 requests, prompts of 16-512 tokens, 64-256
generated tokens, greedy, over HTTP, on one RTX 3090. Aggregate generated tokens per second by
number of concurrent requests. References: vLLM 0.34 (8.2 GB of VRAM) and SGLang 1.0.0 (about
10 GB) with the same 16-bit weights, and llama.cpp with the same GGUF files, each the mean of two
runs; decodrs used a 6 GiB cache pool. Measured 2026-12-04.

| Server | 1 | 8 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| reference: vLLM, 16-bit | 358 | 2,068 | 3,928 | 5,072 | 6,087 | 5,847 |
| reference: SGLang, 16-bit | 399 | 2,177 | 4,246 | 3,352 | 5,114 | 5,870 |
| reference: llama.cpp, 16-bit | 325 | 1,192 | 1,158 | 1,206 | | |
| decodrs, 16-bit | 338 | 1,986 | 4,485 | 5,605 | 6,094 | 6,034 |
| change against vLLM | -6% | -4% | +14% | +11% | 0% | +3% |
| change against SGLang | -15% | -9% | +6% | +67% | +19% | +3% |
| reference: llama.cpp, Q8_0 | 425 | 1,248 | 1,256 | 1,227 | | |
| decodrs, Q8_0 | 447 | 2,318 | 4,558 | 5,595 | 5,740 | 5,592 |
| reference: vLLM, 1,000-token shared prefix | 335 | 1,465 | 2,442 | 2,784 | 2,985 | 2,812 |
| reference: SGLang, 1,000-token shared prefix | 388 | 1,995 | 3,505 | 3,179 | 4,364 | 4,360 |
| reference: llama.cpp, 16-bit, shared prefix | 310 | 1,031 | 976 | 798 | | |
| decodrs, 16-bit, shared prefix | 304 | 1,764 | 3,370 | 3,979 | 4,169 | 4,088 |
| change against vLLM | -9% | +20% | +38% | +43% | +40% | +45% |
| change against SGLang | -22% | -12% | -4% | +25% | -4% | -6% |

The decodrs 16-bit rows are the build on `main` (tensor-core decode attention that reads a
shared prefix once per group of rows), measured in a later window than the references; in that
window the previous kernel gave 333 and 2,005 at 1 and 8 requests against 347 and 2,152 in the
morning, so the low-concurrency figures carry a few percent of host or build variation. SGLang
is ahead with the shared prefix at every concurrency but 64, where SGLang's own throughput dips
below its 32-stream figure in both runs (not investigated), and ahead at 1 and 8 requests
without it. Median time to first token at 256 concurrent requests: SGLang 0.62 s, vLLM 0.71 s,
decodrs 1.77 s (at 128: 0.07 s, 0.11 s and 0.16 s). llama.cpp was run up to 64 slots, the most this workload fits on a 24 GB
card; its two runs at 64 with the shared prefix were 936 and 660 tok/s. The Q8_0 file's
accuracy gates pass at a later commit of the port, with limits set from llama.cpp's own CPU
against GPU difference on that file; its speed row predates that commit and the new decode attention.
In process, decode only, decodrs reached 12,900 tok/s at 256 rows per pass in an earlier build.

### Agentic serving

`bench/agentbench.py`: a lead agent and six subagents sharing a prompt prefix of about 12K tokens,
34 requests, on the RTX 3090s. "Single-request" is decodrs before agentic serving (one request at a
time, with drafting); "agentic" is `-np 8` on the scheduler, with several sequences per pass and
the shared prefix stored once. Best of two runs where two were made; the change is in wall time
against the reference server.

| Model | Server | Wall time | Change | Time to first token p50 / p95 | Decode per stream p50 |
|---|---|---|---|---|---|
| Ternary Bonsai 2 27B | reference: llama.cpp fork `-np 8`, one card, no drafting | 130.0 s | | 5.26 / 51.71 s | 18.0 tok/s |
| | reference with MTP drafting | 147.2 s | | 8.61 / 54.91 s | 21.1 tok/s |
| | decodrs single-request, one card | 76.5 s | -41% | 7.02 / 13.22 s | 89.3 tok/s |
| | decodrs agentic, one card | 52.8 s | -59% | 1.20 / 2.45 s | 28.2 tok/s |
| | decodrs agentic, a replica per card | 43.9 s | -66% | 0.76 / 1.39 s | 43.6 tok/s |
| Inkling-2-Mini | reference: llama.cpp `-np 8`, one card | 100.6 s | | 3.86 / 42.0 s | 27.3 tok/s |
| | decodrs single-request, one card | 69.8 s | -31% | 6.87 / 14.05 s | 106.8 tok/s |
| | decodrs agentic, one card | 40.5 s | -60% | 1.21 / 2.78 s | 42.6 tok/s |
| | decodrs agentic, a replica per card | 31.4 s | -69% | 0.49 / 2.49 s | 75.6 tok/s |
| Qwen3.8-Flash-Next | reference: llama.cpp `-np 8`, split over two cards | 68.2 s | | 2.10 / 21.35 s | 33.8 tok/s |
| | decodrs agentic, split over two cards (branch `port/qwen4exp`) | 31.3 s | -54% | 0.55 / 1.72 s | 50.0 tok/s |
| Qwen3.8-Flash-Next Coder | reference: llama.cpp `-np 8`, split over two cards | 71.7 s | | 2.30 / 21.88 s | 30.3 tok/s |
| | decodrs agentic | not measured yet | | | |
| Qwen4-35B-A3B | reference: llama.cpp `-np 8`, one card | 50.1 s | | 1.38 / 12.8 s | 39.8 tok/s |
| | decodrs agentic, one card (branch `port/qwen4exp`, provisional) | 29.7 s | -41% | 0.57 s / not recorded | 65-70 tok/s |
| | decodrs agentic, a copy per card (provisional) | 34.5 s | -31% | not recorded | 88-97 tok/s |

![Wall time of the agent benchmark per model and server](docs/agentic.svg)

The change is against each model's faster reference run (for Bonsai the fork without drafting,
130.0 s; with MTP drafting and eight slots it took 147.2 s). A second run on a server whose cache
is already full can be much slower: Inkling's single-request server took 136.5 s on its second
run, evaluating three times the prompt tokens. The traces are generated per tokenizer, so wall times compare servers on one
model better than they compare models. Everything else measured (several sequences per pass, the
opencode game, two-card serving, how each number was taken, what was not measured) is in
[`docs/model-benchmarks.md`](docs/model-benchmarks.md). Regenerate the charts with
`python3 tools/plot_speeds.py` after adding a row.

### Measured on branches, not yet in the tables above (2026-12-04)

- **Repeat runs on one server.** With the scheduler's eviction order rewritten (branch
  `merge/qwen4`), Inkling's agent benchmark run three times in a row on one server and one card
  took 38.9, 38.4 and 39.2 s, evaluating 32,714, 30,678 and 31,564 prompt tokens. Before, the
  second run took 60.6 s against 46.3 s for the first, because a new session's fresh checkpoints
  were evicted before a finished session's leftovers. The host was busy during the new runs.
- **Qwen3-0.6B at one and eight requests** (branch `perf/pass-replay-q3`): replaying recorded
  small passes and an attention kernel variant for few rows give 383 and 2,115 tok/s without a
  prefix (SGLang 399 and 2,177, vLLM 358 and 2,068) and 350 and 1,853 with the 1,000-token prefix
  (SGLang 388 and 1,995), with identical output. A smaller key-chunk size, which served these two
  columns 5-8% faster in an earlier build, is being measured.
- **Qwen3.8-Flash-Next Coder:** its real-model checks pass on both cards (4 next-token prompts,
  greedy differences at near-ties only). Its speed on decodrs has not been measured.
- **SGLang for the other models:** only Qwen3-0.6B could be measured so far. A 4-bit AWQ build of
  Bonsai's base model ran out of memory on one 24 GB card (the weights take 19.1 GB); a two-card
  run and an unmerged-patch build for Qwen4-35B-A3B were prepared but not run. SGLang 1.0.0
  cannot run Inkling-2-Mini on these cards (its attention path has no kernels for this GPU
  generation), and Qwen3.8-Flash-Next does not fit in 48 GB there.

### Writing a small game with opencode (a sanity check, not a benchmark)

One opencode session per row, same prompt each time (`bench/opencode_game/PROMPT.md`): a lead
agent writes a contract, starts four subagents in parallel that each write one module of a small
canvas game, then integrates and syntax-checks the result. It exercises what real agent work
exercises (long shared prompts, tool calls, several requests at once, long generations) on a
server exactly as you would run it.

| Model | Server | Cards | Wall time | Requests | Tokens generated | Prompt tokens evaluated | Decode per request, median |
|---|---|---|---|---|---|---|---|
| Ternary Bonsai 2 27B | decodrs, `--backend gpu2` | 2 | 2,771 s | 87 | 190,157 | 134,353 | 50.1 tok/s |
| Inkling-2-Mini | reference: llama.cpp, `-np 4` | 1 | 1,567 s | 82 | 98,719 | 245,634 | 48.8 tok/s |
| Inkling-2-Mini | decodrs, `-np 8` | 1 | 381 s | 47 | 39,577 | 50,604 | 64.5 tok/s |
| Inkling-2-Mini | decodrs, `--backend gpu2 -np 8` | 2 | 238 s | 43 | 29,098 | 45,204 | 81.8 tok/s |
| Qwen3.8-Flash-Next | reference: llama.cpp, `-np 4`, split | 2 | did not finish (1,760 s) | 104 | 90,135 | 191,212 | 58.8 tok/s |
| Qwen3.8-Flash-Next | decodrs, `--backend gpu2 -np 4` (branch `port/qwen4exp`) | 2 | 327 s | 44 | 31,465 | 31,596 | 83.1 tok/s |
| Qwen4-35B-A3B | reference: llama.cpp, `-np 4` | 1 | 588 s | 37 | 21,509 | 57,022 | 38.7 tok/s |
| Qwen4-35B-A3B | decodrs, `-np 4` (branch `port/qwen4exp`) | 1 | 335 s | 49 | 44,235 | 113,295 | 75.4 tok/s |

This is not scientific; read it as a reference for what day-to-day agent work feels like:

- One run per row. An agent takes a different path every time (more or fewer requests, longer or
  shorter answers), so wall time mixes the server's speed with how much work the model chose to
  do. Tokens generated per second over the whole run is the steadier figure: for Qwen4-35B-A3B,
  132 on decodrs against 37 on llama.cpp; for Qwen3.8-Flash-Next, 96 against 51.
- Every run produced a complete game whose files pass `node --check`. No game was opened or
  played, and nothing here says which model writes better code.
- The Qwen4-35B-A3B rows shared the host with other CPU work, and that model's accuracy checks
  on decodrs are not finished, so its decodrs row is provisional.
- The Qwen3.8-Flash-Next run on llama.cpp did not end by itself: its game files were complete
  after 1,147 s, the lead agent went on testing, then tried to read a screenshot, which
  llama-server rejects without a vision projector, and opencode retried until the run was
  stopped. Its figures cover the 1,760 s up to the last completed request.
- Not run: Bonsai on its reference server or on one card, Qwen3-0.6B.

The method and the full table are in [`docs/model-benchmarks.md`](docs/model-benchmarks.md).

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

## Run as a service

`decodrs-server` takes its settings from flags (`--host`, `--port`, `-m/--model`, `-a/--alias`, `-c`,
`--backend`, `--parallel`, an optional `--api-key`, and more) or from a `config.yaml` in which every
option is a key of the same name; the command line, then the environment, win over the file. Minimal
`~/.config/decodrs/config.yaml`:

```yaml
host: 127.0.0.1
port: 8080
model: /models/model.gguf
alias: decodrs
ctx: 65536
backend: gpu2
parallel: 8
```

```bash
cargo build --release -p decodrs-server && install -Dm755 target/release/decodrs-server ~/.local/bin/decodrs-server
install -Dm644 contrib/decodrs.service ~/.config/systemd/user/decodrs.service && systemctl --user enable --now decodrs
```

Clients (opencode, the OpenAI SDKs, curl) use `http://127.0.0.1:8080/v1`; `contrib/opencode.example.json`
has the opencode entry. All options, the API key, a connection checklist and troubleshooting:
[`docs/serving.md`](docs/serving.md).

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model files are not part of
this repository and carry their own licenses.
