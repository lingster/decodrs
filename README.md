# bonsai-rs

Rust inference server with hand-written PTX kernels for an RTX 3080, a from-scratch replacement
for the llama.cpp server path. It runs two models:

- Ternary-Bonsai-2-27B (GGUF arch `qwen35`, PTQ1_0 ternary weights)
- Gemma 4 12B (GGUF arch `gemma4`, Q4_K_M: Q4_K / Q5_K / Q6_K weights), text only

The server picks the forward pass from the file's `general.architecture`.

Crates (`crates/*`):
- `bonsai-api`    shared `Engine` trait
- `bonsai-gguf`   GGUF reader, dequantisers
- `bonsai-tok`    tokenizers (gpt2-style BPE for qwen35, `gemma4`)
- `bonsai-engine` sampler, prompt cache, generation loop
- `bonsai-gpu`    thin GPU adapter trait + NVIDIA sm_86 backend (PTX -> SASS cubin, driver API only)
- `bonsai-model`  forward passes (CPU reference + GPU) for qwen35 and gemma4
- `bonsai-chat`   chat template, tool-call/reasoning parsing
- `bonsai-server` OpenAI-compatible HTTP server

## Build and run

Needs Rust, an NVIDIA driver (`libcuda.so.1`), and optionally `ptxas` (set `PTXAS`, default
`/opt/cuda/bin/ptxas`; without it the driver JIT-compiles the PTX). No CUDA runtime libraries are used.

```bash
cargo build --release -p bonsai-server
./target/release/bonsai-server -m MODEL.gguf -c 28672 --snapshots 4 --host 127.0.0.1 --port 8899
```

The llama-server flags used by the original launch scripts are accepted. `--backend cpu` runs the
slow CPU reference; `--mock` runs without a model.

## Status: Ternary-Bonsai-2-27B (RTX 3080 10 GB, 2026-12-01)

- Greedy output matches the original llama.cpp fork token for token on the prompts tested.
- Prefill at prompts of 83 / 2066 / 8210 tokens: 850 / 1262 / 1241 tok/s
  (original fork: 366–454 / 1107–1160 / 1131–1177).
- One sequence only (`-np` > 1 is not supported); no grammar-constrained output.
- MTP speculative drafting (`--spec-type draft-mtp`, on by default when the model has an MTP block;
  `--spec-type none` / `--no-draft` turns it off): one token drafted and verified per pass, same output.
  Decode with it, 200 tokens after prompts of 83 / 2066 / 8210 tokens: 93 / 92 / 89 tok/s greedy
  (original fork with `--spec-draft-n-max 1`: 91 / 89 / 86).

## Status: Gemma 4 12B Q4_K_M (RTX 3080 10 GB, 2026-12-02)

Measured through the server with `bench_openai.py` (200 generated tokens, temperature 0), against
the llama.cpp fork's server on the same card:

| prompt tokens | decode tok/s | reference | prefill tok/s | reference |
|---|---|---|---|---|
| 92 | 75.2 | 72.7 | 1122 | 530 |
| 2076 | 73.9 | 68.7 | 2139 | 1846 |
| 8220 | 72.2 | 67.8 | 2450 | 2302 |

- Ahead of the reference on all six figures: decode by 4-8%, prefill by 6% at 8220 tokens up to
  2.1x on a short prompt. Client-side prefill speed includes computing the first token.
- Loads in about 3 s; the largest context that fits on this card is about 53,000 tokens. The 40
  sliding-window layers keep only a compacted window of key/value rows.
- Numerics: this model is very sensitive to rounding, and the reference's own CPU and GPU builds
  disagree with each other (up to 0.76 nats on a top-1 log-probability on the test prompts), so
  generated text does not match the reference token for token. In exact arithmetic the model goes
  wrong on a long-context test case; the reference rounds every matrix input to 8 bits, and doing
  the same reproduces its answer there. That rounding is therefore the default
  (`BONSAI_GEMMA_ACT_Q8=0` turns it off). See `crates/bonsai-model/src/gemma4/mod.rs`.
- Checked against the reference: tokenizer (3,824 of 3,824 captured cases), chat template (34 of
  34), output parser (reasoning channel and tool calls), prompt token counts, next-token
  log-probabilities within the reference's own CPU-versus-GPU band.
- Not supported: images and audio, a draft head, more than one sequence, grammar-constrained output.

## Porting another GGUF

Gemma 4 was ported with the workflow below. Any other model still needs a forward pass for its architecture and kernels for its
weight formats (K-quant kernels for Q4_K / Q5_K / Q6_K now exist). The `gguf-port` skill in `.claude/skills/` walks Claude Code through that. Open
Claude Code in this repo and run `/gguf-port path/to/model.gguf llama.cpp` (or `vllm`). It
inspects the file and sizes the job, records the reference server's speed and outputs, builds the
CPU and GPU forward passes with plain kernels checked against that reference, then tunes one
kernel at a time: `scripts/kloop.py` runs the tests, measures, and logs keep / revert in a ledger,
and `scripts/bench_openai.py` runs the same end-to-end benchmark on both servers.

See `docs/kernel-optimisation.md` and `docs/serving-engines-compared.md`.
For a learner's reference to every PTX kernel and the decode and prefill flows, open
`docs/ptx-kernels/bonsai-ptx-kernels.html` in a browser (regenerate with `python3 docs/ptx-kernels/gen.py`).
