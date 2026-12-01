# bonsai-rs

Rust inference server for Ternary-Bonsai-2-27B (GGUF arch `qwen35`, PTQ1_0 ternary weights),
a from-scratch replacement for the `bonsai2` llama.cpp fork's server path on an RTX 3080.

Crates (`crates/*`):
- `bonsai-api`    shared `Engine` trait
- `bonsai-gguf`   GGUF reader, dequantisers, tokenizer
- `bonsai-gpu`    thin GPU adapter trait + NVIDIA sm_86 backend (PTX -> SASS cubin, driver API only)
- `bonsai-model`  qwen35 forward pass (CPU reference + GPU)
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

## Status (RTX 3080 10 GB, 2026-12-01)

- Greedy output matches the original llama.cpp fork token for token on the prompts tested.
- Measured through the server: decode 62–70 tok/s, prefill about 530–700 tok/s
  (original fork: 85–100 and about 1100).
- One sequence only (`-np` > 1 is not supported); no MTP speculative drafting; no grammar-constrained output.

See `docs/kernel-optimisation.md` and `docs/serving-engines-compared.md`.
