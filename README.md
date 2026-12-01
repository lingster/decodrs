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
