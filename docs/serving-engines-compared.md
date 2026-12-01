# vLLM, SGLang and llama.cpp compared

A short reference for choosing an inference server, and for understanding
where bonsai-rs sits. vLLM and SGLang are both moving quickly; treat the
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
  llama.cpp fork and bonsai-rs can read.
- Converted to fp16 the 27B model needs about 54 GB, against 10 GB of VRAM.

## Where bonsai-rs sits

bonsai-rs follows the llama.cpp side of the trade: packed ternary weights and
a single sequence. It borrows one idea from the server engines, prefix reuse,
adapted to this model's recurrent layers: state can only be rewound to a saved
snapshot, so the engine snapshots at the end of each prompt, after the system
prompt, and at intervals during long prefills. It does not yet do concurrent
sequences or paged KV cache.
