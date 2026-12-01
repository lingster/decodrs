# EAGLE-3 drafter: design notes (postponed)

**Status: postponed (2026-12-01).** Not implemented. The work resumes when a
server with more GPUs is available, because the training step does not fit
comfortably on the single RTX 3080 that also has to hold the model. Until then
bonsai-rs drafts one token per pass with the model's shipped MTP head.

## What EAGLE-3 is

EAGLE-3 is a speculative decoding method. A small draft head predicts several
future tokens cheaply; the full model then verifies them all in one forward
pass and keeps the longest correct prefix. Output is unchanged; only speed
improves.

Its three parts:

1. **A trained draft head.** One transformer layer that takes the target
   model's hidden states, fused from several depths (low, middle, high), and
   predicts the next token.
2. **Autoregressive drafting.** The head's own output is fed back into it to
   draft further tokens, normally as a tree of candidates rather than a single
   chain.
3. **Multi-step training.** The head is trained on its own earlier outputs, so
   the second and third drafted tokens stay accurate. Earlier EAGLE versions
   trained only on true hidden states and lost accuracy at depth.

## Why drafting pays on this model

Decode is memory-bound: one pass reads about 6 GB of packed weights whether it
evaluates one token or several. Verifying a few drafted tokens therefore costs
close to one ordinary pass. With per-token acceptance `p`, a chain of depth
`k` yields `1 + p + p² + … + p^k` tokens per pass.

Measured on this card with the original server: 62–68 tok/s without drafting,
86–91 tok/s with one MTP-drafted token per pass.

## What the model already ships

The GGUF contains a trained draft block, `blk.64` (the MTP / NextN head). It
is the same kind of component as an EAGLE head, trained for one step ahead.
bonsai-rs uses it for single-token drafting (`--spec-type draft-mtp
--spec-draft-n-max 1`).

## Constraints specific to this model

- **Recurrent layers limit tree drafting.** 48 of the 64 trunk layers are
  gated-delta-net recurrent layers. Each branch of a draft tree needs its own
  copy of their state, about 150 MiB. Attention layers can share a KV cache
  across branches with a mask; recurrent layers cannot.
- **VRAM.** Headroom is about 670 MiB at `-c 28672 --snapshots 4` on the
  10 GB card. That allows a chain or a very narrow tree, not the wide trees
  EAGLE-3 normally uses. A larger card removes this limit.
- **Rollback.** A rejected draft must restore the recurrent state to the last
  accepted token. This already exists for single-token drafting.

## Plan when resumed

1. **Chained drafting on the shipped head (no training).** Feed the MTP
   head's output back into itself to draft 2–3 tokens; verify in one pass.
   Measure acceptance at each depth. This is the EAGLE inference loop and is
   needed whatever head is used. Acceptance beyond depth 1 is unknown: the
   head was presumably trained for one step only.
2. **Narrow tree, if VRAM allows.** Top-2 candidates at the first draft
   position, with per-branch recurrent state. Keep only if it beats the chain
   after the extra state copies are paid for.
3. **Train the head the EAGLE-3 way.**
   - Collect hidden states from the 27B model over a text corpus (inference
     only; needs a hidden-state dump from `GpuModel`).
   - Fine-tune starting from the shipped `blk.64` weights, not from scratch,
     with multi-step training and, optionally, fused inputs from several
     depths.
   - Export the head to GGUF and load it in place of `blk.64`.
4. **Decide by measurement.** Keep each stage only if end-to-end decode speed
   through the real server improves and greedy output is token-identical to
   non-drafted decoding.

## Why it waits for a bigger server

- Training needs a framework such as PyTorch. That uses the CUDA libraries,
  which is acceptable offline but must stay out of the inference server.
- Collecting hidden states and training both need the GPU for many hours, and
  on the 3080 they compete with the model for 10 GB of VRAM.
- More VRAM also makes real tree drafting possible, which changes what the
  head should be trained for. Training on the 3080 first would mean training
  for the wrong shape.

## Open questions

- Acceptance rate of the shipped head at draft depths 2 and 3.
- Whether the original fork supports `--spec-draft-n-max` above 1 with this
  head, which would give a reference to compare against.
- Corpus for training: it should resemble the agent and tool-call traffic the
  server actually sees.
