# Handover prompt: Qwen4 activation recording on a GPU

Paste everything below the line into a coding agent started in this repository on the GPU server.

---

Continue the Qwen4 activation-recording work in decodrs, on branch `feat/qwen4-activation-recorder`.
Read `docs/recording-activations.md` first. The goal is mechanistic interpretability of
Qwen4-35B-A3B: record activations, explore them, then train a sparse autoencoder (SAE) on them.

## State

It was written on a machine with no GPU and no real model.

- Done: `crates/decodrs-model/src/qwen4/record.rs` (recorder), trace filter and the new trace points
  `moe_wts` and `streams_out` in `qwen4/batch/`, `crates/decodrs-engine/examples/q4_record.rs` (CLI),
  `tools/trace_viewer/` (browser viewer), `tools/view_activations.py` (terminal viewer).
- Tested: recorded values against the CPU reference on tiny random models with the CPU backend;
  the viewer on synthetic recordings.
- **Not tested: anything on an NVIDIA card, the real GGUF, `{"text": ...}` input and `tokens.json`
  with the real tokenizer, or speed.**

## Facts to keep in mind

- The residual is 4 parallel streams of `n_embd` (8,192 values per token on the 35B), not one vector.
  `hc_mixed_attn` (2,048) is what a block reads and is the intended SAE input.
- The MoE's summed output is never stored: it is folded into the next mixer.
- The n-gram block changes the streams at its block, before `streams_in`.
- Pass replay is off while a trace is set, so recording is slower than serving.
- `docs/HANDOVER.md` reports silently wrong device runs on one machine. Trust a device result only if a
  second run reproduces its bits.

## Step 1: verify on the GPU

Stop and report if a check fails; do not loosen a limit to pass it. Ask me for the model path if you
cannot find it, and check that nothing else is using the card.

1. `cargo test --release -p decodrs-model --test qwen4_record` and
   `python3 -m unittest discover tools/trace_viewer`.
2. Regression on the device:
   `DECODRS_REQUIRE_GPU=1 DECODRS_Q4_BACKEND=nv cargo test --release -p decodrs-model --test qwen4_batch`
   and, with the real file,
   `DECODRS_REQUIRE_GPU=1 DECODRS_Q4_BACKEND=nv DECODRS_QWEN4_35B_MODEL=<first shard> cargo test --release -p decodrs-model --test qwen4_35b_trace -- --nocapture --test-threads=1`.
   The second also runs the CPU backend and copies about 18 GB of weights into host memory. Compare
   any failure with `main` before blaming this branch.
3. Record 3 short documents of text at layers 0, 10, 20, 30 and 39 into a new directory, twice. The two
   recordings must be identical byte for byte (`cmp` each shard).
4. Record the same documents with `--backend cpu` and report the relative rms difference per tensor.
   Use very short documents: it is slow. A few percent is expected on `hc_mixed_attn`, because the
   device uses int8 activations; compare `moe_ids` as sets, since near-ties can swap.
5. Record `streams_out` at layer 39 and check it is finite and close to the CPU run.
6. Measure recording speed at 1 layer and at 40 layers, and confirm that serving speed with no trace set
   is unchanged from `main` (`q4_bench`).
7. Open the viewer on the recording. Check that the text reads correctly, including non-English text.

Add the results to the PR, and fix what is broken in small commits.

## Step 2: record a training set (ask me first)

Propose a dataset, its licence, a layer (start near 20) and the disk needed. `hc_mixed_attn` is 4 KB per
token per layer: 1 million tokens is 4.1 GB. Start with 1 million tokens.

## Step 3: train a first SAE (agree the plan with me first)

Train a TopK SAE on `hc_mixed_attn`. Leave out position 0 if its norm is an outlier, shuffle across
documents, and hold out whole documents. Report the fraction of variance explained, L0 and dead features
on the held-out set. Then extend the viewer to show top activating tokens per feature.

Do not change serving defaults or existing kernels, and do not merge the PR: I will.
