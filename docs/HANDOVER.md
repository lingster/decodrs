# Handover, 2026-12-04 22:15 (Completed 2026-12-05)

> **Status (2026-12-05):** All handover items and Qwen4 Options 1–4 are merged onto `main`:
> - `0bec64a`: Merged `merge/qwen4` + `perf/q3-chunk256` after full CPU + GPU regression with `DECODRS_Q4_STRICT_FINGERPRINTS=1` (0 skips, 0 fingerprint mismatches; Qwen4-35B-A3B documented provisional for the 3/1,717 `p100_prose` greedy steps). Measured Qwen3.8-Flash-Next Coder single-stream (`87.7 / 85.3 / 86.3 tok/s`) and agentbench (`33.7 s`, `-53%`), plus Inkling 3-run quiet agentbench (`40.1 / 38.2 / 39.0 s`, zero repeat-run penalty). Logs: `/data/cache/bonsai/merge-q4-logs/r3/`.
> - `a02ee19`: Split `crates/decodrs-server/src/lib.rs` into `lib.rs`, `routes.rs`, `generate.rs`, `chat.rs`.
> - `5ebbf6d` (Option 3): Fused GDN (`kernels/q4_gdn_fused.ptx`) + CUDA-graph pass replay on `Qwen4Batch` (`<= 16` rows, bit-identical). Logs: `/data/cache/bonsai/opt-logs/opt3/`.
> - `b041b59` (Option 2): Opt-in Tensor-Core QSA sparse GQA (`kernels/q4_attn_tc.ptx`, `DECODRS_Q4_ATTN_TC=1`, `+14.9%` at 32K prompt). Logs: `/data/cache/bonsai/opt-logs/opt2/`.
> - `5254c0e` (Option 4): Native NVFP4 routed experts (`ride_fp4_glu`/`ride_fp4_down`), `moe_sort2` two-table dispatch, and `tools/convert_qwen4_nvfp4_gguf.py` (`RadixArk/Qwen4-35B-A3B-NVFP4`). Logs: `/data/cache/bonsai/opt-logs/opt4/`.
> - `7aea246` (Option 1): DFlash2 speculative decoding (`kernels/dflash.ptx`, `tools/convert_dflash2_gguf.py`, O(1) rollback, `DECODRS_Q4_DFLASH`, exact greedy match, up to `237.6 tok/s` HTTP). Logs: `/data/cache/bonsai/opt-logs/opt1/` and `/data/cache/bonsai/opt-logs/final-http/`.

Work was paused at the owner's request. Nothing is running on either GPU or on the host, and no
server is listening on port 8080. Everything below is pushed to `origin`.

## What is where

| Branch | Head | State |
|---|---|---|
| `main` | see `git log` | Bonsai, Inkling, Qwen3-0.6B; server config, API key, limits, `/metrics`; Qwen3-0.6B pass replay, few-row attention, carried outputs. All tests green when merged. |
| `merge/qwen4` | `93d7fbc` | `main` plus the Qwen4 family (Qwen3.8-Flash-Next general and Coder, Qwen4-35B-A3B), the scheduler's eviction rewrite, recorded fingerprints, the resident-weight check. **Not merged: see "Blocking" below.** |
| `perf/q3-chunk256` | `a622c5d` | Qwen3-0.6B: unrolled kernel for the non-default 256/128-key chunks, and the next-steps list in `docs/qwen3-port.md`. Changes no default. Can merge with the next batch. |

Older working branches (`port/qwen4exp*`, `fix/evict-order`, `perf/pass-replay-*`, `merge/qwen3`)
are contained in the two above and exist only locally, with their worktrees under
`/data/cache/bonsai/wt-*`. They can be deleted once `merge/qwen4` is on `main`.

## Blocking the Qwen4 merge

1. **An owner decision.** Qwen4-35B-A3B's greedy check fails on 3 of 1,717 teacher-forced steps
   (`p100_prose` steps 10, 83, 298) under the rule adopted today; its next-token check passes
   17 of 17. Options put to the owner, unanswered: (a) merge with that one check failing and
   documented, model labelled provisional (recommended); (b) widen the near-tie limit for this
   model (not recommended: step 83 is a real disagreement); (c) hold the Qwen4 family and bring
   only the eviction rewrite to `main`. Evidence: `docs/qwen4-35b-accuracy.md` on `merge/qwen4`.
2. **A regression on the current head.** `93d7fbc` merged tonight's Qwen3 work into the branch
   (one trivial conflict). It compiles; its full regression was started and stopped for the
   pause, so **nothing has been tested on `93d7fbc`**. The previous head `2a77177` passed: CPU
   workspace 664, kernel suite 254, and on `e97025d`..`ca7355b` every model family on the GPUs
   (Flash-Next general 42/42 with recorded fingerprints, Coder 5/5, Bonsai 259, Inkling device
   gates, Qwen3 both kernels, Inkling agent benchmark three runs without a second-run penalty).
   To rerun: the script and per-family commands are in
   `/data/cache/bonsai/merge-q4-logs/reg.sh` (set `DECODRS_Q4_STRICT_FINGERPRINTS=1`); about
   90 minutes on both cards.

## Things found today that a successor must know

- **Silently wrong runs happen on this machine.** One Coder gate run (19:46) computed on
  corrupted data, passed its tolerances, and differed in every fingerprint; reruns were right.
  Cause unknown: a flip in GPU memory after upload, or a bad page-cache read on the host (the
  current checks cannot see the latter). An hour of looping with the resident check caught
  nothing. Rule: a device result counts only if its fingerprints match the record
  (`DECODRS_Q4_STRICT_FINGERPRINTS=1`) or a second run reproduces its bits. Bonsai, Inkling and
  Qwen3 have no recorded fingerprints yet. Design for a host-side check, not built:
  `docs/data-integrity.md` on `merge/qwen4`.
- **llama.cpp is not a stable reference for the Qwen4 family.** Its answer changes with how the
  same tokens are batched: by 0.03-0.26 in log-probability on Flash-Next and 0.3-1.0 on the 35B,
  where the top token flips. decodrs gives the same bits under any batching.
- **The eviction rewrite** (on `merge/qwen4` only) removes the second-run penalty of the agent
  benchmark: Inkling 46.3 s then 60.6 s before; 38.9 / 38.4 / 39.2 s after. It replaces the
  checkpoint classes and the system-prompt protection with one value-based rule.
- **Qwen3-0.6B chunk size.** 512 keys is the default. `DECODRS_Q3_DM_CHUNK=256` is 3-6% faster
  at 1-8 streams and about 1% slower at 64-256 streams with a shared prefix; that remainder is
  part of the definition. It changes decode bits (both real-model gates pass with it).

## Shared-machine rules (they cost time today when broken)

`/data/cache/bonsai/GPU_SCHEDULE.md` is the only authority for GPU use and now has a Host CPU
row as well. A non-owner runs nothing on a card, of any size. Timed runs need the host quiet:
CPU-only reference tests (20+ cores) and large downloads spoil them. Messages to a busy agent
arrive late, so the schedule file, not a message, is what grants a window. Never kill by a
process-name pattern that matches your own command line.

## Not done

- Qwen4 family on `main` (above). README rows for it are marked as measured on a branch.
- Speed of the Coder build on decodrs: never measured.
- SGLang comparison for Bonsai's base model and Qwen4-35B-A3B: prepared, not run (a two-card
  run and an unmerged-patch build; the 47 GB download is at 41 GB under
  `/data/cache/huggingface`). Only Qwen3-0.6B is measured against SGLang.
- A vLLM reference for Inkling.
- Qwen3-0.6B next steps, in order, with estimates in `docs/qwen3-port.md` on
  `perf/q3-chunk256`: prefill-first scheduling during a burst (time to first token at 128-256
  streams is 2-3 times SGLang's); the 0.16 ms per token outside the GPU pass; two linear steps
  that run at 40% of the kernels' ceiling in prefill.
- Qwen3.8-Flash-Next: single-stream decode keeps only one of the two cards busy; drafting in
  the serving path; the mixer is still the largest one-row cost (3.7 of about 12 ms).
- `crates/decodrs-server/src/lib.rs` is over the 300-line guideline (844 lines) and wants
  splitting once the Qwen4 merge has landed.
- Housekeeping: about twenty worktrees and target directories under `/data/cache/bonsai`.

## Resuming

Build environment (nothing Rust is on `PATH`; the shell is zsh, so put multi-step commands in
bash scripts):

```
export CARGO_HOME=/data/cache/bonsai/cargo RUSTUP_HOME=/data/cache/bonsai/rustup
export PATH=/data/cache/bonsai/cargo/bin:/opt/cuda/bin:$PATH
export CARGO_TARGET_DIR=/data/cache/bonsai/target-<name>
```

Device tests: `DECODRS_REQUIRE_GPU=1` (or `=2`) and `--test-threads=1`, so a test that cannot
open a GPU fails instead of skipping. Model paths, reference servers and per-model environment
variables are in `docs/model-benchmarks.md`, `docs/serving.md` and each port document. opencode
is configured at `~/.config/opencode/opencode.json` with the default model
`decodr/inkling-2-mini` on port 8080.

First steps when work resumes: get the owner's decision on the three greedy steps; rerun the
regression on `merge/qwen4`; merge and push; update the README's "measured on branches"
section and the provisional wording for Qwen4-35B-A3B.
