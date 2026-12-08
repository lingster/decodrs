---
name: gguf-port
description: Port a new GGUF model to decodrs and tune its GPU kernels against a reference server. Given a GGUF file, inspect it, build the missing code (forward pass, Backend methods, hand-written PTX kernels for its weight formats), benchmark against llama.cpp or vLLM with one shared script, then optimise the kernels in a measure / change one thing / re-measure loop with a ledger. Use this whenever the user wants decodrs to run a different model or GGUF, asks whether a GGUF is supported, wants a kernel for a new quantisation format (Q4_K, Q8_0, ...), wants to compare decodrs with llama.cpp or vLLM, or wants to tune or re-tune a PTX kernel, even if they do not say "port".
argument-hint: <path/to/model.gguf | Hugging Face URL> [reference: llama.cpp | vllm]
---

# Port a GGUF to decodrs and tune its kernels

Model: $ARGUMENTS

decodrs runs a model through three seams, and a new model plugs into them rather than replacing them:

- `Forward` (`crates/decodrs-api/src/lib.rs`) is one architecture's stateful forward pass. A new architecture is a new implementation.
- `Backend` (`crates/decodrs-gpu/src/lib.rs`) is the set of device operations. A new weight format is a new method here, with a CPU implementation and a PTX kernel.
- `Engine` (same file as `Forward`) is sampling and serving. It should not need to change.

The scripts are in this skill's `scripts/` directory; run them by absolute path. They use only the Python standard library.

## The order matters

Each phase produces the thing the next phase is checked against. Skipping ahead is how a port ends up fast and wrong, with nothing to tell you which kernel is at fault.

0. **Check the machine**: the GPUs, the build tools and the reference servers, before anything is downloaded or built.
1. **Inspect** the file, so the work is sized before any code is written.
2. **Reference first**: get the reference server running and record its speed and its outputs. That is both the target and the oracle.
3. **CPU forward pass**, slow and obviously correct, matched against the reference's log-probabilities.
4. **Device forward pass** with the simplest kernels that are correct, matched against the CPU pass.
5. **End to end** through the server, same benchmark as the reference.
6. **Tight loop**: tune one kernel at a time, with a ledger.
7. **Report**.

Work in the repo's usual way: a feature branch (a worktree if other work is in flight), tests green before merging, and no push unless the user asks. `source ~/.cargo/env` first in a non-interactive shell.

## 0. Check the machine

```bash
python3 <skill>/scripts/env_check.py --json target/port/env.json
```

It lists every NVIDIA card (name, compute capability, total and free VRAM, anything already running on it), the build tools (`cargo`, `ptxas`, `libcuda.so.1`, the Hugging Face CLI) and the reference servers (`llama-server`, `vllm`), and ends with what is missing. It installs nothing and touches no GPU. A reference that is not on `PATH` is passed with `--llama-server` / `--vllm`.

Use the result for the rest of the port; do not assume an RTX 3090:

- **Cards.** Take `--vram` for the inspect step from the card (or the sum of the cards for a split with `--backend gpu2`), and measure `--bandwidth` on it. `kernels: native` is `sm_86`. `untuned` (a later `sm_8x` card) should load the same cubins, but every launch geometry was measured on 68 or 82 SMs: re-measure before trusting one. `jit` (newer than `sm_8x`) needs a build with `PTXAS=none`. Neither is tested: say so in the report, and gate anything you tune for the new card so the `sm_86` path does not change. `unsupported`: stop and tell the user.
- **A card in use.** Do not stop what you did not start. Ask the user, or work on the other card.
- **Model given as a Hugging Face URL.** List the repository's GGUF files (`hf download <repo> --include '*.gguf' --dry-run`, or the repository's file page) and pick the largest quantisation whose file is at most about 85% of the VRAM it will run on, so a cache for the context fits; prefer a format decodrs already has a tuned kernel for when two are close. Tell the user the choice and the size, then download it. A download of tens of GB is disk and network the user may care about: say where it goes.
- **Missing tools or references. Ask before installing anything.** Name what is missing, what you would install, where, and roughly how large it is and how long it takes (`references/baselines.md`, "Installing a reference", has the commands), then wait for a yes. One question covering everything missing is better than several. Install into a directory of the user's choosing or a virtual environment, never system-wide and never with `sudo`. If the user declines every reference, stop: without one there is no oracle and no speed target. llama.cpp is the one to have, since only it runs the same GGUF; vLLM is a second speed target where the model fits.

## 1. Inspect

```bash
python3 <skill>/scripts/gguf_inspect.py MODEL.gguf --json target/port/inspect.json \
    --bandwidth <GB/s of the card> --vram <GiB>
```

It prints the architecture and hyper-parameters, the tokenizer, every weight format with its real bits per weight, the per-layer tensor layout, a gap list against what decodrs implements, and a decode ceiling: bytes of matrices read per token divided into the card's memory bandwidth. Get the bandwidth from `cargo run --release -p decodrs-gpu --example bench -- ceiling` on the target card; the default is the RTX 3080's measured 673 GB/s.

Read the output for three things:

- **Does it fit?** Weights plus a cache for the context must fit in VRAM. If they do not, stop and tell the user; no kernel fixes that.
- **Which format carries the bytes?** Tune the kernel for that format. A format that holds 1% of the bytes gets a correct kernel and nothing more.
- **What does the layer do?** The script does not know ops. Compare the tensor names with the architecture's code in llama.cpp (`src/models/*.cpp` or `src/llama-model.cpp` in the reference checkout) to list the ops: norm type, activation, attention variant, position encoding, anything in an unusual metadata namespace.

Tell the user the size of the job in a few lines (formats needing kernels, ops missing, the ceiling) and carry on. Stop only for a real blocker: it does not fit, or there is no reference that can run this file.

## 2. Reference first

Read `references/baselines.md` for how to start llama.cpp's server or vLLM fairly, and what cannot be compared.

```bash
python3 <skill>/scripts/bench_openai.py run http://127.0.0.1:PORT --label llama.cpp \
    --out target/port/ref.json --text bench/prompt.md
```

The script times every server the same way, from the client, so the numbers are comparable across llama.cpp, vLLM and decodrs-server. Then capture fixtures for correctness while the reference is up: token ids for a few prompts, and the top-20 log-probabilities of the next token (`tools/record_run.py` and the header of `crates/decodrs-model/tests/reference.rs` show the requests). Save them as test fixtures; the reference will not always be running, and only one process should hold the GPU while timing.

Only a reference that runs the same weights is an oracle. llama.cpp with the same GGUF is. vLLM usually runs the original unquantised weights, so it is a speed target only.

## 3 and 4. Build the code

Read `references/porting-map.md` now. It says where each piece goes, what already exists and can be reused, and the gates each stage has to pass.

The short version:

- New architecture: a module beside `crates/decodrs-model/src/cpu.rs` and `gpu.rs` implementing `Forward`, selected by `general.architecture` in `hparams.rs`. Write the CPU version first, from dequantised f32 weights.
- New weight format: a `load_*` and a `linear_*` method on `Backend`, implemented in `CpuBackend` first (that is the definition of correct), then in `NvBackend` with a PTX kernel in `crates/decodrs-gpu/kernels/`.
- The first kernel should be the plainest thing that works: one thread per output row, no tricks. It exists to be right, and to be the baseline the ledger starts from.

Gates, in order. Do not go on while one is red:

1. Host dequantiser agrees with llama.cpp's `gguf-py` (see `tools/check_dequant.py`).
2. CPU forward pass matches the reference's top-20 log-probabilities within the noise you can explain.
3. Every new kernel matches `CpuBackend` in a `crates/decodrs-gpu/tests/` test, on real shapes and on awkward ones (one token, a batch, sizes that are not a multiple of the block).
4. Device forward pass matches the CPU pass; greedy output matches the reference for a few hundred tokens, or diverges only where the reference's top two candidates are closer than the noise.
5. Every new kernel has a line in `tests/resources.rs` with a budget.

## 5. End to end

Start `decodrs-server` with the model and run the same benchmark:

```bash
python3 <skill>/scripts/bench_openai.py run http://127.0.0.1:8899 --label decodrs \
    --out target/port/ours.json --text bench/prompt.md
python3 <skill>/scripts/bench_openai.py compare target/port/ref.json target/port/ours.json
```

`compare` prints both runs, the ratio, and whether the generated text is identical. If the prompt token counts differ, the tokenizer or chat template is wrong; fix that before reading any speed number.

## 6. The tight loop

Read `docs/kernel-optimisation.md` in the repo before the first change. It is the method and the lessons from the first model: classify the limit (memory, compute or launch), set a ceiling, fix layout before instructions, watch the occupancy cliffs.

Each turn of the loop is one command:

```bash
python3 <skill>/scripts/kloop.py --ledger target/kloop --name "what changed, in a few words" \
    --match <kernel name as it appears in the bench output> \
    --check 'cargo test --release -p decodrs-gpu --test <kernel test> --test resources' \
    --bench 'cargo run --release -p decodrs-gpu --example bench -- --json {json}'
```

It runs the checks, refuses to measure if one fails, takes the best of three bench runs, and prints `KEEP`, `NOISE` or `REVERT` against the best so far. It commits and reverts nothing; do that yourself, one commit per `KEEP`.

Before the first turn, add the new kernel to the bench example on the model's real shapes, at one token and at a 256-token batch, so there is something to match. A full bench that takes minutes is not a tight loop: give the example a filter argument so one kernel's entry runs in seconds.

How to run the loop well:

- **One change per turn.** Two changes in one measurement tell you nothing about either.
- **Say the hypothesis first**, in the `--name`: which limit it targets and what you expect. A result you did not predict is the interesting one.
- **Largest effect first**: layout and bytes read, then occupancy, then launch count, then instructions.
- **Log the failures.** `REVERT` and `NOISE` rows are what stop the next person trying the same thing. `kloop.py --ledger target/kloop --show` prints the history.
- **Re-run the end-to-end benchmark after every few keeps.** A kernel that is 20% faster alone can be 0% faster in the model, if it was not the limit.
- **Stop when** the kernel is within about 20% of its ceiling, or three hypotheses in a row came back `NOISE` or `REVERT`. Then move to the next largest cost, or stop.
- Nothing else may use the GPU while timing. Check `nvidia-smi`; stop servers you started, and ask before stopping anything you did not.

To split the work across subagents, give each one kernel family (its `.ptx` file, its host wrapper, its test) so no two edit the same file, and have each keep its own ledger directory. Only one may measure at a time on one GPU, so stagger the timing or let them tune for correctness and resource budgets in parallel and measure in turn.

### Proven decode & GEMV techniques (bit-exact)

Apply these in the tight loop once the plain packed kernel is verified against `CpuBackend`:

- **32-row × 128-col lane-transposed cells (`qmat::to_device`).** Repack GGUF blocks on load into `[matrix][tile=32][group=128]` with 16-byte lane-contiguous code planes and 8-byte lane-contiguous scales (zero bit-width expansion). Every warp issues coalesced `ld.global.nc.v4.u32` (512 B/warp) weight loads and `ld.global.nc.v2.u32` scale loads into `dp4a.s32.s32`, with fused on-the-fly int8 activation rounding inside the kernel for `rows <= 2` (`MV_FUSED_MAX`).
- **Low-register batch-1 streaming GEMV (`*_mv_r1`, `ride_*_r1`).** Multi-token kernels (`nt = 4..16`) preload/decode an entire 128-col group in registers (`72–86` regs/thread → capped at 42–50% occupancy on `sm_86`). For `rows == 1`, weights are consumed once: loop over one plane/block at a time (add `.pragma "nounroll";` if `ptxas -O3` re-unrolls a small constant-trip loop) and omit multi-format switches in specialized `ride_*_r1` entries to drop to **39–56 regs** (0 spills → 75–100% occupancy). *Dispatch rule (Little's Law):* enable low-reg streaming on high-CTA calls (routed experts, `tiles >= 160`, or decode-heavy formats like NVFP4); keep wider unrolled loads on medium-CTA dense calls (`32–128` tiles) where per-warp MLP matters more than occupancy.
- **Single-launch self-resetting Split-K for skinny-`N` dense GEMV (`*_sk`).** When a dense GEMV starves SMs (`tiles <= 24`, `ng >= 16`, e.g. narrow projections or HC `down + inject` at 9 tiles on 82 SMs), split `K` across `grid.y` (`ks <= 8`, single-chunk `np <= nt`), write coalesced group partials (`st.global.cg.f32`) to L2-resident scratch, synchronize with `membar.gl` + `bar.sync 0` + `atom.global.add.u32` on a self-resetting counter (last CTA resets `cnt[tile] = 0` so it stays CUDA-graph safe), and reduce `g = 0..ng-1` in **exact group order** using an **8-way unrolled** L2 load loop (`L_sum_g8`) to hide L2 latency while staying 100% bit-identical. Do **not** split wide shapes (`tiles > 24`): `membar.gl` + atomic overhead outweighs occupancy gains once a shape already fills half a wave.
- **Fused epilogues, riding MoE waves, and CUDA-graph pass replay.** Fold elementwise glue (`silu_mul`, `situ`, `hc_lo`, `hc_post`) into linear epilogues (`qhc_mv.ptx`), ride small shared-expert grids on routed-expert waves (`ride_mv.ptx` / `linear_q_moe`), fuse recurrent sequences (`q4_gdn_fused.ptx`), replay small-batch (`<= 16` rows) passes via CUDA graphs (`set_pass_replay(true)`), and use the direct 8 B/row `argmax` / `argmax_rows` readback inside the graph for greedy `k = 1`.
- **Tight-VRAM & speculative serving.** For MoE models that exceed 16 GB VRAM, use host-backed LRU Paged Experts (`DECODRS_Q4_EXPERT_CACHE=<slots>`) streaming pre-packed device cells from host RAM. For block-speculative drafters (e.g. DFlash2), keep verification inside one unbroken CUDA graph with zero-copy rollback buffers, exact residual rejection sampling for `temperature > 0`, and O(1) prefix-cache snapshots.
- **Notable pitfalls (already measured & reverted).**
  - Unrolling shared-memory `L_sum_g` inside multi-format switch kernels (`ride_mv.ptx`) can push `ptxas` live ranges past the register budget (`82 → 100` regs).
  - Lowering `MV_GROUPS_PER_WARP` from 2 → 1 on small-`K` MoE `down` slightly helps standalone `exp_down` but regresses fused `linear_q_moe` due to doubled activation staging.
  - Format-branch ordering inside `ride_*` affects `ptxas` register allocation — always check `cargo test --release -p decodrs-gpu --test resources` after every PTX change.

## 7. Report

Give the user one table and the caveats:

| | prefill tok/s (short / 2K / 8K) | decode tok/s | output |
|---|---|---|---|
| reference | | | |
| decodrs, first correct version | | | |
| decodrs, tuned | | | |
| ceiling from bandwidth | | | |

Then: what matches the reference and how that was checked, the ledger's keeps and the notable reverts, VRAM used, what is not supported, and what was not measured. Update the README status section with the measured numbers and the date.
