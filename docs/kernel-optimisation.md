# Optimising GPU kernels in bonsai-rs

A working guide for an engineer tuning the PTX kernels in `crates/bonsai-gpu`
for the RTX 3080 (Ampere, `sm_86`). The method is general; the numbers are for
this card and this model (Ternary-Bonsai-2-27B, PTQ1_0 ternary weights).

The rule that overrides everything else: **a change is kept only if it is still
correct against the CPU backend and measurably faster on real shapes.** Clever
code that is not faster gets reverted.

## The loop

1. Measure. 2. Form one hypothesis about the limit. 3. Change one thing.
4. Re-check correctness. 5. Re-measure. 6. Keep or revert. Repeat.

Work from the largest effect to the smallest. The sections below are in that
order; do not skip ahead to instruction tweaks.

## 1. Profile first

Find which kernel dominates wall time and what limits it.

- Time each kernel on the model's real shapes, not toy sizes. The matrices that
  matter are 5120-, 6144- and 17408-wide; the batch sizes that matter are 1
  token (decode) and 32–512 tokens (prompt prefill).
- Classify the limit:
  - **Memory-bound:** time scales with bytes read. Typical for decode.
  - **Compute-bound:** time scales with arithmetic per byte. Typical for
    batched prefill.
  - **Launch-bound:** many tiny kernels; time is driver overhead and
    synchronisation. Typical for small elementwise ops.
- In this model the ternary matrix multiply is over 90% of runtime. Tune that
  until it is no longer dominant before touching anything else.

## 2. Set a ceiling before you start

Work out the best case from the hardware so you know when to stop.

- The 3080's memory bandwidth is about 760 GB/s.
- One decode step reads every trunk weight once: about 6 GB packed.
- So decode cannot exceed roughly 120 tokens/s on this card, whatever the
  kernel does. The original server measures 85–100 tok/s (its figure includes
  speculative MTP drafting, so it is not a like-for-like bound).
- Conclusion: decode has little headroom; prefill (about 1,100 tok/s on the
  original server) is where kernel work can pay off.

If a kernel is already within about 20% of its ceiling, move on.

## 3. Algorithm and data layout

Usually the biggest win, and the cheapest to reason about.

- **Read fewer bytes.** Keep weights packed at their on-disk size (28 bytes per
  128 weights, 1.75 bits each). Never expand them to a wider format on the GPU;
  reordering whole blocks for streaming is fine.
- **Coalesce.** Neighbouring threads must read neighbouring addresses, so a
  warp's loads become a few wide memory transactions.
- **Fuse passes.** Fold the sign flip and Hadamard transform into the front of
  the linear kernel, and norms/activations into its tail, instead of separate
  passes over the same data.
- **Split regimes.** Use one kernel for a single column (mat-vec) and a
  different tiled kernel for many columns. One kernel tuned for both is tuned
  for neither.
- **Decode once per tile.** In the batched kernel, decode each packed block
  once and reuse it across all token columns in the tile.

## 4. Occupancy: registers and shared memory

How many threads the GPU keeps resident depends on what each one costs.

`sm_86` limits per SM (confirm against NVIDIA's CUDA occupancy tables if a
decision hinges on one):

| Resource | Limit |
|---|---|
| Registers | 65,536 |
| Resident threads | 1,536 (48 warps) |
| Shared memory | 100 KB |

- Full occupancy needs at most 42 registers per thread. Each step above that
  removes resident warps.
- Higher occupancy helps memory-bound kernels (more loads in flight). It can
  hurt compute-bound kernels if it forces register spills. Measure both ways.
- Levers: block size, unroll factor, number of live accumulators, and moving
  lookup tables from registers to shared memory.
- Read the real numbers from the assembled binary rather than estimating:

  ```bash
  /opt/cuda/bin/cuobjdump -res-usage path/to/kernels.cubin
  ```

Each hot kernel should have a declared budget (registers, shared memory, stack)
checked by a test, so a later edit cannot silently cross a threshold.

## 5. Read the generated SASS

PTX is what we write; SASS is what runs. Check the inner loop of every hot
kernel after each structural change.

```bash
/opt/cuda/bin/ptxas -arch=sm_86 -O3 kernels.ptx -o kernels.cubin
/opt/cuda/bin/nvdisasm kernels.cubin        # see --help for per-function output
```

Look for:

- **Spills:** loads and stores to the local stack inside the loop. Reduce live
  values or the unroll factor.
- **Missed FMA:** a separate multiply and add where one fused instruction
  would do.
- **Redundant loads:** the same address read twice per iteration.
- **Loop overhead:** bounds checks, address recomputation or 64-bit index
  arithmetic that could be hoisted or narrowed to 32-bit.
- **Unexpected conversions:** integer/float conversions inside the loop.

Then change the PTX to remove what you found, and look again.

## 6. Inner-loop micro-optimisation (last)

Only once layout, occupancy and the SASS are sound.

- Lookup tables for the base-3 trit decode held in shared memory.
- Warp-shuffle reductions instead of shared-memory reductions.
- No divides or data-dependent branches in the loop; use selects.
- Integer accumulation where it is exact (ternary weights make this possible),
  converting to float once at the end.
- Unroll to match the packed block structure, not an arbitrary factor.

## 7. Guard rails

- **Correctness:** every kernel has a test against the CPU backend of the same
  trait on randomised inputs, including real-format PTQ1_0 blocks. The trit
  decode has only 256 input bytes: test it exhaustively.
- **Whole-model check:** the CPU reference in `crates/bonsai-model` matches the
  original server to about 1e-2 in log-probability. That is the noise floor of
  the original, not a bug; do not chase agreement tighter than that end to end.
- **Benchmarking discipline:** warm up, repeat, report the median and spread,
  and synchronise the GPU before stopping the timer. Fix the GPU's other load:
  the desktop compositor and any other server on the card change the numbers.
- **Regression gate:** store per-kernel baseline timings and fail the check if
  a kernel slows by more than a few percent.
- **VRAM:** the card has a few hundred MiB of headroom at most with the model
  loaded. Assert peak allocation at load and at full context.

## 8. Latency before bandwidth (lessons from the decode pass)

"Memory-bound" has two meanings, and they need opposite fixes.

- **Bandwidth-bound:** the kernel streams at the DRAM rate. Only reading fewer
  bytes helps.
- **Latency-bound:** every step waits for one DRAM (or shared-memory) round
  trip before it can continue. The kernel reads far below the DRAM rate and is
  far below the instruction rate too. Test for it: halve the resident CTAs; a
  latency-bound kernel takes twice as long, a compute-bound one does not.
  Fix it by requesting data one step before it is used (`KLOAD` / `VLOAD` in
  `attn2.ptx`: attention over 8200 keys went from 217 to 128 us for two
  queries). No arithmetic changes, so results stay bit-identical.
- **Shared-memory bank conflicts** are compute cost that no instruction count
  shows. Thirty-two lanes reading 32 different addresses in one bank take 32
  passes. Random table lookups cannot avoid this (the two-column mat-vec is
  bound by it: 83 us with the weights served from cache, 42 us when every
  lookup hits one address); structured accesses can (pad rows to 33 words).
  Measure with a run where all lanes read the same address.
- Measure a hypothesis before building on it. Issuing loads ahead of the FMA
  chain, four weight rows in flight instead of two, and a three-set pipeline
  for the gated-delta-net state load each looked right and changed nothing.

## 9. Instruction count before tensor cores (lessons from the K-quant batch kernel)

`kernels/kq_i8.ptx` (Gemma 4: 8-bit activation codes against 4/5/6-bit
weight codes on `mma.sync m16n8k32`, scales applied per 32-column sub-block
in f32). What the probes said, in the order they overturned the plan:

- **The mma was not the limit.** Replacing the mma by four XORs changed the
  time by 3 %; removing the 16 float instructions that scale and add its
  four results per lane took 43 % off. A kernel whose every mma needs
  per-output float work is bound by the instructions around the mma (about
  0.45 SM-cycles each with 18 warps resident, twice the cost the same
  instruction has in a loop of its own). Count instructions per mma first;
  time a build with the mma removed before designing around its rate.
- **Low-rank parts belong on the tensor cores too.** The minimum term of
  Q4_K / Q5_K is a rank-8 product per block (`m_j` x `xs_j S_j`): one f16
  mma per block instead of four FMAs per integer mma (-6 % overall), exact
  to 2^-39 of the block's largest term with a two-f16 split.
- **Decode a row once.** Four lanes of a compute warp hold the same row;
  whatever depends only on the row (sub-block scales) is decoded by the
  copier warps, one row per lane, and read back with one shared load.
- **A global load costs its warp about 0.7 us when its value is used.**
  Request the next half block's words into a second register bank half a
  block ahead (weight loads were 12-22 % of the run time before that).
- **A warp issues in order.** A shared load or an mma followed directly by
  its consumer is a stall: interleave the stages of neighbouring fragments
  (two register sets by fragment parity).
- **Rounds.** One CTA per SM for the whole K sweep means a launch takes
  `ceil(CTAs / 68)` rounds of the longest CTA: pick the warps per CTA (odd
  counts included) and the fragments per CTA so the last round is full
  (`kq_i8_plan`). 60 CTAs on 68 SMs is 12 % of the card idle.
- **Registers are not monotonic in the source.** Holding fewer values across
  the loop took Q6_K from 112 to 95 registers; three further "reductions"
  (one register set less, an address rebuilt per sub-block) each came back
  at 99. Read `cuobjdump -res-usage` after every edit. Measured launch
  limit on this card: 576 threads up to 96 registers, 544 up to 104, 512 up
  to 112 (about 57 K registers per CTA, not 65 K).
- **A memory-bound helper stays memory-bound.** The activation kernel reads
  x once (15.7 MB for 256 x 15360 f32); writing the rounded values back
  doubled its time, and a version with ten times fewer instructions was no
  faster.

## Checklist for one tuning change

- [ ] Stated which limit the change targets (memory, compute, launch).
- [ ] Kernel tests pass against the CPU backend.
- [ ] Register / shared-memory / stack usage read from the cubin and within budget.
- [ ] Inner-loop SASS inspected; no new spills.
- [ ] Benchmark on real shapes, both 1 token and a batch, median of repeated runs.
- [ ] Faster than baseline by more than the run-to-run spread; otherwise reverted.
- [ ] Baseline updated in the same commit.

## Tools

| Tool | Use |
|---|---|
| `ptxas` | Assemble PTX to an `sm_86` cubin |
| `nvdisasm` | Disassemble the cubin to SASS |
| `cuobjdump -res-usage` | Registers, shared memory and stack per kernel |
| Bench example in `crates/bonsai-gpu` | Timed runs on real shapes |
| Nsight Compute (not installed) | Hardware counters, if timing alone cannot explain a result |
