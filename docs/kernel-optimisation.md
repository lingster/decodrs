# Optimising GPU kernels in decodrs

A working guide for an engineer tuning the PTX kernels in `crates/decodrs-gpu`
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
- **Whole-model check:** the CPU reference in `crates/decodrs-model` matches the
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
| Bench example in `crates/decodrs-gpu` | Timed runs on real shapes |
| Nsight Compute (not installed) | Hardware counters, if timing alone cannot explain a result |
