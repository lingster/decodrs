# Qwen3.8 glue kernels (q-glue): handoff notes

Branch `port/qwen4exp-glue`, worktree `/data/cache/bonsai/wt-qwen-glue`. The commit to merge is
**a2578d4**. Head 3590c1f adds only the PM's `DECODRS_REQUIRE_GPU` rule (ffe9b8a). The ledger is
`/data/cache/bonsai/kloop-q-glue/ledger.tsv`; scripts and logs are in `/data/cache/bonsai/kloop-q-glue/`.

## 1. File map (crates/decodrs-gpu)

| file | what |
|---|---|
| `src/nv/q4_glue.rs` | `q4_mix` entry: checks, pre or fused-pre dispatch, down/up through `q4_glue_tc.rs`; `mix_add_args` (combine args, shared with ple); `check_width`, `row_threads`, `N_MAX = 2560` |
| `src/nv/q4_glue_tc.rs` | tensor-core variant choice (`tc_down`, `tc_up`, `tc_down_fused`), `tiled_min()` |
| `src/nv/q4_glue_dense.rs` | `Dense2`: FMA dense products in inkg_dot order (router logits; raw epilogue) |
| `src/nv/q4_glue_router.rs` | `q4_router`: `q4g_router1` (1–2 rows, one launch) or Dense2 + `q4g_topk` |
| `src/nv/q4_glue_ple.rs` | `q4_ple`: optional combine (`q4g_mix_pre` combine-only mode), `q4g_ple_gate`, `q4g_ple_conv` |
| `src/nv/q4_glue_dump.rs` | `DECODRS_Q4G_DUMP` activation dump (diagnostics) |
| `kernels/q4g_common.inc` | BSUM (CTA sum: butterfly, then warps in order), RMS_SCALE, SILU, ROW_GEOM, BF2 |
| `kernels/q4g_mix.ptx` | `q4g_mix_pre`: combine + grouped norm → xn, one CTA per row (xn = 0: combine only) |
| `kernels/q4g_tcv_down.ptx` (+`_end.inc`, `q4g_tcv_pre.inc`) | few-row TC down + inject: `q4g_tcv_down{1,2,4}`, `q4g_tcv_downp` (pre fused) |
| `kernels/q4g_tcv_up.ptx` | few-row TC up + gates + stream mean: `q4g_tcv_up{1,2,4}` (also copies fused inj) |
| `kernels/q4g_tc_down.ptx` (+`_end.inc`), `q4g_tc_up.ptx`, `q4g_tc_mma.inc` | tiled TC kernels (129+ rows), shared double buffer |
| `kernels/q4g_down.ptx`, `q4g_down_w.ptx`, `q4g_down_t.ptx` | FMA dense kernels in inkg_dot order (router now; formerly the mixer). `q4g_router1` lives in `q4g_down.ptx` |
| `kernels/q4g_topk.inc`, `q4g_router.ptx` | router top-k (macro), `q4g_topk` |
| `kernels/q4g_ple.ptx` | n-gram block |
| `src/cpu_q4/mod.rs` | CPU definition, `mix_tc_round` (P2 rounding) |
| tests | `tests/q4_glue_{mix,router,ple,poison,nv2}.rs`, `tests/q4_common/{mod,bufs}.rs`, budgets in `tests/resources.rs` |
| bench | `examples/serving/q4_glue.rs` (`bench -- q4g`) |

## 2. The P2 definition (accepted by the PM)

- **Operands rounded to f16.** Round to nearest even, subnormals kept:
  - every weight of down, inject and up (bf16 → f16; the 0.018% below 2^-17 round too);
  - `xn` going into down and inject;
  - `silu(lo/4)` going into up.
  Products are exact.
- **Device summation:**
  - one `mma.sync.m16n8k16.row.col.f32.f16.f16.f32` per 16 columns;
  - a *segment* is 256 columns, chained from 0;
  - a *group* is 2560 columns: grp = ((0 + seg0) + seg1) + …;
  - the dot is the group sums added in order, starting from group 0 (not 0 + g0).
- **Fixed positions:**
  - output o at mma row o % 16; activation row t at mma column t % 8;
  - inside a chunk, thread tig's k slots {2tig, 2tig+1, 2tig+8, 2tig+9} hold columns 4tig..4tig+3, for both operands.
- **Every variant must reproduce this.** The tests check bit equality across row counts.
- **CPU definition:** `CpuBackend::q4_mix_impl` with `mix_tc_round`, summing in f64.
  `DECODRS_Q4_MIX_F32=1` selects the old f32 definition.
  The model reference `decodrs-model/src/qwen4/hc.rs` stays f32 by PM decision.
- **CPU-vs-device tolerance:** cur and inj 3e-4 rms-relative. The cause is an operand that differs by one f32 ulp between CPU and device (norm sums in f64 vs f32, exp vs ex2.approx) and straddles an f16 boundary, which moves that product by 2^-11.
- **Real-activation accuracy:** `tools/mix_defs.py`, logs `mix_defs_{text,synth}.log`. P2 costs a few 1e-5 rms and about 1e-3 worst element against f64; bf16 is about 8x worse.

## 3. Dispatch and switches

- Mixer device requirements: BF16 weights, rank % 32 == 0, rank ≤ 512, n % 16 == 0, n ≤ 2560, hc = 4.
- **Down + inject:**
  - fewer than `tiled_min()` rows (129, `DECODRS_Q4G_TILED`): `q4g_tcv_down{1,2,4}` with NT = 1 (≤ 8 rows), 2 (≤ 16), 4 (above; tiles of 32 rows);
  - 129+ rows: `q4g_tc_down`.
- **Fused pre:** 1–2 rows, n = 2560, no combine → `q4g_tcv_downp`. `DECODRS_Q4G_FUSE=0` turns it off.
- **Up:** the same thresholds → `q4g_tcv_up{NT}` or `q4g_tc_up`.
- **Router:** 1–2 rows → `q4g_router1` (`DECODRS_Q4_ROUTER1=0` gives two launches); otherwise Dense2:
  - 1 row: `q4g_down_s`;
  - 2 rows: `w2`;
  - 3–32 rows: `w4` (when rank % 4 == 0);
  - 33+ rows: `q4g_down_t` (K % 8 == 0);
  - anything else: `q4g_down`.
  Then `q4g_topk`.
- Inherited from Inkling: `DECODRS_INK_SMALL_ROWS`.
- Diagnostics: `DECODRS_Q4G_DUMP=dir`, `DECODRS_Q4G_DUMP_ROWS` (default 64).

## 4. How to run

- Environment: `source /data/cache/bonsai/kloop-q-glue/env.sh`; set `CARGO_TARGET_DIR=/data/cache/bonsai/target-qwen-glue-bench` for release builds.
- Tests:
  ```
  DECODRS_REQUIRE_GPU=1 cargo test --release -p decodrs-gpu --test q4_glue_mix --test q4_glue_router --test q4_glue_ple --test q4_glue_poison --test resources -- --test-threads=1
  ```
- Two cards: `CUDA_VISIBLE_DEVICES=0,1 DECODRS_REQUIRE_GPU=2 … --test q4_glue_nv2`.
- Sanitizers: `kloop-q-glue/san.sh {racecheck|memcheck|initcheck|synccheck} <test>`.
- Bench: `target-qwen-glue-bench/release/examples/bench q4g [--only S] [--rs 1,8,256]`.
- Ledger turn: `kloop-q-glue/kl.sh "change"`, or `kl_quiet.sh`, which waits for GPU 1 to be idle (only time when GPU_SCHEDULE.md names you).
- `quiet_bench.sh` and `quiet_split.sh` are measurement helpers.
- To cut a kernel short, add a temporary `Q4G_SKIP` early return in `q4_mix_impl`: b = skip down, c = skip up. Remove it afterwards.

## 5. Timings (µs per call, GPU 1 exclusive window, 2026-12-04 ~08:20–08:40, MoE mixer unless noted)

| rows | 1 | 2 | 8 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| old FMA f32 (3f63e92..7d9c9d6) | 31.3 | – | 46.2 | ~120 | ~155 | ~300 | 531 |
| P2 at a2578d4 | 35.2 | 36.6 | 38.7 | ~76 | ~90 | 160 | 308 |
| P2, plain combine | 33.4 | 34.9 | 36.7 | | | | 277 |
| P2, no combine (fused) | 27.5 | 30.2 | 34.1 | | | | 224 |

- Breakdown at 1 row: pre 8.7, down 11.8, up 14.6.
- Breakdown at 256 rows: pre 75, down ~113, up ~120.
- The 32–128-row values were measured before the schedule rules, possibly while the card was shared: re-measure them.
- Router (512 experts) at 1 / 8 / 256 rows: 11.4 / 18.7 / 86.
- PLE at 1 / 8 / 256 rows: 19.7 / 23.1 / 274 (untouched plain kernels).

## 6. Next work

**Prefill (256 rows toward 200 µs).** The pre is near DRAM speed for its ~58 MB; the MoE source is 26 MB of that.
- (a) The pre also writes f16 xn [R][K], and the tiled down stages B directly as f16. Expected: half the B bytes, no cvt in the staging, about 15–25 µs.
- (b) `q4g_tc_down` with 2 m16 tiles per warp (128 outputs per CTA) to reuse each B fragment twice. Expected: about 20–30 µs on down. Watch the 255-register cap.
- (c) cp.async (sm_80) staging in place of the register round trip in `q4g_tc_mma.inc`. Expected: about 10–20 µs on each tiled kernel.
- At 256 rows `q4g_tc_up` already has 640 CTAs. `q4g_tc_down` has 96 CTAs of 8 warps (6 output tiles × 4 row tiles × 4 groups), about one per SM: occupancy-bound.

**The one-row gap (down 11.8, up 14.6, against a ~7.9 µs DRAM floor each).** Things measured:
- More chunks in flight did not help: UC = 16 on up gave 15.8 µs, and on down it exceeds the register file at 320 threads.
- Coalesced shared staging of up's weights: no gain at 1 row, slower at 32–128 rows (ledger 2026-12-04, source `tcv_up_staged.ptx`).
- So it is not DRAM latency or the access pattern.

Not yet tried:
- cut-short timing of the epilogue and segment sums against the mma chain;
- the CTA count against 82 SMs: tcv_down1 has 84 CTAs of 10 warps, tcv_up1 has 160 CTAs of 4 warps;
- tcv_down's ng = 4 last-CTA group combine (`part` round trip);
- launch overhead (~2–3 µs per launch in the back-to-back bench).

**Option 2 (PM: proposal only).** Measure how much of the pre's 8.7 µs is the MoE slot reads (10 × 10 KB per row) by cutting short, before proposing that the MoE weighted sum move upstream.

## 7. Tried and rejected (ledger rows)

- One-launch cooperative 1-row mixer with three grid barriers: bit-identical, but 33–36 µs against 31.3. A static grid hides latency worse than separate launches. Sources: `q4g_mix1*`.
- The "32 contiguous ranges" dot order (FMA): slower at every row count.
- Down blocked variants with 2 outputs per warp: more activation traffic, slower.
- Fused pre with a combine: slower (MoE 39.9 against 35.2 µs; each of 21 CTAs per stream recomputes the combine). Kept only without a combine.
- Few-row up: UC = 16, and coalesced shared staging (see 6).

## 8. Pitfalls

- **ptxas and registers:**
  - A register named `%tid` clashes with the special register (`%tid.x` parses as a video selector). Use `%tx`.
  - `ld.v4.u32` into `.f32` registers is an error; use `.f32` loads for raw words.
- **Register file:**
  - 640-thread CTAs need ≤ 102 registers; add `.maxntid 640` or ptxas allocates more and the launch fails with OUT_OF_RESOURCES.
  - 320-thread CTAs at about 184 registers failed to launch even below the arithmetic limit (allocation granularity).
- **Static shared memory:** 48 KB maximum. The tiled kernels double-buffer 2 × (64×80 + 64×80) halves = 40 KB, and up's g tile aliases the A buffers after the loop's last barrier.
- **Bank conflicts:** fragment rows need a row stride ≡ 32 bytes mod 128 for conflict-free 8-byte loads (SS = 80 halves).
- **Last-CTA patterns:** they are used in the router (`q4g_router1`), multi-group TC down, and the fused pre's write-back.
  - The writer does `st.cg` + `membar.gl`, then `bar.sync`, then thread 0 does `atom.add` on a counter zeroed at scratch creation.
  - The CTA that sees count == n − 1 resets the counter.
  - Its readers use `ld.global.cg`.
  - Never write in place what other CTAs of the same launch still read. The fused pre writes res and xn from the last reader, and inj goes through a scratch because it may alias the combine's inj.
- **Register clobbering in long PTX:** reusing `%u` and `%a` across a loop corrupted the second iteration twice (staging attempt). Give long-lived values their own registers.
- **Build script:** never stash or edit kernels while another cargo build of the same target dir runs; the build script reads `kernels/` mid-build.
- **Macro layer:** directives aren't recognised through `$()` (`#$(BODY)` fails); use `#if` on a parameter. Inside `#rep e`, macro parameter names shadow rep variables.
- **Accumulator signs:** a sum starting at +0 is never −0, so adding exact zeros (padding, empty steps) is an identity. That allows zero-filled tiles and dropping the `+0` adds.
- **mma fragments:** f16x2 `cvt.rn.f16x2.f32 d, hi, lo` puts the second operand in the low half.

## 9. The sibling model's quantised mixer (q4_hc_pre, q4_hc_lo, q4_hc_post)

- **q4_hc_pre** = `q4g_mix_pre` as it stands: optional combine, grouped norm → xn (f32).
  - Reuse the kernel directly: same arguments, plus `xn`.
  - The `xn = 0` combine-only mode already exists for ple.
- **q4_hc_lo** = `silu(lo * inv)` on rank outputs, `inj * inv` on the inject outputs. That is the epilogue of `q4g_tcv_down_end.inc` / `q4g_tc_down_end.inc` / the router's raw mode, as a tiny elementwise kernel over [R][rank] and [R][hc].
- **q4_hc_post** = the gate and mean stage of `q4g_tcv_up` / `q4g_tc_up` after g is known:
  `cur = (((0 + xn_0 sig(g_0)) + ...) + xn_3 sig(g_3)) * inv`, with g read from global instead of from the mma.
  Same SIGMOID macro, same order. One thread per (row, channel).
- **Definition point:** with quantised linears there are no f16 rounding points in these ops. Their definitions are the f32 CPU ones; write them bit-identical to the CPU except ex2.approx in sigmoid/silu, as the current kernels are.

## 10. The quantised mixer on the device (q-glue2)

- `src/nv/q4_hc.rs` + `kernels/q4g_hc.ptx`; `q4_stub.rs` forwards the three ops (with `enter()`).
  - `q4_hc_pre` launches `q4g_mix_pre` itself with `q4_mix`'s arguments: the combine and the norm
    are the same kernel, so the same bits (`tests/q4_hc.rs q4_hc_pre_res_equals_q4_mix` checks res).
  - `q4g_hc_lo`: one thread per element, `mul.rn` by 1/hc then `SILU` (the down epilogue's order);
    inj `* 1/hc` (exact for hc = 4). Any rank, any hc.
  - `q4g_hc_post`: one thread per (row, channel), scalar loads (no alignment demand on g / xn / cur),
    streams in order: `SIGMOID`, `mul.rn`, `add.rn` from 0, then `* inv` (the up kernels' stage).
    hc = 4.
- `q4_mix_q` is still the trait's default composition (5 launches + the linear_q ones).
- Tests: `tests/q4_hc.rs` (35B and Flash shapes, rows 1..257, row independence, whole `q4_mix_q`
  with Q8_0/Q6_K), `tests/q4_hc_poison.rs`, `tests/q4_hc_nv2.rs`, budgets in `tests/resources.rs`.
  Tolerance of the composed mixer against the CPU: 5e-2 (`assert_rel`), set by `linear_q`'s 8-bit
  activations (one product: 0.55% of output rms, 3.5% worst on random Q8_0 / Q6_K matrices).
- Scripts for this agent: `/data/cache/bonsai/kloop-q-glue2/{env.sh,san.sh}`.

## 11. q-glue2 kernel turns (window GPU 0, 2026-12-04 09:47; ledger rows of that time)

- (a) KEPT: at `r >= tiled_min()` the pre is `q4g_mix_pre_h` (writes xn also as f16, rounded as the
  staging would) and the down is `q4g_tc_down_h` (`BH = 1` in `q4g_tc_mma.inc`: B staged without
  cvt). MoE 256 rows 308 -> 290 us. `DECODRS_Q4G_XH=0` restores the f32 path.
- (d) KEPT: `q4g_tcv_up{1,2,4}x` (`XPF = 1`): the epilogue's xn loaded before the products.
  1 row 35.7 -> 34.4, 32 rows 71.9 -> 67.9. `DECODRS_Q4G_UPX=0` restores the old kernels.
- Both bit-identical: a hash of every output (rows 1..257) equal for all four switch settings.
- Cut short (temporary variants): the 1-row up costs the same with its mma chain replaced by adds,
  1.1 us less without its epilogue: it is bound by its 3 serial weight-load batches (20 chunks,
  UC = 8). Next idea there: software-pipeline the batches (issue batch i+1 before consuming i).
- 35B quantized mixer at 1 row: pre 7.2, down+inject 10.8, lo 2.2, up 5.2, post 2.3 (27.4 whole).
- Mixer now (MoE, us): 1/2/8/32/64/128/256 rows = 34.4/35.6/38.2/67.8/87.2/155.0/288.0.
- Candidates committed off (bit-identical, tests and sanitizers green with each on; hash check:
  `/data/cache/bonsai/kloop-q-glue2/zz_hash.rs` copied into `tests/` and run under each switch):
  - `DECODRS_Q4G_CPA=1`: `q4g_tc_down_hc`, the f16 xn staged by cp.async (`CPA` in `q4g_tc_mma.inc`);
  - `DECODRS_Q4G_UC=10|5`: the 1-row up with 10 / 5 chunks per load batch;
  - `DECODRS_Q4G_PRE4=1`: `q4g_mix_pre4` at <= 8 rows, a CTA per (row, stream) (`S4` in `MIX_PRE`:
    same thread -> channel map, so the same sums; each CTA recomputes the MoE sum).
  - Measure with `/data/cache/bonsai/kloop-q-glue2/window2.sh GPU` in a card window.

## 12. The two-part activation definition ("P1", `DECODRS_Q4_MIX_P1=1`, prepared for the PM)

- Definition: weights f16 as before; each activation operand (xn into down and inject, silu(lo/4)
  into up) as hi = f16(x), lo = f16(x - hi). CPU: `mix_tc_round2` (`hi + lo`, exact in f32) and the
  same f64 sums (`cpu_q4/mod.rs`, `mix_p1()`); one switch for the CPU definition and the device.
- Device: `TC_MMA_X` / `LO2` in `q4g_common.inc` (few-row kernels: `q4g_tcv_down{1,2,4}_p1`,
  `q4g_tcv_downp_p1`, `q4g_tcv_up{1,2,4}x_p1`): per chunk the high part's mma, then the low part's,
  into the same accumulator. Tiled: `q4g_tc_down_p1.ptx`, `q4g_tc_up_p1.ptx` (separate modules
  with dynamic shared memory, 61440 bytes: A | B | B-low double buffers; the bodies are
  `q4g_tc_down.inc` / `q4g_tc_up.inc`, shared with the default modules, whose PTX is unchanged).
- Under P1 the pre's f16 copy (candidate (a)) is not used (it is one part); UC / UPX switches ignored.
- Tests: run `q4_glue_mix` with the switch: cur / inj held to 5e-6 against the CPU (measured worst
  2e-6; P2: 3e-4), every row's bits equal across row counts (few-row and tiled kernels agree).
- 2026-12-04 (PM decision): P1 is THE definition (default). `DECODRS_Q4_MIX_P1=0` = single f16 (P2),
  `DECODRS_Q4_MIX_F32=1` = f32 (CPU). Prefill keeps candidate (a) in two-part form:
  `q4g_mix_pre_h2` writes the high then the low f16 parts of xn ([R][4n] each), `q4g_tc_down_h_p1`
  stages both (BH with P1 in `q4g_tc_mma.inc`); same bits as the f32-staged `q4g_tc_down_p1`.
- Measured: device vs CPU (two-part, f64 sums) worst 2.4e-6 relative on cur / inj (tests hold 5e-6,
  `q4_common::mix_tol`). Accuracy against exact f64 on the real dumps
  (`/data/cache/bonsai/kloop-q-glue2/tools/mix_defs.py`, logs `kloop-q-glue2/mix_defs_p1_*.log`):
  P1 worst cur 1.5e-6 / 2.3e-6, inj 1.1e-7, rms ~1e-8, against P2 3.7e-3 worst / 3.9e-5 rms (the
  old f32 device's own lo error was 1.4e-6 worst).
- Window 11:15 (GPU 0): the tiled two-part kernels are slow (MoE 256 rows 510 us against 308 for the
  few-row two-part kernels), so under the two-part definition `tiled_min()` is "never" (the tiled
  `_p1` kernels stay, tested with `DECODRS_Q4G_TILED=129`; same output hash either way). The
  two-part XH copy is then unused (it was 8 us slower anyway). PRE4 is on by default (<= 8 rows).
  MoE mixer now, rows 1/2/8/32/64/128/256: 32.4/33.8/36.4/68.5/92.6/164.5/307.8 us
  (single f16 before: 34.25/35.7/38.0/67.8/87.3/154.1/287.9).
- Open: why the tiled two-part kernels are slow (suspects: 60 KiB dynamic shared memory per CTA,
  the LO2 conversions in the staging done by every thread before each barrier).
