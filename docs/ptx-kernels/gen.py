#!/usr/bin/env python3
"""Generates decodrs-ptx-kernels.html (static, no runtime JS) from body.html and style.css.

Run: python3 docs/ptx-kernels/gen.py
"""
import html, os, re

E = html.escape
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decodrs-ptx-kernels.html")

# ---------------------------------------------------------------- instructions
# (group, [(mnemonic, uses, kind, inputs, output, what)])
INSTR = [
 ("Reading the launch arguments and thread identity", [
  ("ld.param.u64 / .u32 / .f32", 355, "mem", "name of a kernel parameter", "register", "Copies one launch argument into a register. Pointers are u64, sizes are u32, constants such as eps are f32. Cheap: parameters sit in a small per-launch constant area."),
  ("mov.u32 %r, %tid.x", "—", "cmp", "special register", "register", "Reads a built-in register. <code>%tid</code> is the thread's index inside its block, <code>%ntid</code> the block size, <code>%ctaid</code> the block's index in the grid. Every kernel starts by turning these into “which row / token / element am I”."),
  ("mov.u32 / .u64 / .f32 / .b32", 366, "cmp", "register or constant", "register", "Copy. Also how constants are loaded: <code>mov.f32 %acc, 0f00000000</code> is 0.0 written as raw hex bits."),
 ]),
 ("Integer arithmetic (index and address maths, trit decoding)", [
  ("add.u32 / add.u64 / add.s32", 734, "cmp", "a, b", "a + b", "Addition. The u64 form is pointer arithmetic: base address plus byte offset."),
  ("sub.u32 / sub.u64", 39, "cmp", "a, b", "a − b", "Subtraction."),
  ("mul.lo.u32 / mul.lo.u64", 147, "cmp", "a, b", "low half of a × b", "Ordinary multiply. Also the base-3 decoder: multiplying a packed byte by 3 pushes the next trit into bits 8–9."),
  ("mul.wide.u32", 212, "cmp", "a, b (32-bit)", "64-bit product", "Multiply two 32-bit values into a 64-bit result in one step. Used to turn an element index into a byte offset (<code>index × 4</code>) without overflow."),
  ("mad.lo.u32", 75, "cmp", "a, b, c", "a × b + c", "Multiply-add. Typical use: <code>row = block_y × rows_per_block + thread</code>."),
  ("div.u32 / rem.u32", 57, "cmp", "a, b", "quotient / remainder", "Integer divide and modulo. Slow on a GPU, so they appear only in set-up code, never in an inner loop."),
  ("min.u32", 39, "cmp", "a, b", "smaller", "Clamps an index so a thread past the end of the data still forms a legal address."),
  ("shl.b32 / shl.b64 / shr.u32", 279, "cmp", "value, bit count", "shifted value", "Shift left / right: multiply or divide by a power of two, or move a byte into position."),
  ("shr.s32", 3, "cmp", "signed value, bit count", "shifted value, sign kept", "Arithmetic shift right. Cuts a signed 16-bit activation into 4-bit slices for the integer tensor cores; the top slice keeps the sign."),
  ("bfe.s32", 2, "cmp", "value, start bit, length", "that bit field, sign-extended", "Bit-field extract: pulls a signed 6-bit weight out of a packed word in one instruction. Used for the draft head's 6-bit weights."),
  ("and.b32 / or.b32 / xor.b32 / not.b32", 105, "cmp", "a, b", "bitwise result", "Bit masking. <code>and … 255</code> extracts one byte; the tensor-core weight kernel turns trits 0/1/2 into signed 4-bit −1/0/+1 with an add and an <code>xor</code>."),
 ]),
 ("Floating-point arithmetic", [
  ("add.f32 / sub.f32 / mul.f32", 250, "cmp", "a, b", "result", "Single-precision maths, rounded to nearest."),
  ("fma.rn.f32", 42, "cmp", "a, b, c", "a × b + c", "Fused multiply-add: one instruction, one rounding. The accumulate step of every dot product."),
  ("add.rn.f32 / mul.rn.f32", 6, "cmp", "a, b", "result", "Same as add/mul, but the explicit rounding mode forbids the assembler from fusing them into an FMA. Used where results must match the CPU reference bit for bit."),
  ("div.rn.f32 / rcp.rn.f32 / sqrt.rn.f32", 47, "cmp", "a (, b)", "a/b, 1/a, √a", "Correctly rounded divide, reciprocal and square root. Used in the norms."),
  ("ex2.approx.f32 / lg2.approx.f32", 3, "cmp", "a", "2^a, log2(a)", "Fast approximate exponential and logarithm. <code>exp(x)</code> is built as <code>2^(x × log2 e)</code> for SiLU, sigmoid and softmax."),
  ("max.f32 / min.f32", 28, "cmp", "a, b", "larger / smaller", "Running maximum in the softmax; clamping before the f16 conversion."),
  ("abs.f32", 2, "cmp", "a", "|a|", "Absolute value. Finds the largest activation in a 128-column block, which sets that block's quantisation step."),
 ]),
 ("Conversions", [
  ("cvt.u64.u32 / cvt.u32.u16 / cvt.u16.u32", 37, "cmp", "integer", "wider or narrower integer", "Change integer width, for example before 64-bit address maths."),
  ("cvt.rn.f32.u32 / cvt.rn.f32.s32", 13, "cmp", "integer", "float", "Integer to float: a trit 0/1/2 becomes −1/0/+1, and the integer tensor cores' exact sums go back to f32 before the block scale is applied."),
  ("cvt.rni.s32.f32", 1, "cmp", "float", "nearest integer", "Rounds a float to an integer: the step that quantises an activation to 16-bit fixed point for the integer tensor cores."),
  ("cvt.f32.f16", 13, "cmp", "16-bit float", "32-bit float", "Widens a half-precision value: the block scale of the ternary weights, and KV-cache entries."),
  ("cvt.rn.f16.f32", 5, "cmp", "32-bit float", "16-bit float", "Narrows to half precision, rounding to nearest: activations for the tensor cores, K and V rows for the cache."),
 ]),
 ("Compare, select and branch", [
  ("setp.lt / .le / .ge / .eq / .ne / .gt", 266, "cmp", "a, b", "predicate (1 bit)", "Compare and store true/false in a predicate register <code>%p</code>."),
  ("and.pred / or.pred / not.pred", 21, "cmp", "predicates", "predicate", "Combine conditions."),
  ("mov.pred", 1, "cmp", "predicate", "predicate", "Copies a true/false flag."),
  ("selp.b32 / .b64 / .f32", 65, "cmp", "a, b, predicate", "a if true else b", "Branch-free choice. Preferred to a branch inside loops because all 32 threads of a warp stay in step."),
  ("@%p … / @!%p …", "—", "cmp", "predicate", "—", "Prefix that makes the following instruction conditional, e.g. <code>@!%p st.global.f32 …</code> stores only for in-range rows."),
  ("bra LABEL", 194, "cmp", "label", "—", "Jump. With an <code>@%p</code> prefix it is a loop or an early exit; nearly all uses are conditional."),
  ("ret", 50, "cmp", "—", "—", "End of the kernel for this thread."),
 ]),
 ("Memory access", [
  ("ld.global.f32 / .u32 / .u16 / .u8", 130, "mem", "address in VRAM", "register", "Load from device memory. This is the slow one: hundreds of cycles if the data is not in cache. The decode kernels issue these early so the wait overlaps other work."),
  ("ld.global.nc.u32", 4, "mem", "address in VRAM", "register", "Load marked non-coherent: a promise that nothing writes this memory during the kernel, which lets the hardware use its read-only cache path. Used for the packed weights (written a few times in the source, repeated 7 times per row by a macro)."),
  ("ld.global.v2.f32 / .v4.u32", 9, "mem", "address", "2 or 4 registers", "Vector load: 8 or 16 adjacent bytes in one transaction."),
  ("st.global.f32 / .u32 / .b16", 76, "mem", "address, register", "VRAM", "Store to device memory: the kernel's result."),
  ("ld.shared.f32 / .u32", 86, "mem", "offset in shared memory", "register", "Load from the block's on-chip scratch memory. A few cycles, no trip to VRAM. Lookup tables and tiles live here."),
  ("st.shared.f32 / .v4.u32", 76, "mem", "offset, register", "shared memory", "Store to shared memory: building a lookup table, staging a tile."),
  ("ld.volatile.shared / st.volatile.shared", 4, "mem", "offset in shared memory", "register / shared memory", "A shared-memory access the assembler must perform exactly where written, never cached in a register. Used for the “blocks ready” counters that copier warps publish and compute warps poll."),
  ("atom.global.add.u32", 1, "mem", "address in VRAM, value", "the value before the add", "Atomic add: many threads bump one counter and each gets a distinct slot number back. Used once, to append matching scores to the candidate list in <code>select_ge</code>. The list order is arbitrary, which is fine there because the CPU only needs the set."),
 ]),
 ("Cooperation between threads", [
  ("bar.sync 0", 45, "sync", "barrier number", "—", "Every thread of the block waits here until all have arrived. Needed between “some threads write shared memory” and “other threads read it”."),
  ("shfl.sync.bfly.b32", 14, "sync", "value, lane distance, mask", "another lane's value", "Warp shuffle: read a register of another thread in the same 32-thread warp, with no memory involved. Five rounds (distance 16, 8, 4, 2, 1) sum or max a value across the warp."),
  ("bar.arrive", 3, "sync", "barrier number, thread count", "—", "Signals a barrier without waiting at it. A compute warp says “I am done with this block” and carries on; only the copier warps sleep in <code>bar.sync</code> until every compute warp has arrived, then overwrite the block."),
  ("vote.sync.any.pred", 2, "sync", "predicate, lane mask", "predicate", "True if any thread of the warp has its predicate set. Tensor-core attention asks “did any row's running maximum move?” and skips the rescale when none did."),
 ]),
 ("Tensor cores", [
  ("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 (and .s4.u4)", 9, "cmp", "A: 16×64 tile of signed 4-bit integers (4 regs), B: 64×8 tile of 4-bit integers (2 regs), C: 16×8 s32 (4 regs)", "D = A × B + C, exact integers (4 regs)", "The prefill workhorse. One warp multiplies a 16×64 tile by a 64×8 tile: 8,192 multiply-adds per instruction, four times the f16 form. A ternary weight is exactly a signed 4-bit integer, and a 16-bit activation is four 4-bit slices, so four of these give an exact 16-bit product. <code>s4.u4</code> is used for the lower slices (unsigned), <code>s4.s4</code> for the top slice (carries the sign)."),
  ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32", 10, "cmp", "A: 16×16 f16 tile (4 regs), B: 16×8 f16 tile (2 regs), C: 16×8 f32 (4 regs)", "D = A × B + C (4 regs)", "One warp multiplies a 16×16 half-precision tile by a 16×8 tile and accumulates in f32. The tiles are spread across the 32 threads' registers in a fixed pattern. Tensor-core attention uses it twice per block of keys: queries × keys for the scores, then softmax weights × values for the output. Also the older f16 weight kernel."),
 ]),
]

# ---------------------------------------------------------------- kernels
# name, file, bound, regs, shared, grid, args[(name,type,dir,desc)], out, what
K = []
def k(*a): K.append(a)
def kg(title, note=""): K.append((title, note))

kg("Ternary weight products", "Where almost all the time goes. One kernel family per regime: one token, two tokens (a token plus its draft), and batches.")
k("ptq_matvec", "ptq_matvec.ptx", "mem", "40 / 42", "31,616 B", "x = column chunk, y = row chunk; 256 threads",
  [("p_w","u64","in","packed ternary weights (28-byte blocks)"),("p_x","u64","in","input activations, f32, already Hadamard-folded"),
   ("p_part","u64","out","partial sums, one per (column chunk, row)"),("p_rows","u32","in","output rows of the matrix"),
   ("p_bpr","u32","in","128-weight blocks per row"),("p_row_stride, p_blk_stride","u64","in","byte distance between rows and between blocks, so either memory layout works"),
   ("p_kc","u32","in","column blocks each thread block walks"),("p_nj","u32","in","rows each thread owns (up to 8)")],
  "part[chunk][row] = partial dot product",
  "The decode workhorse: one ternary matrix times one activation vector, exact f32. For each 128-column block it first builds 26 lookup tables in shared memory (each of the 256 possible weight bytes maps to the signed sum of 5 activations). A row of 128 weights then costs 26 table lookups instead of 128 multiplies. Weight loads for the next rows are issued before the table build so the wait on VRAM overlaps it.")
k("ptq_reduce", "ptq_matvec.ptx", "launch", "17 / 42", "0", "one thread per row",
  [("p_part","u64","in","partial sums from ptq_matvec"),("p_y0, p_y1, p_y2","u64","out","up to three output buffers (a stacked matrix feeds several consumers)"),
   ("p_rows, p_n","u32","in","row count, number of column chunks"),("p_r0, p_r1","u32","in","row boundaries between the three outputs"),("p_add","u64","in","optional vector to add (the residual), or 0")],
  "y[row] = Σ part[chunk][row] (+ add[row])",
  "Adds the per-chunk partial sums in a fixed order, so results are identical run to run, and optionally folds in the residual connection so no separate add launch is needed.")
k("ptq_matvec2", "ptq_matvec.ptx", "mem", "64 / 85", "63 KiB (dynamic)", "x = column chunk, y = row chunk; 256 or 512 threads, one block per core",
  [("p_w","u64","in","packed ternary weights"),("p_x","u64","in","first activation column; the second is p_xstride bytes further"),("p_part","u64","out","partial sums; the second column is p_pstride bytes further"),
   ("p_rows, p_bpr","u32","in","matrix shape"),("p_row_stride, p_blk_stride","u64","in","layout strides"),("p_kc, p_nj","u32","in","column blocks per thread block, rows per thread"),
   ("p_xstride, p_pstride","u64","in","byte distance between the two columns' inputs and outputs")],
  "part[column][chunk][row] for two columns",
  "<code>ptq_matvec</code> for two activation vectors at once: the token just chosen and the drafted token after it. The weights are read once. Every lookup-table entry holds a pair of sums, one per column, so a weight byte costs one 64-bit shared load for both. Each column's arithmetic and its order are exactly <code>ptq_matvec</code>'s, so the result is bit-identical to running the tokens one at a time. The pair tables need 53 KiB, so one block is resident per core.")
k("ptq_reduce_n", "ptq_matvec.ptx", "launch", "18 / 42", "0", "x = rows, y = column",
  [("p_part","u64","in","partial sums"),("p_y0, p_y1, p_y2","u64","out","up to three output buffers"),("p_rows, p_n, p_r0, p_r1","u32","in","as ptq_reduce"),
   ("p_add","u64","in","optional residual to add, or 0"),("p_pstride","u64","in","byte distance between columns")],
  "y[column][row] = Σ part (+ add)",
  "<code>ptq_reduce</code> for several columns in one launch.")
k("ptq_s4_p4 (and ptq_s4_p3)", "ptq_s4.ptx", "cmpb", "78 / 80", "53,008 B (dynamic)", "x = row tile, y = 64-token tile; up to 22 compute warps + 2 copier warps, one block per core",
  [("p_w","u64","in","packed ternary weights"),("p_b","u64","in","activation records written by act_s4"),("p_y0, p_y1, p_y2","u64","out","output buffers, f32 [token][row]"),
   ("p_add","u64","in","optional residual to add at the final store, or 0"),("p_rows, p_bpr","u32","in","matrix shape"),("p_row_stride, p_blk_stride","u64","in","layout strides"),
   ("p_ntok, p_nfrag","u32","in","tokens in the batch; 8-token fragments per tile (1–8)"),("p_r0, p_r1","u32","in","row boundaries between the outputs"),
   ("p_wshared","u32","in","1 = copier warps also stream the weights")],
  "Y[token][row] = W × X (+ add)",
  "The prefill workhorse: one ternary matrix times up to 64 activation vectors on the integer tensor cores. Activations arrive as 16-bit integers cut into four 4-bit slices. Compute warps (16 rows each) decode trits straight into 4-bit tensor-core inputs and run <code>mma.sync m16n8k64</code>, eight multiplies per 64 columns per 8 tokens; everything up to the final scale is exact integer arithmetic. Two copier warps stream the next block's weights and slices from VRAM into a two-entry ring in shared memory, so a compute warp never waits on a VRAM load inside its loop. The <code>_p3</code> variant uses three slices (12-bit activations): a third fewer multiplies, more rounding noise; not the default.")
k("act_s4_p4 (and act_s4_p3)", "ptq_s4.ptx", "mem", "25 / 42", "0", "one warp per (token slot, 128-column block); 256 threads",
  [("p_x","u64","in","f32 activations"),("p_b","u64","out","records: slices in tensor-core order, then the scales"),("p_perm","u64","in","column order that the weight decode produces"),
   ("p_ntok, p_bpr","u32","in","tokens, 128-column blocks per row"),("p_nfrag, p_nslots","u32","in","tile geometry")],
  "per (token, block): four 4-bit slices of q = round(x / s), and the step s",
  "Quantises activations for <code>ptq_s4</code>. For each token and each 128-column block it finds the largest magnitude, picks the step <code>s = max|x| / 32767</code>, rounds every value to a 16-bit integer and writes its 4-bit slices already arranged the way the tensor-core instruction wants its second operand.")
k("ptq_mma", "ptq_mma.ptx", "cmpb", "61 / 64", "16,384 B", "x = row tile, y = token tile (up to 64 tokens); 256 threads",
  [("p_w","u64","in","packed ternary weights"),("p_xh","u64","in","activations as f16, [token][column]"),("p_y0, p_y1, p_y2","u64","out","output buffers, f32 [token][row]"),
   ("p_rows, p_bpr","u32","in","matrix shape"),("p_row_stride, p_blk_stride","u64","in","layout strides"),("p_ntok","u32","in","tokens in the batch"),
   ("p_nfrag","u32","in","8-token fragments per tile (1–8)"),("p_r0, p_r1","u32","in","row boundaries between the outputs")],
  "Y[token][row] = W × X",
  "The earlier batch kernel, on the half-precision tensor cores. Kept as a fallback (<code>DECODRS_ACT_PLANES=0</code>); <code>ptq_s4</code> replaced it. Each warp owns 16 rows. It peels trits out of the packed bytes straight into the tensor-core input registers (as f16 −d / 0 / +d), reads the activation tile from shared memory, and runs one <code>mma.sync</code> per 16 columns per 8 tokens. Up to 32 f32 accumulators stay in registers for the whole sweep.")
k("xh_prepare", "ptq_mma.ptx", "launch", "8 / 42", "0", "one thread per element",
  [("p_x","u64","in","f32 activations"),("p_y","u64","out","f16 activations"),("p_n","u32","in","element count")],
  "xh[i] = f16(clamp(x[i], ±65504))",
  "Used only with <code>ptq_mma</code>. Converts a batch of activations to half precision for the tensor cores. The clamp stops a huge value becoming infinity (infinity × a zero weight would be NaN).")
kg("Embedding, norms and rotations")
k("embed_ptq1_0", "misc.ptx", "launch", "24 / 42", "0", "x = group of 8 blocks, y = token; 256 threads",
  [("p_t","u64","in","packed embedding table"),("p_ids","u64","in","token ids"),("p_y","u64","out","embedding rows, f32"),("p_bpr","u32","in","blocks per row")],
  "y[token] = unpacked table row",
  "Looks up each token's row in the ternary embedding table and unpacks it to f32. Each thread decodes one byte (5 weights).")
k("hadamard", "norm.ptx", "launch", "20 / 42", "4,096 B", "x = block, y = token; block/2 threads",
  [("p_x","u64","in","input row"),("p_y","u64","out","transformed row"),("p_s","u64","in","±1 sign vector"),("p_width, p_block","u32","in","row width and transform block (1024)"),
   ("p_after","u32","in","apply signs before (0) or after (1) the transform"),("p_norm","f32","in","scale factor")],
  "y = H(s·x) or s·H(x)",
  "Fast Walsh–Hadamard transform of each 1024-element block, done in shared memory in 10 butterfly stages with a barrier between stages. The weights are stored pre-rotated, so activations must be rotated the same way before each ternary product.")
k("norm_hadamard", "norm.ptx", "launch", "26 / 42", "4,224 B", "x = block, y = token",
  [("p_x","u64","in","residual stream row"),("p_yn","u64","out","normalised row (optional)"),("p_y","u64","out","normalised and rotated row"),("p_w","u64","in","norm weights"),
   ("p_s","u64","in","sign vector"),("p_width, p_block","u32","in","sizes"),("p_eps, p_norm","f32","in","norm epsilon, transform scale")],
  "y = H(s · rmsnorm(x))",
  "RMS layer norm fused with the Hadamard rotation: one launch instead of two. Warp shuffles sum the squares; the transform runs in shared memory.")
k("gated_fold", "norm.ptx", "launch", "32 / 42", "4,224 B", "x = block, y = token; block/2 threads",
  [("p_x","u64","in","values to transform"),("p_g","u64","in","gate values (optional)"),("p_y","u64","out","result"),("p_s","u64","in","sign vector"),
   ("p_nw","u64","in","per-head norm weights (optional)"),("p_width, p_block","u32","in","sizes"),("p_hd, p_nk, p_rep","u32","in","head size and regroup pattern"),("p_norm, p_eps","f32","in","scale, epsilon")],
  "y = H(s · silu(gate) · norm(x))",
  "Everything between one matrix product and the next, in one launch: optional per-head RMS norm, SiLU gate, head reordering, sign flip and Hadamard rotation.")
k("group_norm", "norm.ptx", "launch", "20 / 42", "128 B", "one block per group",
  [("p_x","u64","in","input"),("p_y","u64","out","output"),("p_w","u64","in","weights (optional)"),("p_dim, p_xs","u32","in","group width, input stride"),
   ("p_l2","u32","in","0 = RMS norm, 1 = L2 norm"),("p_eps","f32","in","epsilon")],
  "y = x / norm(x) · w",
  "Normalises each attention head's query or key vector. Threads sum squares, warps combine by shuffle, warp totals meet in shared memory.")
k("norm_hadamard_b", "glue_b.ptx", "cmpb", "84 / 96", "33,824 B", "one block per token; one warp per 1,024-wide block",
  [("p_x","u64","in","residual stream row"),("p_yn","u64","out","normalised row (optional)"),("p_y","u64","out","normalised and rotated row"),("p_w, p_s","u64","in","norm weights, sign vector"),
   ("p_width","u32","in","row width (up to 8,192)"),("p_eps, p_norm","f32","in","norm epsilon, transform scale")],
  "y = H(s · rmsnorm(x))",
  "<code>norm_hadamard</code> for batches of 16 tokens or more. A warp holds a whole 1,024-value block in its registers (32 threads × 32 registers) and runs the transform there: five butterfly stages, a transpose through shared memory, five more stages, transpose back. No barrier per stage, and every value is loaded from VRAM once.")
k("gated_fold_b", "glue_b.ptx", "cmpb", "84 / 96", "16,896 B", "4 warps per block; one warp per 1,024-wide block",
  [("p_x, p_gate","u64","in","values, gate values (optional)"),("p_y","u64","out","result"),("p_s, p_nw","u64","in","sign vector, per-head norm weights"),
   ("p_ntok, p_width","u32","in","tokens, row width"),("p_hd, p_nk, p_rep","u32","in","head size and regroup pattern"),("p_norm, p_eps","f32","in","scale, epsilon")],
  "y = H(s · silu(gate) · norm(x))",
  "<code>gated_fold</code> with the transform in registers, for batches. Used after the recurrent memory update, where there is a per-head norm. The feed-forward's plain gate-and-rotate keeps the original kernel: there this form measured slower.")
kg("Dense products and the recurrent layers")
k("linear_dense", "misc.ptx", "mem", "18 / 42", "128 B", "x = row, y = token",
  [("p_w","u64","in","dense weights (f32, f16 or bf16)"),("p_x","u64","in","input"),("p_y","u64","out","output"),("p_rows, p_cols","u32","in","shape"),("p_kind","u32","in","weight format")],
  "y[row] = Σ W[row][c] · x[c]",
  "Ordinary dense matrix–vector product for the few non-ternary weights (the recurrent layers' alpha and beta gates, stored as bf16).")
k("linear_dense_b", "misc.ptx", "mem", "40 / 42", "1,024 B", "x = row, y = group of 8 tokens",
  [("p_w, p_x, p_y","u64","in/out","as linear_dense"),("p_rows, p_cols, p_kind","u32","in","as linear_dense"),("p_ntok","u32","in","tokens in the batch")],
  "same, for a batch",
  "Batched version: each weight is loaded once and multiplied into 8 tokens' accumulators, so the weights are read n_tok/8 times instead of n_tok times.")
k("linear_dense_t", "glue_b.ptx", "mem", "47 / 64", "16,384 B", "x = 16 rows, y = 8 tokens; 512 threads",
  [("p_w, p_x, p_y","u64","in/out","as linear_dense"),("p_rows, p_cols, p_kind","u32","in","as linear_dense"),("p_ntok","u32","in","tokens in the batch")],
  "same, for a batch",
  "Batches of 16 tokens or more. A block is 16 rows (one per warp) × 8 tokens. The activations for its 8 tokens are copied into shared memory once per 512 columns; each warp then walks its weight row 32 columns at a time, neighbouring threads reading neighbouring weights, with all 8 tokens' sums in registers.")
k("conv_silu", "misc.ptx", "launch", "28 / 42", "0", "one thread per channel",
  [("p_x","u64","in","new inputs"),("p_state","u64","in/out","last 3–4 inputs per channel (carried between calls)"),("p_kernel","u64","in","4 filter taps per channel"),
   ("p_y","u64","out","result"),("p_ntok, p_ch, p_ks","u32","in","tokens, channels, taps")],
  "y = silu(conv1d(history ++ x))",
  "A 4-tap causal convolution over time for each of 10,240 channels, then SiLU. Each thread walks its channel's tokens in order and updates the saved history.")
k("conv_silu_b", "glue_b.ptx", "mem", "48 / 64", "0", "x = 128 channels, y = group of 16 tokens; 128 threads",
  [("p_x, p_state, p_kernel","u64","in","new inputs, saved history, filter taps"),("p_y","u64","out","result"),("p_ntok, p_ch, p_ks","u32","in","tokens, channels, taps")],
  "y = silu(conv1d(history ++ x))",
  "<code>conv_silu</code> for batches: one thread per (channel, 16 tokens), instead of one thread per channel making 2,048 dependent loads at 256 tokens. It issues all its loads together, then computes. It does not update the saved history, because other threads are still reading it.")
k("conv_carry", "glue_b.ptx", "launch", "26 / 42", "0", "one thread per channel",
  [("p_x","u64","in","the batch's inputs"),("p_state","u64","in/out","saved history"),("p_ntok, p_ch, p_ks","u32","in","sizes")],
  "state = last 3 inputs per channel",
  "Runs after <code>conv_silu_b</code> to save the history the next batch will need.")
k("conv_silu_spec", "spec.ptx", "launch", "30 / 42", "0", "one thread per channel",
  [("p_x, p_state, p_kernel, p_y","u64","in/out","as conv_silu"),("p_ntok, p_ch, p_ks","u32","in","as conv_silu"),
   ("p_pre","u64","in","optional extra input row to process first (an accepted draft being replayed)"),("p_nkeep","u32","in","how many of the tokens to save into the history")],
  "y for every token; history advanced by p_nkeep tokens only",
  "The decode version when a draft is in play. The drafted token gets its output, but the saved history stops before it, so throwing the draft away needs no undo.")
k("gdn_delta", "gdn.ptx", "cmpb", "48 / 64", "66 KiB (dynamic)", "one block per value head (48); 128 threads",
  [("p_qkv","u64","in","query, key, value vectors per token"),("p_alpha, p_beta","u64","in","per-head gates"),("p_dt, p_a","u64","in","per-head constants"),
   ("p_state","u64","in/out","128×128 memory matrix per head"),("p_out","u64","out","layer output"),("p_ntok, p_hk, p_hv, p_s","u32","in","tokens, key heads, value heads, head size"),("p_eps, p_oscale","f32","in","epsilon, output scale")],
  "out[token][head], updated state",
  "The recurrent layer's memory update. Each head's 128×128 state is copied into shared memory once, every token is processed there in two sweeps (read out, then decay and write in), and the state is written back once. Tokens must be processed strictly in order, so this kernel cannot be parallelised across tokens.")
k("gdn_delta_spec", "spec.ptx", "cmpb", "48 / 64", "66 KiB (dynamic)", "one block per value head (48); 128 threads",
  [("…","","","the arguments of gdn_delta, plus:"),("p_pre_alpha, p_pre_beta","u64","in","gates of a replayed token to run first, or 0"),("p_gstride","u32","in","spacing of the gate rows"),
   ("p_spec","u32","in","1 = the last token reads the memory but does not update it")],
  "out for every token; state as it was before the speculative token",
  "<code>gdn_delta</code> for draft-and-verify decoding, same arithmetic in the same order. The drafted token computes its output from the memory but is not written into it. If the draft is accepted, the next pass replays it as its first token.")
k("gdn_prep", "gdn_rows.ptx", "launch", "28 / 42", "0", "one warp per (token, query/key head)",
  [("p_qkv","u64","in","query, key, value vectors per token"),("p_alpha, p_beta, p_dt, p_a","u64","in","gates and per-head constants"),
   ("p_kq","u64","out","normalised key and query per (token, head)"),("p_sc","u64","out","three scalars per (token, value head): decay, beta, key·query"),
   ("p_ntok, p_hk, p_hv","u32","in","tokens, key heads, value heads"),("p_eps","f32","in","epsilon")],
  "normalised k and q, and the per-token scalars",
  "Does once per token what every state row would otherwise repeat: normalise the query and key, and compute the gates.")
k("gdn_rows", "gdn_rows.ptx", "serial", "56 / 85", "20,736 B", "one block per 32 state rows (192 blocks); 256 threads",
  [("p_kq, p_sc","u64","in","from gdn_prep"),("p_qkv","u64","in","for each row's own value"),("p_state","u64","in/out","128×128 memory matrix per head"),("p_out","u64","out","layer output"),
   ("p_ntok, p_hk, p_hv","u32","in","sizes"),("p_oscale","f32","in","output scale")],
  "out[token][head][row], updated state",
  "The recurrent memory update for batches of 8 tokens or more. The rows of a head's memory matrix never talk to each other, so each row is its own chain over the tokens. A row's 128 values stay in registers for the whole call (8 threads × 16 values); per token it needs the shared key and query from shared memory, then 64 fused multiply-adds. All 6,144 rows run at once. Within a row the tokens are still strictly one after another.")
kg("Attention")
k("attention_g", "attn.ptx", "mixed", "42 / 42", "14,624 B", "x = KV head × key split, y = query token; 256 threads",
  [("p_q","u64","in","queries, f32"),("p_kc, p_vc","u64","in","key and value caches, f16"),("p_part","u64","out","partial results per split"),
   ("p_ntok, p_nkv","u32","in","new tokens, total cached tokens"),("p_nhead, p_nheadkv, p_hd","u32","in","24 query heads, 4 KV heads, head size 256"),
   ("p_scale","f32","in","1/√256"),("p_nsplit, p_klen","u32","in","how the key range is divided across blocks")],
  "part = { max, weight sum, weighted V sum }",
  "Causal attention with a running softmax, 8 keys at a time. One thread block serves all 6 query heads that share a KV head, so each key and value row is loaded once instead of six times. The key range is split across blocks so even one decode token keeps the whole GPU busy.")
k("attention", "attn.ptx", "mixed", "40 / 42", "1,056 B", "x = head × key split, y = query token",
  [("…","","","same arguments as attention_g")],
  "as attention_g",
  "The simpler one-block-per-head version. Kept as a fallback and as a cross-check for tests.")
k("attn_merge", "attn.ptx", "launch", "38 / 42", "0", "x = head, y = token",
  [("p_part","u64","in","partial results"),("p_out","u64","out","attention output"),("p_nhead, p_hd, p_nsplit","u32","in","sizes")],
  "out = merged softmax result",
  "Combines the key splits into the final attention output by rescaling each split to the common maximum.")
k("attention_g2", "attn2.ptx", "mixed", "75 / 85", "29,760 B", "x = KV head × key split; 256 threads",
  [("…","","","same arguments as attention_g; p_ntok is 1 or 2")],
  "as attention_g, for one or two queries",
  "The decode-pass version. With a draft in play there are two query tokens, and every K and V row is loaded once for both. Each token's result is bit-identical to <code>attention_g</code> run on it alone. It also pads its shared-memory rows to 33 words so that 32 threads reading 32 different rows hit 32 different memory banks instead of queueing on one.")
k("attn_mma", "attn_mma.ptx", "cmpb", "168 / 255", "99,856 B (dynamic)", "x = tile of query rows, y = KV head; up to 6 compute warps + 4 copier warps, one block per core",
  [("p_q","u64","in","queries, f32"),("p_kc, p_vc","u64","in","key and value caches, f16"),("p_out","u64","out","attention output"),
   ("p_ntok, p_nkv","u32","in","new tokens, total cached tokens"),("p_nhead, p_nheadkv","u32","in","24 query heads, 4 KV heads"),("p_scale","f32","in","1/√256")],
  "out = softmax(q·K) · V, finished (no merge launch)",
  "Attention for batches of 16 tokens or more, on the tensor cores, flash-attention style: scores, softmax and weighted sums never leave the core. A compute warp owns 16 query rows. Four copier warps stream 16 keys and values at a time from VRAM into a ring in shared memory, pre-arranged in tensor-core order. Per block: 32 <code>mma</code> for the scores, a running softmax in registers, 32 <code>mma</code> for the weighted value sums into 128 f32 accumulators per thread. Queries and softmax weights are rounded to half precision; sums are f32.")
k("rope", "elem.ptx", "launch", "14 / 42", "0", "one thread per rotated pair",
  [("p_x","u64","in/out","query or key vectors"),("p_cs","u64","in","precomputed cos/sin table"),("p_ntok, p_nhead, p_hd, p_nrot","u32","in","sizes")],
  "x rotated in place",
  "Rotary position encoding: rotates pairs of elements by an angle that depends on the token position.")
k("store_f16", "elem.ptx", "launch", "8 / 42", "0", "one thread per element",
  [("p_x","u64","in","f32 values"),("p_y","u64","out","f16 destination"),("p_n","u32","in","count")],
  "dst = f16(x)", "Appends the new K and V rows to the cache in half precision.")
k("sigmoid_mul", "elem.ptx", "launch", "16 / 42", "0", "one thread per element",
  [("p_g, p_x","u64","in","gate, values"),("p_y","u64","out","result"),("p_n, p_dim, p_gs","u32","in","sizes")],
  "y = x · sigmoid(gate)", "Applies this model's per-head output gate to the attention result.")
kg("Small element-wise steps")
k("silu_mul", "elem.ptx", "launch", "18 / 42", "0", "one thread per element",
  [("p_g, p_x","u64","in","gate, values"),("p_y","u64","out","result"),("p_n","u32","in","count")],
  "y = silu(gate) · x", "The feed-forward activation. Used only on the unfused (trace) path; normally done inside gated_fold.")
k("add_f32", "elem.ptx", "launch", "12 / 42", "0", "one thread per element",
  [("p_a, p_b","u64","in","inputs"),("p_y","u64","out","sum"),("p_n","u32","in","count")],
  "y = a + b", "Residual add for batches (decode folds it into ptq_reduce).")
k("regroup_heads", "elem.ptx", "launch", "13 / 42", "0", "one thread per element",
  [("p_x","u64","in","input"),("p_y","u64","out","reordered"),("p_ntok, p_hd, p_nk, p_rep","u32","in","sizes")],
  "y = heads reordered", "Reorders heads to match how a weight matrix was stored. Trace path only.")
kg("Draft head and token selection", "The model file ships a small extra block that guesses the following token. Its big matrices are 6-bit, not ternary, so they need their own product kernel.")
k("q6_matvec1 / q6_matvec2 / q6_matvec8", "q6.ptx", "mem", "41, 40, 64 / 51, 51, 85", "2 KB per column (dynamic)", "x = column chunk, y = run of 32-row chunks; 256 threads",
  [("p_w","u64","in","6-bit weights, repacked at load so each warp reads whole 128-byte lines"),("p_x","u64","in","activations, 1, 2 or 8 columns"),("p_part","u64","out","partial sums"),
   ("p_rows, p_nb, p_nrc","u32","in","rows, 256-column blocks, 32-row chunks"),("p_kc","u32","in","column blocks per thread block"),("p_xstride, p_pstride","u64","in","byte distance between columns")],
  "part[column][chunk][row]",
  "Dense product for the draft head's six 6-bit matrices. A thread owns one row; it pulls 6-bit signed weights out of packed words with <code>bfe</code>, multiplies by the activations (read from shared memory, where all threads read the same address) and applies a group scale and a block scale. One column for drafting, eight for prefill. Partial sums are added by <code>ptq_reduce</code>.")
k("argmax_part / argmax_final", "q6.ptx", "launch", "16 / 42", "512 B", "one block per 8,192 scores; 256 threads",
  [("p_x","u64","in","scores"),("p_n","u32","in","count"),("p_part","u64","in/out","best (value, index) per block"),("p_out","u64","out","{ index, value } of the overall best")],
  "index and value of the largest score",
  "Finds the top score on the GPU in two launches, ties going to the lowest index. The draft is this index, so only 4 bytes travel to the CPU instead of 1 MB of scores.")
k("select_ge", "q6.ptx", "launch", "18 / 42", "0", "32 scores per thread; 256 threads",
  [("p_x","u64","in","scores"),("p_n","u32","in","count"),("p_top","u64","in","the record argmax_final wrote"),("p_delta","f32","in","margin below the top score"),
   ("p_out","u64","out","count, then { index, value } entries"),("p_cap","u32","in","list capacity")],
  "every score within delta of the best, as a short list",
  "Gives the sampler its candidates without copying the whole vocabulary. Threads claim list slots with an atomic add. The CPU adjusts the margin from call to call so the list holds a few times as many entries as the sampler needs.")
kg("Measurement only")
k("bench_read", "bench.ptx", "mem", "36 / 42", "0", "one thread per record group",
  [("p_p","u64","in","buffer"),("p_n","u32","in","records"),("p_out","u64","out","one word per thread"),("p_rpt","u32","in","records per thread")],
  "xor of what was read", "Not used for inference. Reads 28-byte records as fast as possible to measure the card's real memory ceiling (673 GB/s). The same file holds further probes, not carded here, that time the tensor-core instruction forms (f16, 8-bit, 4-bit) and the cost of individual instructions; their results are quoted in the kernels' design comments.")

# ---------------------------------------------------------------- flows
# step: (title, kernels, regs, mems[list], bound, bytes, text)
MV2 = "ptq_matvec2 → ptq_reduce_n"
S4 = "act_s4_p4 → ptq_s4_p4"
REC_DEC = [
 ("Normalise and rotate both tokens' states", "norm_hadamard", "26", ["VRAM r 40 KB","SHARED 4 KB","VRAM w"], "launch", "", "RMS norm of each 5,120-wide state, then the Hadamard rotation the stored weights expect."),
 ("Project to query, key, value and gate", MV2, "64 → 18", ["VRAM r 18.4 MB, once for both","SHARED 63 KB pair tables","VRAM w"], "mem", "18.4 MB", "16,384 × 5,120 ternary matrix. Each table entry holds one sum per token, so the weights are read once for two tokens. Threads wait on weight loads; the table build is slotted into that wait."),
 ("Alpha and beta gates", "linear_dense", "18", ["VRAM r 1.0 MB per token","VRAM w"], "mem", "2.0 MB", "96 rows of bf16 weights."),
 ("Short convolution over time", "conv_silu_spec", "30", ["VRAM r/w 0.3 MB"], "launch", "", "The draft gets its output, but the saved history stops before it."),
 ("Update the recurrent memory", "gdn_delta_spec", "48", ["VRAM r 3.1 MB","SHARED 66 KB","VRAM w 3.1 MB"], "mixed", "6.3 MB", "Up to three tokens in order: last pass's accepted draft (replayed), the committed token, then the new draft, which reads the memory but is not written into it. That is why a wrong guess costs nothing to undo."),
 ("Norm, gate, rotate", "gated_fold", "32", ["VRAM r","SHARED 4 KB","VRAM w"], "launch", "", "Three small steps fused into one launch."),
 ("Project back and add to the state", MV2, "64 → 18", ["VRAM r 6.9 MB, once for both","SHARED 63 KB","VRAM w"], "mem", "6.9 MB", "5,120 × 6,144. The residual add happens inside the reduce kernel."),
]
ATT_DEC = [
 ("Normalise and rotate", "norm_hadamard", "26", ["VRAM r 40 KB","SHARED 4 KB","VRAM w"], "launch", "", ""),
 ("Project to query, key, value", MV2, "64 → 18", ["VRAM r 16.1 MB, once for both","SHARED 63 KB","VRAM w"], "mem", "16.1 MB", "14,336 × 5,120, one launch feeding three outputs."),
 ("Normalise heads, apply position rotation", "group_norm ×2, rope ×2", "20, 14", ["VRAM r/w small"], "launch", "", "Four tiny launches."),
 ("Append K and V to the cache", "store_f16 ×2", "8", ["VRAM w 8 KB"], "launch", "", "Half precision. A rejected draft's rows are simply overwritten by the next token."),
 ("Attend over every cached token", "attention_g2 → attn_merge", "75 → 38", ["VRAM r 4 KB × context, once for both","SHARED 30 KB","VRAM w"], "mixed", "33.5 MB at 8K context", "Both queries share every K and V load. Negligible when the context is short; at 8,192 tokens it is 33.5 MB per layer and the kernel is waiting on memory."),
 ("Gate, rotate", "sigmoid_mul, hadamard", "16, 20", ["VRAM r/w small","SHARED 4 KB"], "launch", "", ""),
 ("Project back and add to the state", MV2, "64 → 18", ["VRAM r 6.9 MB, once for both","SHARED 63 KB","VRAM w"], "mem", "6.9 MB", ""),
]
FFN_DEC = [
 ("Normalise and rotate", "norm_hadamard", "26", ["VRAM r 40 KB","SHARED 4 KB","VRAM w"], "launch", "", ""),
 ("Expand: gate and up projections", MV2, "64 → 18", ["VRAM r 39.0 MB, once for both","SHARED 63 KB","VRAM w"], "mem", "39.0 MB", "34,816 × 5,120: the largest matrix in each layer."),
 ("Activation and rotate", "gated_fold", "32", ["VRAM r 279 KB","SHARED 4 KB","VRAM w"], "launch", "", "silu(gate) × up, then rotate."),
 ("Contract and add to the state", MV2, "64 → 18", ["VRAM r 19.5 MB, once for both","SHARED 63 KB","VRAM w"], "mem", "19.5 MB", "5,120 × 17,408."),
]
REC_PRE = [
 ("Normalise and rotate, all tokens", "norm_hadamard_b", "84", ["VRAM r/w","REG 1,024-value block per warp","SHARED 34 KB"], "cmpb", "", "The transform runs in registers with no barriers; shared memory is used only to transpose."),
 ("Project to query, key, value and gate", S4, "25 → 78", ["VRAM r 18.4 MB × 4 passes","SHARED 53 KB ring","REG 32 accumulators","VRAM w"], "cmpb", "", "Activations become 16-bit integers in four 4-bit slices. Copier warps stream weights and slices into shared memory; compute warps never touch VRAM inside the loop and run exact integer multiplies on the tensor cores. Weights are streamed once per 64-token tile."),
 ("Alpha and beta gates", "linear_dense_t ×2", "47", ["VRAM r 1.0 MB × 32 passes","SHARED 16 KB","VRAM w"], "mem", "", "8 tokens share each weight load; activations are staged in shared memory."),
 ("Short convolution over time", "conv_silu_b → conv_carry", "48 → 26", ["VRAM r/w","REG 23 inputs, 8 taps"], "mem", "", "One thread per (channel, 16 tokens), all its loads issued together."),
 ("Update the recurrent memory", "gdn_prep → gdn_rows", "28 → 56", ["VRAM r 3.1 MB once","REG one state row per 8 threads","SHARED 21 KB","VRAM w once"], "serial", "", "Each of the 6,144 memory rows is its own chain over the tokens, so 192 blocks work at once with the rows held in registers. Inside a row the tokens are still strictly one after another."),
 ("Norm, gate, rotate", "gated_fold_b", "84", ["VRAM r/w","REG block per warp","SHARED 17 KB"], "cmpb", "", ""),
 ("Project back, add to the state", S4, "25 → 78", ["VRAM r 6.9 MB × 4","SHARED 53 KB ring","VRAM w"], "cmpb", "", "The residual is added at the kernel's final store: no separate add launch."),
]
ATT_PRE = [
 ("Normalise and rotate, all tokens", "norm_hadamard_b", "84", ["VRAM r/w","REG block per warp","SHARED 34 KB"], "cmpb", "", ""),
 ("Project to query, key, value", S4, "25 → 78", ["VRAM r 16.1 MB × 4","SHARED 53 KB ring","VRAM w"], "cmpb", "", ""),
 ("Normalise heads, position rotation, append to cache", "group_norm ×2, rope ×2, store_f16 ×2", "20, 14, 8", ["VRAM r/w"], "launch", "", ""),
 ("Every new token attends over everything before it", "attn_mma", "168", ["VRAM r K,V × context, once per 96 query rows","SHARED 98 KB queries + ring","REG 128 accumulators","VRAM w"], "cmpb", "", "Work still grows with tokens × context, but scores, softmax and weighted sums now run on the tensor cores and stay inside the core, with copier warps feeding keys and values. Measured prefill is now nearly flat with depth: 1,262 tok/s at 2K, 1,241 at 8K."),
 ("Gate, rotate", "sigmoid_mul, hadamard", "16, 20", ["VRAM r/w","SHARED 4 KB"], "launch", "", ""),
 ("Project back, add to the state", S4, "25 → 78", ["VRAM r 6.9 MB × 4","SHARED 53 KB ring","VRAM w"], "cmpb", "", ""),
]
FFN_PRE = [
 ("Normalise and rotate", "norm_hadamard_b", "84", ["VRAM r/w","REG block per warp","SHARED 34 KB"], "cmpb", "", ""),
 ("Expand: gate and up projections", S4, "25 → 78", ["VRAM r 39.0 MB × 4","SHARED 53 KB ring","REG 32 accumulators","VRAM w"], "cmpb", "", "The single largest cost in prefill."),
 ("Activation and rotate", "gated_fold", "32", ["VRAM r/w 53 MB","SHARED 4 KB"], "mem", "", "The original kernel is kept here: this step streams 53 MB through VRAM either way, and the in-register version measured slower."),
 ("Contract, add to the state", S4, "25 → 78", ["VRAM r 19.5 MB × 4","SHARED 53 KB ring","VRAM w"], "cmpb", "", ""),
]

BOUND = {"mem": ("Waiting on memory", "b-mem"), "cmpb": ("Compute-bound", "b-cmp"), "launch": ("Launch overhead", "b-launch"),
         "mixed": ("Depends on context depth", "b-mixed"), "serial": ("Serial chain", "b-serial"), "host": ("Host I/O", "b-host")}

def chip(m):
    cls = "c-vram" if m.startswith("VRAM") else "c-shared" if m.startswith("SHARED") else "c-reg" if m.startswith("REG") else "c-host"
    return f'<span class="chip {cls}">{E(m)}</span>'

def step(n, s):
    title, kern, regs, mems, bound, by, text = s
    bl, bc = BOUND[bound]
    return f'''<li class="step {bc}">
<div class="s-n">{n}</div>
<div class="s-main"><div class="s-title">{E(title)}</div><code class="s-k">{E(kern)}</code>{f'<p>{E(text)}</p>' if text else ''}</div>
<div class="s-reg"><span class="lbl">regs / thread</span><b>{E(regs)}</b></div>
<div class="s-mem">{''.join(chip(m) for m in mems)}</div>
<div class="s-bound"><span class="tag">{E(bl)}</span>{f'<span class="by">{E(by)}</span>' if by else ''}</div>
</li>'''

def group(label, note, steps, start):
    out = [f'<section class="loop"><header><span class="rep">{E(label)}</span><span class="note">{E(note)}</span></header><ol class="steps">']
    for i, s in enumerate(steps):
        out.append(step(start + i, s))
    out.append('</ol></section>')
    return "\n".join(out)

def single(n, s):
    return f'<ol class="steps solo">{step(n, s)}</ol>'

def flow(mode):
    if mode == "dec":
        parts = [
            single(1, ("Guess the following token with the draft head", "q6_matvec1 ×6, linear_dense ×2, attention_g2, ptq_matvec, argmax_part → argmax_final", "41, 18, 75, 40, 16", ["HOST → VRAM 20 KB embedding","VRAM r 0.64 GB","VRAM → HOST 4 B"], "mem", "0.64 GB", "The CPU has just chosen token T. One extra block with 6-bit weights takes T's embedding and the trunk's last hidden state and scores the vocabulary through the same 278 MB output matrix. The GPU picks the best score itself, so only the 4-byte guess D crosses to the CPU.")),
            single(2, ("Look up the embeddings of T and D", "embed_ptq1_0 → hadamard", "24 → 20", ["HOST → VRAM 8 B","VRAM r 2.2 KB","SHARED 4 KB","VRAM w 40 KB"], "launch", "", "From here to step 14, every launch carries two tokens: T, which is certain, and D, which is a guess.")),
            '<div class="split"><div>',
            group("× 48 recurrent layers", "both tokens in every launch", REC_DEC, 3),
            '</div><div class="or">or</div><div>',
            group("× 16 attention layers (every 4th)", "both tokens in every launch", ATT_DEC, 3),
            '</div></div>',
            group("× 64, after either mixer: feed-forward", "both tokens in every launch", FFN_DEC, 10),
            single(14, ("Final norm and vocabulary projection, both tokens", "norm_hadamard → ptq_matvec2 → ptq_reduce_n", "26 → 64 → 18", ["VRAM r 278 MB, once for both","SHARED 63 KB","VRAM w 2 MB"], "mem", "278 MB", "248,320 × 5,120: one score per vocabulary entry, for the position after T and the position after D.")),
            single(15, ("Shortlist the scores after T on the GPU, send the list to the CPU", "argmax_part → argmax_final → select_ge", "16 → 16 → 18", ["VRAM r 1 MB","VRAM → HOST ≈ 1 KB"], "host", "", "Instead of copying 248,320 scores over PCIe, the GPU lists every score within a margin of the best and the CPU samples from that list. A sampler that needs every score gets the full 1 MB row instead.")),
            single(16, ("Check the guess", "Rust sampler", "—", ["HOST compare","VRAM → HOST ≈ 1 KB if accepted"], "host", "", "If the token sampled after T is D, the scores after D are already on the GPU: fetch their shortlist and sample again. Two tokens from one pass. If it is not D, the draft is dropped and nothing has to be undone. Either way, back to step 1 with the newest token. Measured acceptance: 73–83%.")),
        ]
    else:
        parts = [
            single(1, ("Look up up to 256 embeddings", "embed_ptq1_0 → hadamard", "24 → 20", ["HOST → VRAM 1 KB","VRAM r 287 KB","SHARED 4 KB","VRAM w 5 MB"], "launch", "", "The prompt is fed in chunks of 256 tokens.")),
            '<div class="split"><div>',
            group("× 48 recurrent layers", "per 256-token chunk", REC_PRE, 2),
            '</div><div class="or">or</div><div>',
            group("× 16 attention layers (every 4th)", "per 256-token chunk", ATT_PRE, 2),
            '</div></div>',
            group("× 64, after either mixer: feed-forward", "per 256-token chunk", FFN_PRE, 9),
            single(13, ("Draft head: record every prompt token in its own small cache", "q6_matvec8 ×2, linear_dense_t ×2, group_norm, rope, store_f16 ×2", "64, 47, 20, 14, 8", ["HOST → VRAM 5 MB embeddings","VRAM r 6-bit weights, 8 tokens per pass","VRAM w 4 KB per token"], "launch", "", "The draft head has its own attention layer, so it must see the prompt too. Only its key and value rows are computed here; the rest of the head runs at decode time. Measured cost before the prefill tuning: about 2% of prefill.")),
            single(14, ("Vocabulary projection, last token of the prompt only", "norm_hadamard → ptq_matvec → ptq_reduce", "26 → 40 → 17", ["VRAM r 278 MB","VRAM w 1 MB","VRAM → HOST shortlist or 1 MB"], "mem", "278 MB once", "Earlier tokens' scores are never needed, so this runs once per prompt, not once per token.")),
        ]
    return "\n".join(parts)

# ---------------------------------------------------------------- appendix
# (instr, what, on 3080, verdict, note)
APX = [
 ("dp4a / dp2a", "Dot product of four 8-bit (or two 16-bit) integer pairs, accumulated in 32 bits", "Yes", "alt", "The basis of the original server's ternary kernels: activations are quantised to 8 bits and multiplied by −1/0/+1 weights. Fast, but costs accuracy; our decode kernel keeps f32 exact with lookup tables instead."),
 ("mma.sync m16n8k32 with 8-bit inputs", "Tensor-core multiply of 8-bit integer tiles", "Yes", "alt", "Twice the columns per instruction of the f16 form. Timed by a benchmark probe; the 4-bit form the prefill kernel uses covers twice as many columns again, and a ternary weight fits in 4 bits."),
 ("mma.sync, other shapes (m8n8k4, m16n8k8) and wmma.load / wmma.mma / wmma.store", "Smaller or older tensor-core forms", "Yes", "no", "Superseded by m16n8k16 and m16n8k64 on this card; wmma forces a load pattern that stops us decoding trits straight into registers."),
 ("mma.sp", "Tensor-core multiply with structured 2:4 sparsity", "Yes", "no", "Needs weights pruned to exactly two non-zeros in every four. Ternary weights are not shaped that way."),
 ("cp.async, cp.async.commit_group, cp.async.wait_group", "Copy from VRAM to shared memory in the background", "Yes", "try", "Lets a block fetch the next tile while computing on the current one. The batched weight and attention kernels now do this job with dedicated copier warps; cp.async could replace those warps and has not been tried."),
 ("prefetch / prefetchu", "Hint to pull an address into cache", "Yes", "try", "Cheap to try in the decode kernel, where the next rows are known in advance. We currently get the same effect by issuing real loads early."),
 ("redux.sync", "Reduce an integer across a warp in one instruction (add, min, max, and, or, xor)", "Yes (integers)", "maybe", "Would replace five shuffle rounds, but our reductions are on floats."),
 ("vote.sync.all / .uni, match.sync, activemask", "Ask the warp “does every thread agree?”, or find threads holding the same value", "Yes", "maybe", "The “any” vote is now used in tensor-core attention. The other forms could support early exit, e.g. skip an all-zero block."),
 ("popc, clz, bfind, brev, bfi, bfe.u32", "Bit counting and bit-field insert / unsigned extract", "Yes", "try", "The signed extract is now used for 6-bit weights. The unsigned form could shorten the byte extraction in the table lookup (currently a shift and a mask). popc suits 1-bit weight formats."),
 ("prmt", "Rearrange the four bytes of a word", "Yes", "maybe", "Could replace shift/or pairs when spreading bytes into 16-bit lanes."),
 ("mul24 / mad24", "24-bit multiply, faster on some hardware", "Yes", "no", "No gain on Ampere for our index maths."),
 ("add.cc, addc, sub.cc, subc, madc", "Arithmetic with carry, for numbers wider than 64 bits", "Yes", "no", "Nothing here needs big integers."),
 ("rsqrt.approx", "Fast approximate 1/√x", "Yes", "maybe", "Would speed the norms slightly, but they must match the CPU reference, and they are not a bottleneck."),
 ("sin / cos (approx)", "Trigonometry", "Yes", "no", "Position-rotation angles are precomputed on the CPU into a table."),
 ("tanh.approx", "Fast tanh", "Check the PTX manual for sm_86", "no", "This model uses SiLU and sigmoid only."),
 ("abs, neg, copysign-style fabs/fneg", "Sign manipulation", "Yes", "maybe", "Ternary weights are sign flips, so neg with a select is an alternative to multiply; the table approach avoids both."),
 ("slct, set", "Older select / compare-to-value forms", "Yes", "no", "setp + selp do the same job more clearly."),
 ("atom (min, max, exch, cas, float add)", "Atomic update of memory shared by many threads", "Yes", "no", "Slow and order-dependent. Integer atom.add is used once, to hand out list slots. For sums we write partial results to separate slots and add them in a fixed order, which keeps results reproducible."),
 ("membar / fence", "Force memory writes to become visible in order", "Yes", "no", "Only needed with atomics or lock-free structures."),
 ("call, .func", "Call a subroutine", "Yes", "no", "Hot kernels are fully inlined and unrolled by the build-time macros; a call costs registers."),
 ("brx.idx", "Jump table", "Yes", "no", "No data-dependent multi-way branches in inference."),
 ("ld.const / .const data, ld.local / st.local", "Read-only constant tables; per-thread stack memory", "Yes", "maybe", "A constant table could hold the byte → trit decode. Local (stack) memory is what register spills use; the resource test fails the build if any kernel needs it."),
 ("tex, tld4, txq, suld, sust, suq", "Texture and surface sampling", "Yes", "no", "Graphics-style lookups with interpolation. Not relevant."),
 ("vadd, vsub, vabsdiff, vmin, vmax, vshl, vshr, vmad, vset", "Packed byte/short arithmetic within a word (“video” instructions)", "Yes", "maybe", "Operate on 4 bytes at once in a register. Could decode or compare 4 packed bytes per instruction, but they are legacy instructions that may be emulated; measure before relying on them."),
 ("exit, trap, brkpt, nop, pmevent", "Terminate, debugging and profiling markers", "Yes", "no", "Tooling only."),
 ("cp.async.bulk, mbarrier.*, tensormap.*, st.async, multimem.*, griddepcontrol, elect.sync, getctarank, mapa", "Bulk asynchronous copies, cluster-shared memory, multi-GPU memory", "No: need sm_90 (Hopper) or later", "na", "Worth knowing about for the “other GPUs” adapter: on newer cards these replace the manual staging in our batched kernels."),
 ("tcgen05.*", "Next-generation tensor-core interface", "No: sm_100 (Blackwell) and later", "na", "As above."),
 ("setmaxnreg", "Change the register budget of a warp at run time", "No: sm_90a", "na", "Not available here; on the 3080 the register count is fixed when the kernel is assembled."),
]
VERD = {"alt": ("Alternative design", "v-alt"), "try": ("Worth trying", "v-try"), "maybe": ("Minor or situational", "v-maybe"), "no": ("Not useful here", "v-no"), "na": ("Not on this card", "v-na")}

# ---------------------------------------------------------------- render
def instr_tables():
    out = []
    for gname, rows in INSTR:
        out.append(f'<h3>{E(gname)}</h3><div class="scroll"><table class="ins"><thead><tr><th>Instruction</th><th class="num">Uses</th><th>Kind</th><th>Inputs</th><th>Output</th><th>What it does</th></tr></thead><tbody>')
        for mn, uses, kind, inp, outp, what in rows:
            kl = {"cmp": ("Compute", "k-cmp"), "mem": ("Memory", "k-mem"), "sync": ("Sync", "k-sync")}[kind]
            out.append(f'<tr><td><code>{E(mn)}</code></td><td class="num">{uses}</td><td><span class="kind {kl[1]}">{kl[0]}</span></td><td>{E(inp)}</td><td>{E(outp)}</td><td>{what}</td></tr>')
        out.append('</tbody></table></div>')
    return "\n".join(out)

def kernel_cards():
    out = []
    opened = False
    for item in K:
        if len(item) == 2:
            if opened: out.append('</div>')
            out.append(f'<h3 class="kgrp">{E(item[0])}</h3>' + (f'<div class="prose"><p>{item[1]}</p></div>' if item[1] else '') + '<div class="kerns">')
            opened = True
            continue
        name, f, bound, regs, shared, grid, args, outp, what = item
        bl, bc = BOUND[bound]
        rows = "".join(f'<tr><td><code>{E(a)}</code></td><td>{E(t)}</td><td>{E(d)}</td><td>{E(x)}</td></tr>' for a, t, d, x in args)
        out.append(f'''<article class="kern {bc}" id="k-{re.sub('[^a-z0-9_]+', '-', name)}">
<header><h3><code>{name}</code></h3><span class="file">{f}</span><span class="tag">{E(bl)}</span></header>
<p>{what}</p>
<dl><div><dt>Output</dt><dd>{E(outp)}</dd></div><div><dt>Registers / thread</dt><dd>{regs}</dd></div><div><dt>Shared memory / block</dt><dd>{shared}</dd></div><div><dt>Launch shape</dt><dd>{E(grid)}</dd></div></dl>
<div class="scroll"><table class="args"><thead><tr><th>Argument</th><th>Type</th><th>Dir</th><th>Meaning</th></tr></thead><tbody>{rows}</tbody></table></div>
</article>''')
    if opened: out.append('</div>')
    return "\n".join(out)

def apx():
    out = ['<div class="scroll"><table class="ins apx"><thead><tr><th>Instruction</th><th>What it does</th><th>On the 3080?</th><th>For inference</th><th>Why</th></tr></thead><tbody>']
    for ins, what, on, v, note in APX:
        vl, vc = VERD[v]
        out.append(f'<tr><td><code>{E(ins)}</code></td><td>{E(what)}</td><td>{E(on)}</td><td><span class="verd {vc}">{vl}</span></td><td>{E(note)}</td></tr>')
    out.append('</tbody></table></div>')
    return "\n".join(out)

CSS = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css")).read()
BODY = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "body.html")).read()
page = BODY.replace("{{CSS}}", CSS).replace("{{INSTR}}", instr_tables()).replace("{{KERNELS}}", kernel_cards()) \
           .replace("{{FLOW_DEC}}", flow("dec")).replace("{{FLOW_PRE}}", flow("pre")).replace("{{APX}}", apx()).replace("{{NROWS}}", str(sum(len(r) for _, r in INSTR))).replace("{{NCARDS}}", str(sum(1 for i in K if len(i) != 2)))
HEAD = '<!doctype html>\n<html lang="en">\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
open(OUT, "w").write(HEAD + page)
print(OUT, len(page))
