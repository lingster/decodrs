// Shared pieces of the Qwen3.8-Flash-Next glue kernels (kernels/q4g_*.ptx).
// Needs inkg_math.inc (BFLY_SUM, SIGMOID) before it.

// A0 .. A(NV-1) (.f32, one partial per thread) become their CTA totals on
// every thread, in a fixed order: the warp butterfly (BFLY_SUM), then the
// warps' sums in warp order from 0. RED: a .shared array of NV * 32 floats
// not used by another BSUM of the same kernel (no barrier after the reads).
// Every thread of the CTA must arrive (bar.sync). Registers: %lane, %warp,
// %nwarp, %bc, %ba, %bw (.b32), %bft (.f32), %bp (.pred).
#macro BSUM NV, A, RED
#rep bv 0 NV
    #BFLY_SUM $(A)$(bv), %bc, %bft
#endrep
    setp.eq.u32 %bp, %lane, 0;
    mov.u32 %ba, $(RED);
    shl.b32 %bc, %warp, 2;
    add.u32 %ba, %ba, %bc;
#rep bv 0 NV
    @%bp st.shared.f32 [%ba + $(bv * 128)], $(A)$(bv);
#endrep
    bar.sync 0;
#rep bv 0 NV
    mov.f32 $(A)$(bv), 0f00000000;
#endrep
    mov.u32 %ba, $(RED);
    mov.u32 %bw, 0;
Lbs_$(UID):
#rep bv 0 NV
    ld.shared.f32 %bft, [%ba + $(bv * 128)];
    add.rn.f32 $(A)$(bv), $(A)$(bv), %bft;
#endrep
    add.u32 %ba, %ba, 4;
    add.u32 %bw, %bw, 1;
    setp.lt.u32 %bp, %bw, %nwarp;
    @%bp bra Lbs_$(UID);
#endmacro

// f = 1 / sqrt(f / fn + eps)   (cpu_ink/math.rs rms_inplace: the mean
// rounded to f32, plus eps, sqrt, then 1 / that)
#macro RMS_SCALE f, fn, eps
    div.rn.f32 $(f), $(f), $(fn);
    add.rn.f32 $(f), $(f), $(eps);
    sqrt.rn.f32 $(f), $(f);
    rcp.rn.f32 $(f), $(f);
#endmacro

// dst = src / (1 + exp(-src)) (cpu_q4 silu; exp by ex2.approx as SIGMOID).
// e: .f32 scratch. dst may not be src.
#macro SILU dst, src, e
    mul.f32 $(e), $(src), $(f32 -1.4426950408889634);
    ex2.approx.f32 $(e), $(e);
    add.f32 $(e), $(e), $(f32 1.0);
    div.rn.f32 $(dst), $(src), $(e);
#endmacro

// The CTA geometry of a one-row-per-CTA kernel: %lane, %warp, %nwarp, and
// %i4 = 4 tid (the thread's first channel), %ok = %i4 < %n.
#macro ROW_GEOM
    mov.u32 %c, %tid.x;
    and.b32 %lane, %c, 31;
    shr.u32 %warp, %c, 5;
    shl.b32 %i4, %c, 2;
    mov.u32 %c, %ntid.x;
    shr.u32 %nwarp, %c, 5;
    setp.lt.u32 %ok, %i4, %n;
#endmacro


// bf16 pair word -> two f32 (low half first)
#macro BF2 lo, hi, wd, tmp
    shl.b32 $(tmp), $(wd), 16;
    mov.b32 $(lo), $(tmp);
    and.b32 $(tmp), $(wd), 0xffff0000;
    mov.b32 $(hi), $(tmp);
#endmacro

// ---- the two-part activation operand (P1, DECODRS_Q4_MIX_P1) ----
// FB (an f16x2 word holding f16(X0) low, f16(X1) high) becomes the low
// parts f16(X0 - f16(X0)), f16(X1 - f16(X1)) (the differences are exact in
// f32). Registers: %lh0, %lh1 (.b16), %lp0, %lp1 (.f32).
#macro LO2 FB, X0, X1
    mov.b32 {%lh0, %lh1}, $(FB);
    cvt.f32.f16 %lp0, %lh0;
    cvt.f32.f16 %lp1, %lh1;
    sub.rn.f32 %lp0, $(X0), %lp0;
    sub.rn.f32 %lp1, $(X1), %lp1;
    cvt.rn.f16x2.f32 $(FB), %lp1, %lp0;
#endmacro

// One chunk's mma of 8 rows from f32 activations X0..X3 (k slots 2 tig,
// 2 tig + 1, 2 tig + 8, 2 tig + 9) into accumulators A$(J) .. A$(J + 3):
// the operand rounded to f16; with P1 then its low part's mma into the
// same accumulators (high step first). Uses %fa0..3 (A), %fb0, %fb1.
#macro TC_MMA_X A, J, X0, X1, X2, X3
    cvt.rn.f16x2.f32 %fb0, $(X1), $(X0);
    cvt.rn.f16x2.f32 %fb1, $(X3), $(X2);
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$(A)$(J), $(A)$(J+1), $(A)$(J+2), $(A)$(J+3)}, {%fa0, %fa1, %fa2, %fa3}, {%fb0, %fb1}, {$(A)$(J), $(A)$(J+1), $(A)$(J+2), $(A)$(J+3)};
#if P1
    #LO2 %fb0, $(X0), $(X1)
    #LO2 %fb1, $(X2), $(X3)
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$(A)$(J), $(A)$(J+1), $(A)$(J+2), $(A)$(J+3)}, {%fa0, %fa1, %fa2, %fa3}, {%fb0, %fb1}, {$(A)$(J), $(A)$(J+1), $(A)$(J+2), $(A)$(J+3)};
#endif
#endmacro
