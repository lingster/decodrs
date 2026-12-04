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
