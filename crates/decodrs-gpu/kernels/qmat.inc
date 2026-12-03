// Macros shared by the Q8_0 / NVFP4 kernels (qmat.ptx, q_mv.ptx, q_mma.ptx).

// Activation rounding: d = amax / ACT_QMAX per row and 32 columns, as an
// f32 literal. Must equal qmat::arith::ACT_QMAX (checked by a unit test).
#def ACT_QMAX_F32 0f42FE0000
// Device layout and arithmetic: src/qmat/mod.rs, src/qmat/arith.rs.

// The E2M1 table (twice the value) as four words for prmt: codes 0-7 in
// %tb0 | %tb1, codes 8-15 in %tb2 | %tb3. Declare the registers first.
#macro FP4_TABLE
    mov.b32 %tb0, 0x03020100;
    mov.b32 %tb1, 0x0C080604;
    mov.b32 %tb2, 0xFDFEFF00;
    mov.b32 %tb3, 0xF4F8FAFC;
#endmacro

// q = 8 nibbles (4 bytes of an NVFP4 sub-block, byte i: weight i low,
// weight i + 8 high) -> lo = int8 values of the 4 low nibbles (weights
// i..i+3), hi = the 4 high nibbles (weights i+8..i+11).
// sel, hs, a, b, c are scratch .b32.
#macro FP4_DEC lo, hi, q, sel, hs, a, b, c
    and.b32 $(sel), $(q), 0x77777777;
    and.b32 $(hs), $(q), 0x88888888;
    shr.u32 $(hs), $(hs), 1;
    or.b32 $(hs), $(hs), 0x32103210;
    prmt.b32 $(a), %tb0, %tb1, $(sel);
    prmt.b32 $(b), %tb2, %tb3, $(sel);
    prmt.b32 $(a), $(a), $(b), $(hs);
    shr.u32 $(sel), $(sel), 16;
    shr.u32 $(hs), $(hs), 16;
    prmt.b32 $(b), %tb0, %tb1, $(sel);
    prmt.b32 $(c), %tb2, %tb3, $(sel);
    prmt.b32 $(b), $(b), $(c), $(hs);
    prmt.b32 $(lo), $(a), $(b), 0x6420;
    prmt.b32 $(hi), $(a), $(b), 0x7531;
#endmacro

// f = ue4m3(x) * 0.5 exactly (x: a .b32 holding the byte in bits 0-7, other
// bits ignored): 0 and 0x7F are zero, bit 7 is ignored.
// t (.b32), fs (.f32) are scratch; pz, pe are predicates.
#macro UE4M3 f, x, t, fs, pz, pe
    and.b32 $(t), $(x), 0xFF;
    setp.eq.u32 $(pz), $(t), 0x7F;
    and.b32 $(t), $(x), 0x7F;
    shl.b32 $(t), $(t), 20;
    add.u32 $(t), $(t), 0x3B800000;
    mov.b32 $(f), $(t);
    and.b32 $(t), $(x), 0x78;
    setp.eq.u32 $(pe), $(t), 0;
    and.b32 $(t), $(x), 7;
    cvt.rn.f32.u32 $(fs), $(t);
    mul.rn.f32 $(fs), $(fs), 0f3A800000;
    selp.f32 $(f), $(fs), $(f), $(pe);
    selp.f32 $(f), 0f00000000, $(f), $(pz);
#endmacro

// I = sum of one NVFP4 sub-block (8 bytes: words w0, w1) times its 16 int8
// activations (words x0..x3, columns 0-3, 4-7, 8-11, 12-15), exact.
// lo, hi, sel, hs, a, b, c are scratch .b32.
#macro FP4_DOT I, w0, w1, x0, x1, x2, x3, lo, hi, sel, hs, a, b, c
    #FP4_DEC $(lo), $(hi), $(w0), $(sel), $(hs), $(a), $(b), $(c)
    dp4a.s32.s32 $(I), $(lo), $(x0), $(I);
    dp4a.s32.s32 $(I), $(hi), $(x2), $(I);
    #FP4_DEC $(lo), $(hi), $(w1), $(sel), $(hs), $(a), $(b), $(c)
    dp4a.s32.s32 $(I), $(lo), $(x1), $(I);
    dp4a.s32.s32 $(I), $(hi), $(x3), $(I);
#endmacro
