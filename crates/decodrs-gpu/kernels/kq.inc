// The code-plane decode (Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q4_0, Q5_0,
// IQ4_NL; cell layout in src/qmat/kquant.rs): per lane LO low planes and HI
// high planes of 16 bytes, 8 bytes of sub-scales (and mins) or (DSEC = 0)
// four f16 unit scales, then (DSEC) 4 bytes of d / dmin. A format is (LO,
// HI, UNIT, MIN, BIAS, TABLE, DSEC): code = lo | hi << LO, minus BIAS per
// byte, or IQ4_VALUES[lo] (TABLE); weight = code * (d * sc) [- dmin * m].

// the IQ4_NL / IQ4_XS values as four prmt words (codes 0-7 in %tb0 | %tb1,
// 8-15 in %tb2 | %tb3), for FP4_DEC
#macro IQ4_TABLE
    mov.b32 %tb0, 0xBFAD9881;
    mov.b32 %tb1, 0xF6EADDCF;
    mov.b32 %tb2, 0x26190D01;
    mov.b32 %tb3, 0x71594535;
#endmacro

// %w$(n) = the int8 codes of columns 4n..4n+3 of the group, from the raw
// low words %c (LO = 4: word n / 2, nibble half n % 2; LO = 2: word n / 4,
// crumb n % 4) and high words %hw (HI = 1: word n / 8, bit n % 8; HI = 2:
// word n / 4, crumb n % 4). Scratch %t, %u.
#macro KQ_WORD n, LO, HI, BIAS
#if LO == 4
    shr.u32 %t, %c$(n / 2), $(4 * (n % 2));
    and.b32 %t, %t, 0x0F0F0F0F;
#else
    shr.u32 %t, %c$(n / 4), $(2 * (n % 4));
    and.b32 %t, %t, 0x03030303;
#endif
#if HI == 1
    shr.u32 %u, %hw$(n / 8), $(n % 8);
    and.b32 %u, %u, 0x01010101;
    shl.b32 %u, %u, $(LO);
    or.b32 %t, %t, %u;
#endif
#if HI == 2
    shr.u32 %u, %hw$(n / 4), $(2 * (n % 4));
    and.b32 %u, %u, 0x03030303;
    shl.b32 %u, %u, $(LO);
    or.b32 %t, %t, %u;
#endif
#if BIAS
    // per-byte code - BIAS without borrows between bytes
    or.b32 %t, %t, 0x80808080;
    sub.u32 %t, %t, $(BIAS * 0x01010101);
    xor.b32 %w$(n), %t, 0x80808080;
#else
    mov.b32 %w$(n), %t;
#endif
#endmacro

// unit scales %ws (d * sc) and, MIN, offsets %wo (-(dmin * m)) from the
// meta words %m0, %m1 and the d word %dd. Scratch %t, %h0, %h1, %kd, %kdm.
#macro KQ_SCALES UNIT, MIN, DSEC
#if DSEC
    mov.b32 {%h0, %h1}, %dd;
    cvt.f32.f16 %kd, %h0;
#else
    // the 32-weight formats: the four blocks' d as f16 in the meta words
#rep u 0 4
    mov.b32 {%h0, %h1}, %m$(u / 2);
    cvt.f32.f16 %ws$(u), %h$(u % 2);
#endrep
#endif
#if DSEC
#if UNIT == 16
#rep u 0 8
    bfe.s32 %t, %m$(u / 4), $(8 * (u % 4)), 8;
    cvt.rn.f32.s32 %ws$(u), %t;
    mul.rn.f32 %ws$(u), %kd, %ws$(u);
#endrep
#else
#rep u 0 4
    bfe.s32 %t, %m0, $(8 * u), 8;
    cvt.rn.f32.s32 %ws$(u), %t;
    mul.rn.f32 %ws$(u), %kd, %ws$(u);
#endrep
#if MIN
    cvt.f32.f16 %kdm, %h1;
#rep u 0 4
    bfe.u32 %t, %m1, $(8 * u), 8;
    cvt.rn.f32.u32 %wo$(u), %t;
    mul.rn.f32 %wo$(u), %kdm, %wo$(u);
    neg.f32 %wo$(u), %wo$(u);
#endrep
#endif
#endif
#endif
#endmacro

// the pair loop of a few-row kernel over 32 decoded words %w and unit
// scales %ws (offsets %wo, MIN): per unit the exact integer dot I [and S =
// sum of the activations], acc = fma(I, ws * dx, acc) [acc = fma(S, wo *
// dx, acc)] (src/qmat/arith.rs). Needs %x<4>, %I, %SQ, %one, %dx<4>.
#macro KQ_PAIR_LOOP UNIT, MIN
    #TOK_LOOP
    ld.shared.v4.f32 {%dx0, %dx1, %dx2, %dx3}, [%xs + 128];
    mov.f32 %acc, 0f00000000;
#if UNIT == 32
#rep b 0 4
    mov.u32 %I, 0;
    mov.u32 %SQ, 0;
#rep h 0 2
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xs + $((2 * b + h) * 16)];
#rep j 0 4
    dp4a.s32.s32 %I, %w$((2 * b + h) * 4 + j), %x$(j), %I;
#if MIN
    dp4a.s32.s32 %SQ, %one, %x$(j), %SQ;
#endif
#endrep
#endrep
    mul.rn.f32 %pr, %ws$(b), %dx$(b);
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#if MIN
    mul.rn.f32 %pr, %wo$(b), %dx$(b);
    cvt.rn.f32.s32 %fi, %SQ;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#endif
#endrep
#else
#rep u 0 8
    mov.u32 %I, 0;
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xs + $(u * 16)];
#rep j 0 4
    dp4a.s32.s32 %I, %w$(u * 4 + j), %x$(j), %I;
#endrep
    mul.rn.f32 %pr, %ws$(u), %dx$(u / 2);
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#endrep
#endif
    #TOK_TAIL
#endmacro
