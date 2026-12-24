// The code-plane few-row body (kq_mv.ptx, qmix_mv.ptx); see kq_mv.ptx.

#macro KQ_MV_BODY MANY, LO, HI, UNIT, MIN, BIAS, TABLE, DSEC, DENSE, GLUIN
    .reg .b32 %w<32>, %c<16>, %hw<8>, %m<2>, %dd, %x<4>, %I, %SQ, %one;
    .reg .b32 %tb<4>, %sel, %hs, %ta, %tbb, %tc;
    .reg .f32 %ws<8>, %wo<8>, %dx<4>, %kd, %kdm;
    .reg .b16 %h<2>;
#if TABLE == 1
    #IQ4_TABLE
#endif
#if TABLE == 2
    #FP4_TABLE
#endif
    mov.b32 %one, 0x01010101;
    #MV_PROLOGUE $(32 * (16 * (LO + HI) + 8 + 4 * DSEC)), $(MANY), $(DENSE)
    #GROUP_BASE $(32 * (16 * (LO + HI) + 8 + 4 * DSEC))
#if UNIT == 16
#if MIN
    // Q2_K streams its 2 planes inside KQ_PAIR_LOOP (nounroll) to stay well under 80 regs.
#else
#rep p 0 LO
    ld.global.nc.v4.u32 {%c$(4 * p), %c$(4 * p + 1), %c$(4 * p + 2), %c$(4 * p + 3)}, [%wp + $(p * 512)];
#endrep
#endif
#else
#rep p 0 LO
    ld.global.nc.v4.u32 {%c$(4 * p), %c$(4 * p + 1), %c$(4 * p + 2), %c$(4 * p + 3)}, [%wp + $(p * 512)];
#endrep
#endif
#rep p 0 HI
    ld.global.nc.v4.u32 {%hw$(4 * p), %hw$(4 * p + 1), %hw$(4 * p + 2), %hw$(4 * p + 3)}, [%wp + $((LO + p) * 512)];
#endrep
    // meta at META + lane * 8 = %wp - lane * 8 + META; d at D + lane * 4
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%m0, %m1}, [%a + $(512 * (LO + HI))];
#if DSEC
    mul.wide.u32 %off, %lane, 12;
    sub.u64 %a, %wp, %off;
    ld.global.nc.u32 %dd, [%a + $(512 * (LO + HI) + 256)];
#endif
    // the activations' round trip overlaps the weights'
#if GLUIN
    .reg .f32 %gu<4>, %gue;
#endif
    #TOK_STAGE $(GLUIN)
#if UNIT == 16
#if MIN
    mov.b32 {%h0, %h1}, %dd;
    cvt.f32.f16 %kd, %h0;
    cvt.f32.f16 %kdm, %h1;
#else
    #KQ_SCALES $(UNIT), $(MIN), $(DSEC), $(TABLE)
#endif
#else
    #KQ_SCALES $(UNIT), $(MIN), $(DSEC), $(TABLE)
#endif
#if TABLE
#rep k 0 16
    #FP4_DEC %w$(2 * k), %w$(2 * k + 1), %c$(k), %sel, %hs, %ta, %tbb, %tc
#endrep
#else
#if UNIT == 16
#if MIN
    // decoded per-plane inside KQ_PAIR_LOOP
#else
#rep n 0 32
    #KQ_WORD $(n), $(LO), $(HI), $(BIAS)
#endrep
#endif
#else
#rep n 0 32
    #KQ_WORD $(n), $(LO), $(HI), $(BIAS)
#endrep
#endif
#endif
    #KQ_PAIR_LOOP $(UNIT), $(MIN)
    #MV_EPILOGUE $(MANY)
#endmacro

// Low-register batch-1 streaming Q4_K body: 2-iteration nounroll loop loading
// 2 planes (8 raw words = 32 B) per iteration in flight while decoding nibbles
// and unit scales on the fly, staying <= 64 regs/thread (2 CTAs/SM at 512
// threads) with 2x MLP over 1-plane streaming. Bit-identical to KQ_MV_BODY.
#macro Q4K_MV_R1_BODY MANY
    .reg .b32 %c<8>, %m<2>, %dd, %x<4>, %I, %SQ, %one, %pli, %xsp, %s0, %s1, %dw;
    .reg .b64 %wpp;
    .reg .f32 %ws, %wo, %dx<2>, %kd, %kdm;
    .reg .b16 %h<2>;
    mov.b32 %one, 0x01010101;
    #MV_PROLOGUE 2432, $(MANY), 0
    #GROUP_BASE 2432
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%m0, %m1}, [%a + 2048];
    mul.wide.u32 %off, %lane, 12;
    sub.u64 %a, %wp, %off;
    ld.global.nc.u32 %dd, [%a + 2304];
    #TOK_HEAD
    mov.b32 {%h0, %h1}, %dd;
    cvt.f32.f16 %kd, %h0;
    cvt.f32.f16 %kdm, %h1;
    mov.f32 %acc, 0f00000000;
    mov.u64 %wpp, %wp;
    mov.u32 %xsp, %xs;
    mov.u32 %s0, %m0;
    mov.u32 %s1, %m1;
    mov.u32 %pli, 0;
L_q4kr1_p$(UID):
    .pragma "nounroll";
    ld.global.nc.v4.u32 {%c0, %c1, %c2, %c3}, [%wpp];
    ld.global.nc.v4.u32 {%c4, %c5, %c6, %c7}, [%wpp + 512];
    shl.b32 %t, %pli, 3;
    add.u32 %t, %t, %xs;
    ld.shared.v2.f32 {%dx0, %dx1}, [%t + 128];
#rep b 0 2
    mov.u32 %I, 0;
    mov.u32 %SQ, 0;
#rep h 0 2
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xsp + $((2 * b + h) * 16)];
    and.b32 %dw, %c$(4 * b + 2 * h), 0x0F0F0F0F;
    dp4a.s32.s32 %I, %dw, %x0, %I;
    dp4a.s32.s32 %SQ, %one, %x0, %SQ;
    shr.u32 %dw, %c$(4 * b + 2 * h), 4;
    and.b32 %dw, %dw, 0x0F0F0F0F;
    dp4a.s32.s32 %I, %dw, %x1, %I;
    dp4a.s32.s32 %SQ, %one, %x1, %SQ;
    and.b32 %dw, %c$(4 * b + 2 * h + 1), 0x0F0F0F0F;
    dp4a.s32.s32 %I, %dw, %x2, %I;
    dp4a.s32.s32 %SQ, %one, %x2, %SQ;
    shr.u32 %dw, %c$(4 * b + 2 * h + 1), 4;
    and.b32 %dw, %dw, 0x0F0F0F0F;
    dp4a.s32.s32 %I, %dw, %x3, %I;
    dp4a.s32.s32 %SQ, %one, %x3, %SQ;
#endrep
    bfe.s32 %t, %s0, $(8 * b), 8;
    cvt.rn.f32.s32 %ws, %t;
    mul.rn.f32 %ws, %kd, %ws;
    mul.rn.f32 %pr, %ws, %dx$(b);
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
    bfe.u32 %t, %s1, $(8 * b), 8;
    cvt.rn.f32.u32 %wo, %t;
    mul.rn.f32 %wo, %kdm, %wo;
    neg.f32 %wo, %wo;
    mul.rn.f32 %pr, %wo, %dx$(b);
    cvt.rn.f32.s32 %fi, %SQ;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#endrep
    shr.u32 %s0, %s0, 16;
    shr.u32 %s1, %s1, 16;
    add.u64 %wpp, %wpp, 1024;
    add.u32 %xsp, %xsp, 64;
    add.u32 %pli, %pli, 1;
    setp.lt.u32 %p, %pli, 2;
    @%p bra L_q4kr1_p$(UID);
    #TOK_TAIL
    #MV_EPILOGUE $(MANY)
#endmacro

// Low-register batch-1 streaming Q6_K body: 2-iteration nounroll loop loading
// 2 low planes (8 words) + 1 high plane (4 words) per iteration while decoding
// 6-bit weights and 8-bit signed unit scales on the fly, staying <= 64 regs/thread
// so 2-3 CTAs/SM fit (eliminating wave tails on 96-128 tile matrices).
// Bit-identical to KQ_MV_BODY.
#macro Q6K_MV_R1_BODY MANY
    .reg .b32 %c<8>, %hw<4>, %m<2>, %dd, %x<4>, %I, %pli, %xsp, %dxp, %s0, %dw;
    .reg .b64 %wlo, %whi;
    .reg .f32 %ws, %dx<2>, %kd;
    .reg .b16 %h<2>;
    #MV_PROLOGUE 3456, $(MANY), 0
    #GROUP_BASE 3456
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%m0, %m1}, [%a + 3072];
    mul.wide.u32 %off, %lane, 12;
    sub.u64 %a, %wp, %off;
    ld.global.nc.u32 %dd, [%a + 3328];
    #TOK_HEAD
    mov.b32 {%h0, %h1}, %dd;
    cvt.f32.f16 %kd, %h0;
    mov.f32 %acc, 0f00000000;
    mov.u64 %wlo, %wp;
    add.u64 %whi, %wp, 2048;
    mov.u32 %xsp, %xs;
    add.u32 %dxp, %xs, 128;
    mov.u32 %s0, %m0;
    mov.u32 %pli, 0;
L_q6kr1_p$(UID):
    .pragma "nounroll";
    ld.global.nc.v4.u32 {%c0, %c1, %c2, %c3}, [%wlo];
    ld.global.nc.v4.u32 {%c4, %c5, %c6, %c7}, [%wlo + 512];
    ld.global.nc.v4.u32 {%hw0, %hw1, %hw2, %hw3}, [%whi];
    ld.shared.v2.f32 {%dx0, %dx1}, [%dxp];
#rep b 0 2
#rep s 0 2
    mov.u32 %I, 0;
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xsp + $((2 * b + s) * 16)];
#rep j 0 4
    shr.u32 %dw, %c$(2 * (2 * b + s) + j / 2), $(4 * (j % 2));
    and.b32 %dw, %dw, 0x0F0F0F0F;
    shr.u32 %u, %hw$(2 * b + s), $(2 * j);
    and.b32 %u, %u, 0x03030303;
    shl.b32 %u, %u, 4;
    or.b32 %dw, %dw, %u;
    or.b32 %dw, %dw, 0x80808080;
    sub.u32 %dw, %dw, 0x20202020;
    xor.b32 %dw, %dw, 0x80808080;
    dp4a.s32.s32 %I, %dw, %x$(j), %I;
#endrep
    bfe.s32 %t, %s0, $(8 * (2 * b + s)), 8;
    cvt.rn.f32.s32 %ws, %t;
    mul.rn.f32 %ws, %kd, %ws;
    mul.rn.f32 %pr, %ws, %dx$(b);
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#endrep
#endrep
    mov.u32 %s0, %m1;
    add.u64 %wlo, %wlo, 1024;
    add.u64 %whi, %whi, 512;
    add.u32 %xsp, %xsp, 64;
    add.u32 %dxp, %dxp, 8;
    add.u32 %pli, %pli, 1;
    setp.lt.u32 %p, %pli, 2;
    @%p bra L_q6kr1_p$(UID);
    #TOK_TAIL
    #MV_EPILOGUE $(MANY)
#endmacro
