// The Q2_0 few-row body (q2_mv.ptx, qmix_mv.ptx); see q2_mv.ptx.

// w = one 16-column word -> d0..d3 (columns 0-3, 4-7, 8-11, 12-15)
#macro Q2_DEC d0, d1, d2, d3, w, lo, hi
    and.b32 $(lo), $(w), 0x33333333;
    shr.u32 $(hi), $(w), 2;
    and.b32 $(hi), $(hi), 0x33333333;
    prmt.b32 $(d0), %T, %T, $(lo);
    shr.u32 $(lo), $(lo), 16;
    prmt.b32 $(d1), %T, %T, $(lo);
    prmt.b32 $(d2), %T, %T, $(hi);
    shr.u32 $(hi), $(hi), 16;
    prmt.b32 $(d3), %T, %T, $(hi);
#endmacro

#macro Q2_MV_BODY MANY, DENSE, GLUIN
    .reg .b32 %w<32>, %c<8>, %sc, %x<4>, %I, %lo, %hi, %T;
    .reg .f32 %dw<2>, %dx<4>;
    .reg .b16 %h<2>;
    #MV_PROLOGUE 1152, $(MANY), $(DENSE)
    #GROUP_BASE 1152
    // the group's codes: 2 planes of 16 bytes; scales at 1024 + lane * 4
    // = %wp - lane * 12 + 1024
    ld.global.nc.v4.u32 {%c0, %c1, %c2, %c3}, [%wp];
    ld.global.nc.v4.u32 {%c4, %c5, %c6, %c7}, [%wp + 512];
    mul.wide.u32 %off, %lane, 12;
    sub.u64 %a, %wp, %off;
    ld.global.nc.u32 %sc, [%a + 1024];
    // the activations' round trip overlaps the weights'
#if GLUIN
    .reg .f32 %gu<4>, %gue;
#endif
    #TOK_STAGE $(GLUIN)
    mov.b32 {%h0, %h1}, %sc;
    cvt.f32.f16 %dw0, %h0;
    cvt.f32.f16 %dw1, %h1;
    mov.b32 %T, 0x020100FF;
#rep k 0 8
    #Q2_DEC %w$(4 * k), %w$(4 * k + 1), %w$(4 * k + 2), %w$(4 * k + 3), %c$(k), %lo, %hi
#endrep
    #TOK_LOOP
    ld.shared.v4.f32 {%dx0, %dx1, %dx2, %dx3}, [%xs + 128];
    mov.f32 %acc, 0f00000000;
#rep b 0 4
    mov.u32 %I, 0;
#rep h 0 2
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xs + $((2 * b + h) * 16)];
#rep j 0 4
    dp4a.s32.s32 %I, %w$((2 * b + h) * 4 + j), %x$(j), %I;
#endrep
#endrep
    mul.rn.f32 %pr, %dw$(b / 2), %dx$(b);
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#endrep
    #TOK_TAIL
    #MV_EPILOGUE $(MANY)
#endmacro

