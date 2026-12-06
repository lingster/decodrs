// The Q8_0 few-row body (q_mv.ptx, ride_mv.ptx); see q_mv.ptx. GLUIN: the
// input is a gate/up pair, x = silu_mul(g, u) (q_mv_stage.inc's TOK_STAGE).

#macro Q8_MV_BODY MANY, DENSE, GLUIN
    .reg .b32 %w<32>, %sc<2>, %x<4>, %I;
    .reg .f32 %dw<4>, %dx<4>;
    .reg .b16 %h<4>;
    #MV_PROLOGUE 4352, $(MANY), $(DENSE)
    // the group's weights: 8 planes of 16 bytes, 4 f16 scales
    #GROUP_BASE 4352
#rep pl 0 8
    ld.global.nc.v4.u32 {%w$(pl * 4), %w$(pl * 4 + 1), %w$(pl * 4 + 2), %w$(pl * 4 + 3)}, [%wp + $(pl * 512)];
#endrep
    // scales: 4096 + lane * 8 = %wp - lane * 16 + 4096 + lane * 8
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%sc0, %sc1}, [%a + 4096];
    mov.b32 {%h0, %h1}, %sc0;
    mov.b32 {%h2, %h3}, %sc1;
#rep b 0 4
    cvt.f32.f16 %dw$(b), %h$(b);
#endrep
#if GLUIN
    .reg .f32 %gu<4>, %gue;
    #TOK_STAGE 1
    #TOK_LOOP
#else
    #TOK_HEAD
#endif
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
    mul.rn.f32 %pr, %dw$(b), %dx$(b);
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#endrep
    #TOK_TAIL
    #MV_EPILOGUE $(MANY)
#if DENSE
    #MV_DENSE
#endif
#endmacro

// Low-register batch-1 streaming Q8_0 body: loops over the 4 32-col blocks
// (2 planes = 8 regs live at a time) so ptxas stays <= 64 regs/thread
// (32+ warps/SM on sm_86), bit-identical to Q8_MV_BODY.
#macro Q8_MV_R1_BODY MANY, GLUIN
    .reg .b32 %w<8>, %sc<2>, %x<4>, %I, %bi, %xsp, %s0, %s1;
    .reg .b64 %wpp;
    .reg .f32 %dw, %dx;
    .reg .b16 %h0;
    #MV_PROLOGUE 4352, $(MANY), 0
    #GROUP_BASE 4352
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%sc0, %sc1}, [%a + 4096];
#if GLUIN
    .reg .f32 %gu<4>, %gue;
    #TOK_STAGE 1
    #TOK_LOOP
#else
    #TOK_HEAD
#endif
    mov.f32 %acc, 0f00000000;
    mov.u64 %wpp, %wp;
    mov.u32 %xsp, %xs;
    mov.u32 %s0, %sc0;
    mov.u32 %s1, %sc1;
    mov.u32 %bi, 0;
L_q8r1_b$(UID):
    .pragma "nounroll";
    ld.global.nc.v4.u32 {%w0, %w1, %w2, %w3}, [%wpp];
    ld.global.nc.v4.u32 {%w4, %w5, %w6, %w7}, [%wpp + 512];
    mov.u32 %I, 0;
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xsp];
#rep j 0 4
    dp4a.s32.s32 %I, %w$(j), %x$(j), %I;
#endrep
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xsp + 16];
#rep j 0 4
    dp4a.s32.s32 %I, %w$(4 + j), %x$(j), %I;
#endrep
    and.b32 %t, %s0, 0xFFFF;
    cvt.u16.u32 %h0, %t;
    cvt.f32.f16 %dw, %h0;
    shl.b32 %t, %bi, 2;
    add.u32 %t, %t, %xs;
    ld.shared.f32 %dx, [%t + 128];
    mul.rn.f32 %pr, %dw, %dx;
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
    shr.u32 %s0, %s0, 16;
    shl.b32 %t, %s1, 16;
    or.b32 %s0, %s0, %t;
    shr.u32 %s1, %s1, 16;
    add.u64 %wpp, %wpp, 1024;
    add.u32 %xsp, %xsp, 32;
    add.u32 %bi, %bi, 1;
    setp.lt.u32 %p, %bi, 4;
    @%p bra L_q8r1_b$(UID);
    #TOK_TAIL
    #MV_EPILOGUE $(MANY)
#endmacro
