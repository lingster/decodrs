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
