// Planar Q4_0 sparse/dense attention kernel (same contract as q4_attn_body.inc,
// reading 144-byte planar Q4_0 K/V head rows instead of 512-byte f16 rows).
#def HD 256
#def SUB 128
#def REC $(HD + 4)
#def QS_OFF 0
#def AD_OFF $(G * HD * 4)
#def SC_OFF $(AD_OFF + SUB * 8)
#def STA_OFF $(SC_OFF + G * SUB * 4)
#def STM_OFF $(STA_OFF + G * 4)
#def STL_OFF $(STM_OFF + G * 4)
#def RED_OFF $((STL_OFF + G * 4 + 15) / 16 * 16)
#def SM_BYTES $(RED_OFF + G * HD * 4)

.shared .align 16 .b8 $(ENTRY)_sm[$(SM_BYTES)];

.visible .entry $(ENTRY)(
    .param .u64 p_q, .param .u64 p_kbase, .param .u64 p_vbase, .param .u64 p_table,
    .param .u32 p_tstride, .param .u32 p_prows, .param .u64 p_bb,
    .param .u64 p_pos, .param .u64 p_seq, .param .u64 p_sel, .param .u32 p_ratio, .param .u32 p_ntop,
    .param .u64 p_part, .param .u32 p_nh, .param .u32 p_nkv, .param .f32 p_scale,
    .param .u32 p_maxch, .param .u32 p_span, .param .u32 p_hs)
{
    .reg .pred %p, %q, %inr, %gath;
    .reg .b32 %me, %lane, %warp, %y, %g, %t, %s, %pos, %nkv, %nh, %ratio, %ntop, %nvis, %nkeys, %ntr, %tail0, %h0, %hs;
    .reg .b32 %c, %ia, %ib, %iend, %jsb, %i, %ic, %pj, %e, %u, %w, %k, %base, %prows, %rr;
    .reg .b64 %a, %b, %off, %bb, %kb, %vb, %tbl, %rowk, %selrow, %goff, %vnoff, %vsoff;
    .reg .f32 %f, %scale, %sc, %acc<$(G * 8)>, %dt<$(G)>, %sd<$(G)>, %kf<8>, %qf<8>;
    .reg .f32 %mx, %mold, %al, %ps;
    .reg .b32 %kw<8>, %sw<4>, %d;
    .reg .b16 %hl, %hh, %vh<8>;

    mov.u32 %me, %tid.x;
    and.b32 %lane, %me, 31;
    shr.u32 %warp, %me, 5;
    mov.u32 %base, $(ENTRY)_sm;
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %nh, [p_nh];
    mov.u32 %y, %ctaid.y;
    ld.param.u32 %hs, [p_hs];
    mul.lo.u32 %h0, %y, $(G);
    div.u32 %y, %y, %hs;
    rem.u32 %g, %y, %nkv;
    div.u32 %t, %y, %nkv;
    mul.lo.u32 %e, %t, %nkv;
    mul.lo.u32 %e, %e, %hs;
    mul.lo.u32 %e, %e, $(G);
    sub.u32 %h0, %h0, %e;
#include "q4_attn_list.inc"
    mov.u32 %c, %ctaid.x;
    ld.param.u32 %u, [p_span];
    mul.lo.u32 %u, %u, $(SUB);
    mul.lo.u32 %ia, %c, %u;
    setp.ge.u32 %p, %ia, %nkeys;
    @%p bra L_exit;
    add.u32 %iend, %ia, %u;
    min.u32 %iend, %iend, %nkeys;
    add.u32 %iend, %iend, -1;
    // Load G query vectors into shared + Q4_0 row stride (144 bytes / head)
    ld.param.u64 %a, [p_q];
    mov.u32 %e, %h0;
    mad.lo.u32 %e, %t, %nh, %e;
    mul.wide.u32 %off, %e, $(HD * 4);
    add.u64 %a, %a, %off;
    shl.b32 %w, %me, 4;
    cvt.u64.u32 %off, %w;
    add.u64 %a, %a, %off;
    add.u32 %w, %w, %base;
#rep z 0 G * HD / 4 / 128
    ld.global.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%a + $(z * 2048)];
    st.shared.v4.f32 [%w + $(QS_OFF + z * 2048)], {%qf0, %qf1, %qf2, %qf3};
#endrep
    ld.param.u64 %a, [p_seq];
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %s, [%a];
    ld.param.u64 %tbl, [p_table];
    ld.param.u32 %e, [p_tstride];
    mul.lo.u32 %e, %e, %s;
    mul.wide.u32 %off, %e, 4;
    add.u64 %tbl, %tbl, %off;
    ld.param.u64 %bb, [p_bb];
    ld.param.u32 %prows, [p_prows];
    mul.lo.u32 %rr, %nkv, 144;
    mul.wide.u32 %goff, %g, 144;
    ld.param.u64 %kb, [p_kbase];
    ld.param.u64 %vb, [p_vbase];
    ld.param.f32 %scale, [p_scale];
    bar.sync 0;

    mov.u32 %jsb, %ia;
L_sb:
    setp.gt.u32 %p, %jsb, %iend;
    @%p bra L_exit;
    add.u32 %ib, %jsb, $(SUB - 1);
    min.u32 %ib, %ib, %iend;
    setp.ge.u32 %p, %me, $(G);
    shl.b32 %e, %me, 2;
    add.u32 %e, %e, %base;
    mov.f32 %f, 0fFF800000;
    @!%p st.shared.f32 [%e + $(STM_OFF)], %f;
    mov.f32 %f, 0f00000000;
    @!%p st.shared.f32 [%e + $(STL_OFF)], %f;
#rep z 0 G * 8
    mov.f32 %acc$(z), 0f00000000;
#endrep
#include "q4_attn_q4_qk.inc"
    bar.sync 0;
#include "q4_attn_soft.inc"
    bar.sync 0;
#include "q4_attn_q4_av.inc"
    bar.sync 0;
#include "q4_attn_end.inc"
    bar.sync 0;
    add.u32 %jsb, %jsb, $(SUB);
    bra L_sb;
L_exit:
    ret;
}
