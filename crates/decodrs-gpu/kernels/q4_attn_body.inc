// The q4_attn kernel (see kernels/q4_attn.ptx), for an including file that
// defines G (query heads per KV head) and ENTRY.

#def HD 256
#def SUB 128
#def REC $(HD + 4)
// shared: q[G][HD] (the warps' reduction [G][HD] at the end) | key row
// offsets u64[SUB] | s / p[G][SUB] | alpha, m, l [G]
#def QS_OFF 0
#def RED_OFF 0
#def AD_OFF $(G * HD * 4)
#def SC_OFF $(AD_OFF + SUB * 8)
#def STA_OFF $(SC_OFF + G * SUB * 4)
#def STM_OFF $(STA_OFF + G * 4)
#def STL_OFF $(STM_OFF + G * 4)
#def SM_BYTES $(STL_OFF + G * 4)

.shared .align 16 .b8 $(ENTRY)_sm[$(SM_BYTES)];

.visible .entry $(ENTRY)(
    .param .u64 p_q, .param .u64 p_kbase, .param .u64 p_vbase, .param .u64 p_table,
    .param .u32 p_tstride, .param .u32 p_prows, .param .u64 p_bb,
    .param .u64 p_pos, .param .u64 p_seq, .param .u64 p_sel, .param .u32 p_ratio, .param .u32 p_ntop,
    .param .u64 p_part, .param .u32 p_nh, .param .u32 p_nkv, .param .f32 p_scale,
    .param .u32 p_maxch, .param .u32 p_ck)
{
    .reg .pred %p, %q, %inr, %gath;
    .reg .b32 %me, %lane, %warp, %y, %g, %t, %s, %pos, %nkv, %nh, %ratio, %ntop, %nvis, %nkeys, %ntr, %tail0;
    .reg .b32 %c, %ia, %ib, %jsb, %i, %ic, %pj, %e, %u, %w, %k, %base, %prows, %rr;
    .reg .b64 %a, %b, %off, %bb, %kb, %vb, %tbl, %rowk, %selrow, %goff;
    .reg .f32 %f, %scale, %acc<$(G * 8)>, %dt<$(G)>, %kf<8>, %qf<8>;
    .reg .f32 %mx, %mold, %al, %ps;
    .reg .b32 %kw<32>, %d;
    .reg .b16 %hl, %hh;

    mov.u32 %me, %tid.x;
    and.b32 %lane, %me, 31;
    shr.u32 %warp, %me, 5;
    mov.u32 %base, $(ENTRY)_sm;
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %nh, [p_nh];
    mov.u32 %y, %ctaid.y;
    rem.u32 %g, %y, %nkv;
    div.u32 %t, %y, %nkv;
#include "q4_attn_list.inc"
    // this chunk's entries [ia, ib]
    mov.u32 %c, %ctaid.x;
    ld.param.u32 %u, [p_ck];
    mul.lo.u32 %ia, %c, %u;
    setp.ge.u32 %p, %ia, %nkeys;
    @%p bra L_exit;
    add.u32 %ib, %ia, %u;
    min.u32 %ib, %ib, %nkeys;
    add.u32 %ib, %ib, -1;
#include "q4_attn_load.inc"
    mov.u32 %jsb, %ia;
L_sb:
    setp.gt.u32 %p, %jsb, %ib;
    @%p bra L_sb_done;
#include "q4_attn_qk.inc"
    bar.sync 0;
#include "q4_attn_soft.inc"
    bar.sync 0;
#include "q4_attn_av.inc"
    bar.sync 0;
    add.u32 %jsb, %jsb, $(SUB);
    bra L_sb;
L_sb_done:
#include "q4_attn_end.inc"
L_exit:
    ret;
}
