// The q4_attn kernel (see kernels/q4_attn.ptx), for an including file that
// defines G (query heads per CTA: all of a KV head's, or a part) and ENTRY.
// grid.y = (row t * n_head_kv + kv head g) * p_hs + part; the CTA's heads are
// h0 .. h0 + G - 1, h0 = (g * p_hs + part) * G. Heads are independent: a
// head's bits do not depend on G or p_hs.

#def HD 256
#def SUB 128
#def REC $(HD + 4)
// shared: q[G][HD] | key row offsets u64[SUB] | s / p[G][SUB] | alpha, m, l
// [G] | the warps' reduction [G][HD]
#def QS_OFF 0
#def AD_OFF $(G * HD * 4)
#def SC_OFF $(AD_OFF + SUB * 8)
#def STA_OFF $(SC_OFF + G * SUB * 4)
#def STM_OFF $(STA_OFF + G * 4)
#def STL_OFF $(STM_OFF + G * 4)
#def RED_OFF $((STL_OFF + G * 4 + 15) / 16 * 16)
#def FL_OFF $(RED_OFF + G * HD * 4)
#def SM_BYTES $(FL_OFF + 16)

.shared .align 16 .b8 $(ENTRY)_sm[$(SM_BYTES)];

.visible .entry $(ENTRY)(
    .param .u64 p_q, .param .u64 p_kbase, .param .u64 p_vbase, .param .u64 p_table,
    .param .u32 p_tstride, .param .u32 p_prows, .param .u64 p_bb,
    .param .u64 p_pos, .param .u64 p_seq, .param .u64 p_sel, .param .u32 p_ratio, .param .u32 p_ntop,
    .param .u64 p_part, .param .u32 p_nh, .param .u32 p_nkv, .param .f32 p_scale,
    .param .u32 p_maxch, .param .u32 p_span, .param .u32 p_hs,
    .param .u64 p_cnt, .param .u64 p_gate, .param .u32 p_gstride, .param .u64 p_out)
{
    .reg .pred %p, %q, %inr, %gath;
    .reg .b32 %me, %lane, %warp, %y, %g, %t, %s, %pos, %nkv, %nh, %ratio, %ntop, %nvis, %nkeys, %ntr, %tail0, %h0, %hs;
    .reg .b32 %c, %ia, %ib, %iend, %jsb, %i, %ic, %pj, %e, %u, %w, %k, %base, %prows, %rr;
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
    ld.param.u32 %hs, [p_hs];
    mul.lo.u32 %h0, %y, $(G);        // (g * hs + part) * G: y's head block within the row
    div.u32 %y, %y, %hs;
    rem.u32 %g, %y, %nkv;
    div.u32 %t, %y, %nkv;
    mul.lo.u32 %e, %t, %nkv;
    mul.lo.u32 %e, %e, %hs;
    mul.lo.u32 %e, %e, $(G);
    sub.u32 %h0, %h0, %e;            // first head of the CTA
#include "q4_attn_list.inc"
    // this CTA's records: p_span blocks of SUB list entries from ia, each
    // its own record (online softmax restarted), so a row's records do not
    // depend on p_span; iend = the CTA's last entry
    mov.u32 %c, %ctaid.x;
    ld.param.u32 %u, [p_span];
    mul.lo.u32 %u, %u, $(SUB);
    mul.lo.u32 %ia, %c, %u;
    setp.ge.u32 %p, %ia, %nkeys;
    @%p bra L_exit;
    add.u32 %iend, %ia, %u;
    min.u32 %iend, %iend, %nkeys;
    add.u32 %iend, %iend, -1;
#include "q4_attn_load.inc"
    mov.u32 %jsb, %ia;
L_sb:
    setp.gt.u32 %p, %jsb, %iend;
    @%p bra L_done;
    // the record's entries [jsb, ib]; a fresh softmax state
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
#include "q4_attn_qk.inc"
    bar.sync 0;
#include "q4_attn_soft.inc"
    bar.sync 0;
#include "q4_attn_av.inc"
    bar.sync 0;
#include "q4_attn_end.inc"
    bar.sync 0;
    add.u32 %jsb, %jsb, $(SUB);
    bra L_sb;
L_done:
#include "q4_attn_last.inc"
L_exit:
    ret;
}
