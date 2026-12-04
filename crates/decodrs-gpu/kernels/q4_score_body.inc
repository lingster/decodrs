// The q4_score kernel (see kernels/q4_score.ptx), for an including file that
// defines IH (indexer heads) and ENTRY.

#def IHD 128
.shared .align 16 .b8 $(ENTRY)_sm[$(IH * IHD * 4)];

.visible .entry $(ENTRY)(
    .param .u64 p_q, .param .u64 p_obase, .param .u64 p_table,
    .param .u32 p_tstride, .param .u32 p_prows, .param .u64 p_bb,
    .param .u64 p_pos, .param .u64 p_seq, .param .u64 p_sc, .param .u32 p_scs,
    .param .u32 p_ratio, .param .u32 p_ntop, .param .f32 p_inv)
{
    .reg .pred %p;
    .reg .b32 %me, %t, %pos, %nvis, %ratio, %j, %j0, %e, %u, %s, %base, %prows, %pj;
    .reg .b64 %a, %off, %row;
    .reg .f32 %acc<$(IH)>, %kf<8>, %qf<8>, %f, %sc;
    .reg .b32 %kw<32>;
    .reg .b16 %hl, %hh;

    mov.u32 %me, %tid.x;
    mov.u32 %t, %ctaid.y;
    ld.param.u32 %ratio, [p_ratio];
    ld.param.u64 %a, [p_pos];
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %pos, [%a];
    add.u32 %nvis, %pos, 1;
    div.u32 %nvis, %nvis, %ratio;
    ld.param.u32 %u, [p_ntop];
    setp.le.u32 %p, %nvis, %u;
    @%p bra L_exit;
    mov.u32 %j0, %ctaid.x;
    shl.b32 %j0, %j0, 7;
    setp.ge.u32 %p, %j0, %nvis;
    @%p bra L_exit;
    // the row's queries -> shared
    mov.u32 %base, $(ENTRY)_sm;
    ld.param.u64 %a, [p_q];
    mul.lo.u32 %e, %t, $(IH * IHD);
    add.u32 %e, %e, %me;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %a, %off;
    shl.b32 %u, %me, 2;
    add.u32 %u, %u, %base;
#rep i 0 IH
    ld.global.f32 %f, [%a + $(i * 128 * 4)];
    st.shared.f32 [%u + $(i * 128 * 4)], %f;
#endrep
    bar.sync 0;
    add.u32 %j, %j0, %me;
    setp.ge.u32 %p, %j, %nvis;
    @%p bra L_exit;
    // pool j's key: the block of its first position j * ratio
    ld.param.u64 %a, [p_seq];
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %s, [%a];
    ld.param.u32 %e, [p_tstride];
    mul.lo.u32 %e, %e, %s;
    mul.lo.u32 %pj, %j, %ratio;
    ld.param.u32 %prows, [p_prows];
    div.u32 %u, %pj, %prows;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_table];
    add.u64 %a, %a, %off;
    ld.global.u32 %e, [%a];
    cvt.u64.u32 %row, %e;
    ld.param.u64 %off, [p_bb];
    mul.lo.u64 %row, %row, %off;
    rem.u32 %u, %pj, %prows;
    div.u32 %u, %u, %ratio;
    mul.wide.u32 %off, %u, $(IHD * 2);
    add.u64 %row, %row, %off;
    ld.param.u64 %a, [p_obase];
    add.u64 %row, %row, %a;
#rep h 0 IH
    mov.f32 %acc$(h), 0f00000000;
#endrep
#rep hf 0 2
#rep u 0 8
    ld.global.v4.u32 {%kw$(4 * u), %kw$(4 * u + 1), %kw$(4 * u + 2), %kw$(4 * u + 3)}, [%row + $(hf * 128 + u * 16)];
#endrep
    fence.cta;
#rep u 0 8
#rep z 0 4
    mov.b32 {%hl, %hh}, %kw$(4 * u + z);
    cvt.f32.f16 %kf$(2 * z), %hl;
    cvt.f32.f16 %kf$(2 * z + 1), %hh;
#endrep
#rep h 0 IH
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%base + $((h * IHD + hf * 64 + u * 8) * 4)];
    ld.shared.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%base + $((h * IHD + hf * 64 + u * 8) * 4 + 16)];
#rep z 0 8
    fma.rn.f32 %acc$(h), %qf$(z), %kf$(z), %acc$(h);
#endrep
#endrep
#endrep
#endrep
    mov.f32 %sc, 0f00000000;
#rep h 0 IH
    max.f32 %f, %acc$(h), 0f00000000;
    add.rn.f32 %sc, %sc, %f;
#endrep
    ld.param.f32 %f, [p_inv];
    mul.rn.f32 %sc, %sc, %f;
    ld.param.u32 %e, [p_scs];
    mul.lo.u32 %e, %e, %t;
    add.u32 %e, %e, %j;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_sc];
    add.u64 %a, %a, %off;
    st.global.f32 [%a], %sc;
L_exit:
    ret;
}
