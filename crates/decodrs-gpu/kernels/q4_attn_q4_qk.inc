// q4_attn_q4: scores of sub-block jsb reading planar Q4_0 K rows (144 bytes).
    add.u32 %i, %jsb, %me;
    setp.le.u32 %inr, %i, %ib;
    min.u32 %ic, %i, %ib;
    mov.u32 %pj, %ic;
    @!%gath bra L_qk_pos;
    setp.lt.u32 %p, %ic, %ntr;
    @%p bra L_qk_sel;
    sub.u32 %pj, %ic, %ntr;
    add.u32 %pj, %pj, %tail0;
    bra L_qk_pos;
L_qk_sel:
    div.u32 %e, %ic, %ratio;
    rem.u32 %u, %ic, %ratio;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %selrow, %off;
    ld.global.u32 %e, [%a];
    mad.lo.u32 %pj, %e, %ratio, %u;
L_qk_pos:
    div.u32 %e, %pj, %prows;
    rem.u32 %u, %pj, %prows;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %tbl, %off;
    ld.global.u32 %e, [%a];
    cvt.u64.u32 %off, %e;
    mul.lo.u64 %off, %off, %bb;
    mul.wide.u32 %b, %u, %rr;
    add.u64 %off, %off, %b;
    add.u64 %off, %off, %goff;
    shl.b32 %e, %me, 3;
    add.u32 %e, %e, %base;
    st.shared.u64 [%e + $(AD_OFF)], %off;
    add.u64 %rowk, %kb, %off;
#rep z 0 G
    mov.f32 %dt$(z), 0f00000000;
#endrep
    // Load all 8 f16 scales in one 16-byte transaction
    ld.global.v4.u32 {%sw0, %sw1, %sw2, %sw3}, [%rowk + 128];
#rep gr 0 8
    ld.global.v4.u32 {%kw0, %kw1, %kw2, %kw3}, [%rowk + $(gr * 16)];
    mov.b32 {%hl, %hh}, %sw$(gr / 2);
#if gr % 2 == 0
    cvt.f32.f16 %sc, %hl;
#else
    cvt.f32.f16 %sc, %hh;
#endif
#rep v 0 G
    mov.f32 %sd$(v), 0f00000000;
#endrep
#rep u 0 4
#rep z 0 8
    bfe.u32 %d, %kw$(u), $(4 * z), 4;
    cvt.rn.f32.u32 %kf$(z), %d;
    sub.rn.f32 %kf$(z), %kf$(z), 0f41000000;
#endrep
#rep v 0 G
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%base + $(QS_OFF + (v * HD + gr * 32 + u * 8) * 4)];
    ld.shared.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%base + $(QS_OFF + (v * HD + gr * 32 + u * 8) * 4 + 16)];
#rep z 0 8
    fma.rn.f32 %sd$(v), %qf$(z), %kf$(z), %sd$(v);
#endrep
#endrep
#endrep
#rep v 0 G
    fma.rn.f32 %dt$(v), %sd$(v), %sc, %dt$(v);
#endrep
#endrep
    shl.b32 %w, %me, 2;
    add.u32 %w, %w, %base;
#rep v 0 G
    mul.f32 %f, %dt$(v), %scale;
    selp.f32 %f, %f, 0fFF800000, %inr;
    st.shared.f32 [%w + $(SC_OFF + v * SUB * 4)], %f;
#endrep
