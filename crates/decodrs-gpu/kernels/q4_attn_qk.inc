// q4_attn (kernels/q4_attn.ptx), inline: scores of sub-block jsb. Thread me
// takes entry i = jsb + me (clamped to ib: a real row of the list), its
// position, the row's byte offset in the pool -> shared, its K row (four
// quarters of 64 dims, the loads of a quarter in flight together), the dot
// products with the G queries (dims in order), s = dot * scale or -inf past ib.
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
#rep qt 0 4
#rep u 0 8
    ld.global.v4.u32 {%kw$(4 * u), %kw$(4 * u + 1), %kw$(4 * u + 2), %kw$(4 * u + 3)}, [%rowk + $(qt * 128 + u * 16)];
#endrep
    fence.cta;
#rep u 0 8
#rep z 0 4
    mov.b32 {%hl, %hh}, %kw$(4 * u + z);
    cvt.f32.f16 %kf$(2 * z), %hl;
    cvt.f32.f16 %kf$(2 * z + 1), %hh;
#endrep
#rep v 0 G
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%base + $(QS_OFF + (v * HD + qt * 64 + u * 8) * 4)];
    ld.shared.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%base + $(QS_OFF + (v * HD + qt * 64 + u * 8) * 4 + 16)];
#rep z 0 8
    fma.rn.f32 %dt$(v), %qf$(z), %kf$(z), %dt$(v);
#endrep
#endrep
#endrep
#endrep
    shl.b32 %w, %me, 2;
    add.u32 %w, %w, %base;
#rep v 0 G
    mul.f32 %f, %dt$(v), %scale;
    selp.f32 %f, %f, 0fFF800000, %inr;
    st.shared.f32 [%w + $(SC_OFF + v * SUB * 4)], %f;
#endrep
