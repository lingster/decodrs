// ink_attn (kernels/ink_attn.ptx), inline: the tile's queries, relative
// queries and sinks -> shared (zeros for rows past the tile), the running
// softmax state, zero accumulators, and the K / V / page-table bases.
// Vector v = i * G + hh is row t0 + i, query head g * G + hh.
    mul.lo.u32 %u, %g, $(G);
    mad.lo.u32 %rh0, %t0, %nh, %u;   // (row t0, first head of the group)
    shl.b32 %w, %me, 2;
    add.u32 %w, %w, %base;
    ld.param.u64 %b, [p_q];
#rep i 0 RT
    mad.lo.u32 %e, %nh, $(i), %rh0;
    mul.lo.u32 %e, %e, $(HD);
    add.u32 %e, %e, %me;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %b, %off;
#rep hh 0 G
    mov.f32 %f, 0f00000000;
    @%rv$(i) ld.global.f32 %f, [%a + $(hh * HD * 4)];
    st.shared.f32 [%w + $(QS_OFF + (i * G + hh) * HD * 4)], %f;
#endrep
#endrep
#if PLAIN == 0
    // relative queries: element x = v * NREL + k, two passes of 128
    ld.param.u64 %b, [p_r];
#rep it 0 2
    add.u32 %u, %me, $(it * 128);
    setp.ge.u32 %p, %u, $(NV * NREL);
    @%p bra L_ld_r$(it);
    shr.u32 %e, %u, 4;               // v
    div.u32 %d, %e, $(G);            // row
    rem.u32 %e, %e, $(G);            // head in group
    setp.lt.u32 %q, %d, %nrow;
    mad.lo.u32 %e, %d, %nh, %e;
    add.u32 %e, %e, %rh0;
    and.b32 %k, %u, $(NREL - 1);
    mad.lo.u32 %e, %e, $(NREL), %k;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %b, %off;
    mov.f32 %f, 0f00000000;
    @%q ld.global.f32 %f, [%a];
    shl.b32 %e, %u, 2;
    add.u32 %e, %e, %base;
    st.shared.f32 [%e + $(RS_OFF)], %f;
L_ld_r$(it):
#endrep
#endif
    // sinks and the running softmax state of vector me
    setp.ge.u32 %p, %me, $(NV);
    @%p bra L_ld_sk;
    div.u32 %d, %me, $(G);
    rem.u32 %e, %me, $(G);
    setp.lt.u32 %q, %d, %nrow;
    mad.lo.u32 %e, %d, %nh, %e;
    add.u32 %e, %e, %rh0;
#if PLAIN == 0
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_sink];
    add.u64 %a, %a, %off;
#endif
    mov.f32 %f, 0f00000000;
#if PLAIN == 0
    @%q ld.global.f32 %f, [%a];
#endif
    shl.b32 %e, %me, 2;
    add.u32 %e, %e, %base;
    st.shared.f32 [%e + $(SK_OFF)], %f;
    mov.f32 %f, 0fFF800000;
    st.shared.f32 [%e + $(STM_OFF)], %f;
    mov.f32 %f, 0f00000000;
    st.shared.f32 [%e + $(STL_OFF)], %f;
L_ld_sk:
#rep z 0 NV * 4
    mov.f32 %acc$(z), 0f00000000;
#endrep
    // the sequence's block ids; K / V of kv head g; bytes of a key row
    ld.param.u64 %tbl, [p_table];
    ld.param.u32 %e, [p_tstride];
    mul.lo.u32 %e, %e, %s;
    mul.wide.u32 %off, %e, 4;
    add.u64 %tbl, %tbl, %off;
    ld.param.u64 %bb, [p_bb];
    mul.lo.u32 %rr, %nkv, $(HD * 2);
    mul.lo.u32 %e, %g, $(HD * 2);
    cvt.u64.u32 %off, %e;
    ld.param.u64 %kb, [p_kbase];
    add.u64 %kb, %kb, %off;
    ld.param.u64 %vb, [p_vbase];
    add.u64 %vb, %vb, %off;
    ld.param.u32 %ext, [p_extent];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %e, [p_wrap];
    setp.ne.u32 %wr, %e, 0;
    bar.sync 0;
