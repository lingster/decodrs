// q4_attn (kernels/q4_attn.ptx), inline: the G query vectors of kv head g ->
// shared (12 KiB, contiguous in q), the running softmax state, zero
// accumulators, the sequence's block ids, K / V bases of kv head g.
    ld.param.u64 %a, [p_q];
    mul.lo.u32 %e, %g, $(G);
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
    setp.ge.u32 %p, %me, $(G);
    @%p bra L_ld_st;
    shl.b32 %e, %me, 2;
    add.u32 %e, %e, %base;
    mov.f32 %f, 0fFF800000;
    st.shared.f32 [%e + $(STM_OFF)], %f;
    mov.f32 %f, 0f00000000;
    st.shared.f32 [%e + $(STL_OFF)], %f;
L_ld_st:
#rep z 0 G * 8
    mov.f32 %acc$(z), 0f00000000;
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
    shl.b32 %rr, %nkv, 9;            // bytes of a K (V) row of all kv heads
    shl.b32 %e, %g, 9;
    cvt.u64.u32 %goff, %e;
    ld.param.u64 %kb, [p_kbase];
    ld.param.u64 %vb, [p_vbase];
    ld.param.f32 %scale, [p_scale];
    bar.sync 0;
