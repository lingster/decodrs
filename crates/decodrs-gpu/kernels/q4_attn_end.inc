// q4_attn (kernels/q4_attn.ptx), inline: the end of a record (entries jsb ..
// ib). The warps' partial sums meet in shared memory as ((w3 + w2) + w1) +
// w0; warp 0 writes each head's record ((t * n_head + head) * maxch + jsb /
// SUB) * REC floats: m, l, pad, pad, acc[256].
    shl.b32 %w, %lane, 5;
    add.u32 %w, %w, %base;
#rep st 0 4
    setp.ne.u32 %p, %warp, $(3 - st);
    @%p bra L_red_$(st);
#rep v 0 G
#if st > 0
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%w + $(RED_OFF + v * HD * 4)];
    ld.shared.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%w + $(RED_OFF + v * HD * 4 + 16)];
#rep x 0 8
    add.f32 %acc$(v * 8 + x), %qf$(x), %acc$(v * 8 + x);
#endrep
#endif
#if st < 3
    st.shared.v4.f32 [%w + $(RED_OFF + v * HD * 4)], {%acc$(v * 8), %acc$(v * 8 + 1), %acc$(v * 8 + 2), %acc$(v * 8 + 3)};
    st.shared.v4.f32 [%w + $(RED_OFF + v * HD * 4 + 16)], {%acc$(v * 8 + 4), %acc$(v * 8 + 5), %acc$(v * 8 + 6), %acc$(v * 8 + 7)};
#endif
#endrep
L_red_$(st):
#if st < 3
    bar.sync 0;
#endif
#endrep
    setp.ne.u32 %p, %warp, 0;
    @%p bra L_rec_done;
    ld.param.u64 %b, [p_part];
    shr.u32 %c, %jsb, $(7);          // the record's slot (SUB = 128)
    ld.param.u32 %u, [p_maxch];
    setp.eq.u32 %q, %lane, 0;
    mul.wide.u32 %rowk, %lane, 32;
#rep v 0 G
    mov.u32 %e, %h0;
    mad.lo.u32 %e, %t, %nh, %e;
    add.u32 %e, %e, $(v);
    mad.lo.u32 %e, %e, %u, %c;
    mul.wide.u32 %off, %e, $(REC * 4);
    add.u64 %a, %b, %off;
    ld.shared.f32 %f, [%base + $(STM_OFF + v * 4)];
    @%q st.global.f32 [%a], %f;
    ld.shared.f32 %f, [%base + $(STL_OFF + v * 4)];
    @%q st.global.f32 [%a + 4], %f;
    add.u64 %a, %a, %rowk;
    st.global.v4.f32 [%a + 16], {%acc$(v * 8), %acc$(v * 8 + 1), %acc$(v * 8 + 2), %acc$(v * 8 + 3)};
    st.global.v4.f32 [%a + 32], {%acc$(v * 8 + 4), %acc$(v * 8 + 5), %acc$(v * 8 + 6), %acc$(v * 8 + 7)};
#endrep
L_rec_done:
