// ink_attn (kernels/ink_attn.ptx), inline: the online softmax step of a
// sub-block. Warp w takes vectors w, w + 4, ...; lane L the keys 4L..4L+3.
//   m' = max(m, max_j s_j),  alpha = exp(m - m'),  p_j = exp(s_j - m'),
//   l' = l alpha + sum_j p_j          (alpha = 1, p = 0 while m' = -inf)
    shl.b32 %w, %lane, 4;
    add.u32 %w, %w, %base;
#rep z 0 (NV + 3) / 4
    add.u32 %u, %warp, $(4 * z);
    div.u32 %e, %u, $(G);
    setp.ge.u32 %p, %e, %nrow;
    @%p bra L_sm_$(z);
    shl.b32 %e, %u, $(9);            // v * SUB * 4
    add.u32 %e, %e, %w;
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%e + $(SC_OFF)];
    max.f32 %mx, %qf0, %qf1;
    max.f32 %mx, %mx, %qf2;
    max.f32 %mx, %mx, %qf3;
    #WARPMAX %mx, %d, %f
    shl.b32 %k, %u, 2;
    add.u32 %k, %k, %base;
    ld.shared.f32 %mold, [%k + $(STM_OFF)];
    max.f32 %mx, %mold, %mx;
    setp.eq.f32 %q, %mx, 0fFF800000;
    sub.f32 %al, %mold, %mx;
    #EXP %al, %al
    selp.f32 %al, 0f3F800000, %al, %q;
#rep x 0 4
    sub.f32 %qf$(x), %qf$(x), %mx;
    #EXP %qf$(x), %qf$(x)
    selp.f32 %qf$(x), 0f00000000, %qf$(x), %q;
#endrep
    add.f32 %ps, %qf0, %qf1;
    add.f32 %ps, %ps, %qf2;
    add.f32 %ps, %ps, %qf3;
    #WARPSUM %ps, %d, %f
    st.shared.v4.f32 [%e + $(SC_OFF)], {%qf0, %qf1, %qf2, %qf3};
    // every lane has read m (above) before lane 0 overwrites it
    bar.warp.sync 0xffffffff;
    setp.ne.u32 %p, %lane, 0;
    @%p bra L_sm_$(z);
    ld.shared.f32 %f, [%k + $(STL_OFF)];
    mul.f32 %f, %f, %al;
    add.f32 %f, %f, %ps;
    st.shared.f32 [%k + $(STL_OFF)], %f;
    st.shared.f32 [%k + $(STM_OFF)], %mx;
    st.shared.f32 [%k + $(STA_OFF)], %al;
L_sm_$(z):
#endrep
