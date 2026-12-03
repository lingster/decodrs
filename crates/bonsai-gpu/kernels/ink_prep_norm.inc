// ink_prep (kernels/ink_prep.ptx), inline: K clip, V RMS, tau, q and r clip (stored in place).
    // ---- K clip, V RMS
    sqrt.rn.f32 %f, %ps0;
    max.f32 %f, %f, %clip;
    rcp.rn.f32 %f, %f;
    mul.f32 %sk, %sk, %f;
    mul.f32 %sk, %sk, %clip;
    mul.f32 %f, %ps1, 0f3C000000;    // / 128
    add.f32 %f, %f, %eps;
    sqrt.rn.f32 %f, %f;
    rcp.rn.f32 %f, %f;
    mul.f32 %sv, %sv, %f;

    // ---- tau(p) = alpha ln(max(1, (p + 1) / floor)) + 1
    add.u32 %pos, %pos0, %r;          // a span's positions are consecutive
    cvt.rn.f32.u32 %f, %pos;
    add.f32 %f, %f, 0f3F800000;
    ld.param.f32 %x, [p_rfloor];
    mul.f32 %f, %f, %x;
    max.f32 %f, %f, 0f3F800000;
    lg2.approx.f32 %f, %f;
    mul.f32 %f, %f, 0f3F317218;      // ln 2
    ld.param.f32 %x, [p_alpha];
    mul.f32 %f, %x, %f;
    add.f32 %ta, %f, 0f3F800000;

    // ---- q and r: clip, tau, back in place
#rep i 0 G
    sqrt.rn.f32 %f, %ps$(2 + i);
    max.f32 %f, %f, %clip;
    rcp.rn.f32 %f, %f;
    mul.f32 %qv$(i), %qv$(i), %f;
    mul.f32 %qv$(i), %qv$(i), %clip;
    mul.f32 %qv$(i), %qv$(i), %ta;
    st.global.f32 [%qa + $(i * HD * 4)], %qv$(i);
#endrep
    sqrt.rn.f32 %f, %pr;
    max.f32 %f, %f, %rclip;
    rcp.rn.f32 %f, %f;
    mul.f32 %rv, %rv, %f;
    mul.f32 %rv, %rv, %rclip;
    mul.f32 %rv, %rv, %ta;
    @%rl st.global.f32 [%rp], %rv;

