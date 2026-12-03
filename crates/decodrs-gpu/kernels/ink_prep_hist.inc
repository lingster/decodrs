// ink_prep (kernels/ink_prep.ptx), inline: the new conv history (first CTA of a span).
    // ---- the new history: the raw inputs of the span's last 3 positions,
    // window = old history (3) ++ the span's rows (n): entries n, n+1, n+2
    @!%first bra L_exit;
#rep h 0 3
    add.u32 %idx, %n, $(h);          // window index
    setp.ge.u32 %p, %idx, 3;
    @!%p bra L_hold_$(h);
    add.u32 %e, %f0, %idx;
    add.u32 %e, %e, -3;
    mul.lo.u32 %e, %e, %kvw;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %kx, %off;
    ld.global.f32 %xk, [%a];
    add.u64 %a, %vx, %off;
    ld.global.f32 %xv, [%a];
    bra L_put_$(h);
L_hold_$(h):
    // idx is 1 or 2 (n < 3)
    setp.eq.u32 %q, %idx, 1;
    selp.f32 %xk, %hk1, %hk2, %q;
    selp.f32 %xv, %hv1, %hv2, %q;
L_put_$(h):
    st.global.f32 [%ksp], %xk;
    st.global.f32 [%vsp], %xv;
    mul.wide.u32 %off, %kvw, 4;
    add.u64 %ksp, %ksp, %off;
    add.u64 %vsp, %vsp, %off;
#endrep
