// ink_prep (kernels/ink_prep.ptx), inline: the K and V short conv of row tr.
    // ---- conv of K and V
    mul.lo.u32 %e, %tr, %kvw;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %kx, %off;
    ld.global.f32 %xk, [%a];
    add.u64 %a, %vx, %off;
    ld.global.f32 %xv, [%a];
    mul.f32 %sk, %wk0, %kt0;
    mul.f32 %f, %wk1, %kt1;
    add.f32 %sk, %sk, %f;
    mul.f32 %f, %wk2, %kt2;
    add.f32 %sk, %sk, %f;
    mul.f32 %f, %xk, %kt3;
    add.f32 %sk, %sk, %f;
    mul.f32 %sv, %wv0, %vt0;
    mul.f32 %f, %wv1, %vt1;
    add.f32 %sv, %sv, %f;
    mul.f32 %f, %wv2, %vt2;
    add.f32 %sv, %sv, %f;
    mul.f32 %f, %xv, %vt3;
    add.f32 %sv, %sv, %f;
    // dynamic taps dyn[tr][g][lag]: s += x[tr - lag] * dyn
    mad.lo.u32 %e, %tr, %nkv, %g;
    mul.wide.u32 %off, %e, 16;
    @!%kd bra L_nokd;
    ld.param.u64 %a, [p_kdyn];
    add.u64 %a, %a, %off;
#rep k 0 4
    ld.global.f32 %dk$(k), [%a + $(4 * k)];
#endrep
    mul.f32 %f, %xk, %dk0;
    add.f32 %sk, %sk, %f;
    mul.f32 %f, %wk2, %dk1;
    add.f32 %sk, %sk, %f;
    mul.f32 %f, %wk1, %dk2;
    add.f32 %sk, %sk, %f;
    mul.f32 %f, %wk0, %dk3;
    add.f32 %sk, %sk, %f;
L_nokd:
    @!%vd bra L_novd;
    ld.param.u64 %a, [p_vdyn];
    add.u64 %a, %a, %off;
#rep k 0 4
    ld.global.f32 %dv$(k), [%a + $(4 * k)];
#endrep
    mul.f32 %f, %xv, %dv0;
    add.f32 %sv, %sv, %f;
    mul.f32 %f, %wv2, %dv1;
    add.f32 %sv, %sv, %f;
    mul.f32 %f, %wv1, %dv2;
    add.f32 %sv, %sv, %f;
    mul.f32 %f, %wv0, %dv3;
    add.f32 %sv, %sv, %f;
L_novd:
    add.f32 %sk, %xk, %sk;
    mul.f32 %sk, %sk, %ksc;
    add.f32 %sv, %xv, %sv;
    mul.f32 %sv, %sv, %vsc;
    mov.f32 %wk0, %wk1;
    mov.f32 %wk1, %wk2;
    mov.f32 %wk2, %xk;
    mov.f32 %wv0, %wv1;
    mov.f32 %wv1, %wv2;
    mov.f32 %wv2, %xv;

