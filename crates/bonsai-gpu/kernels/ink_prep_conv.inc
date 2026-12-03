// ink_prep (kernels/ink_prep.ptx), inline: the K and V short conv of row tr
// (its raw inputs and dynamic taps loaded by ROWLOAD).
    // ---- conv of K and V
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
    @!%kd bra L_nokd;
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

