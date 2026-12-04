// Macros of the qwen4exp gated delta net (kernels/q4_gdn_rec.ptx).

// dst = 1 / (1 + e^-src)
#macro SIGMOID dst, src
    #EXPNEG $(dst), $(src)
    add.f32 $(dst), $(dst), $(f32 1.0);
    rcp.rn.f32 $(dst), $(dst);
#endmacro

// The gates of value head %h at call row `row` (b32), the formula of
// gdn_delta (kernels/gdn.ptx):
//   beta = sigmoid(beta_raw[row][h]),  eg = exp(a[h] * softplus(alpha_raw[row][h] + dt[h]))
//   softplus(x) = x > 20 ? x : ln(1 + e^x)
// Uses %a, %off (b64), %f, %ft, %g (f32), %p.
#macro GATES eg, beta, row
    mul.wide.u32 %off, %h, 4;
    ld.param.u64 %a, [p_dt];
    add.u64 %a, %a, %off;
    ld.global.nc.f32 %g, [%a];
    mad.lo.u32 %x, $(row), %hv, %h;
    mul.wide.u32 %off, %x, 4;
    ld.param.u64 %a, [p_alpha];
    add.u64 %a, %a, %off;
    ld.global.nc.f32 %f, [%a];
    ld.param.u64 %a, [p_beta];
    add.u64 %a, %a, %off;
    ld.global.nc.f32 %ft, [%a];
    #SIGMOID $(beta), %ft
    add.f32 %f, %f, %g;
    #EXP %ft, %f
    add.f32 %ft, %ft, $(f32 1.0);
    lg2.approx.f32 %ft, %ft;
    mul.f32 %ft, %ft, $(f32 0.6931471805599453);
    setp.gt.f32 %p, %f, $(f32 20.0);
    selp.f32 %f, %f, %ft, %p;
    mul.wide.u32 %off, %h, 4;
    ld.param.u64 %a, [p_a];
    add.u64 %a, %a, %off;
    ld.global.nc.f32 %g, [%a];
    mul.f32 %f, %f, %g;
    #EXP $(eg), %f
#endmacro

// v0 = sum of v0..v3 over the 8 lanes of a state row: (v0 + v1) + (v2 + v3),
// then butterflies 4, 2, 1. r (b32), ft (f32) scratch.
#macro ROWSUM v, r, ft
    add.f32 $(v)0, $(v)0, $(v)1;
    add.f32 $(v)2, $(v)2, $(v)3;
    add.f32 $(v)0, $(v)0, $(v)2;
#rep rs_s 0 3
    mov.b32 $(r), $(v)0;
    shfl.sync.bfly.b32 $(r), $(r), $(4 >> rs_s), 31, 0xffffffff;
    mov.b32 $(ft), $(r);
    add.f32 $(v)0, $(v)0, $(ft);
#endrep
#endmacro

// One row of the recurrence for the thread's state row (16 values %m0..15
// in registers): gates from [%psc], v from [%pv], k^ | q^ from [%pk], the
// output o_j (* oscale) to [%po] by the row's lead lane. Uses %k0..3,
// %q0..3, %c0..3, %eg, %beta, %v, %d, %o, %os, %r, %ft.
#macro ROW_STEP
    ld.shared.v2.f32 {%eg, %beta}, [%psc];
    ld.shared.f32 %v, [%pv];
    // sweep 1: M *= eg, a = <M, k^>
#rep j 0 4
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%pk + $(128 * j)];
#rep i 0 4
    mul.f32 %m$(4*j+i), %m$(4*j+i), %eg;
#if j == 0
    mul.f32 %c$(i), %m$(4*j+i), %k$(i);
#else
    fma.rn.f32 %c$(i), %m$(4*j+i), %k$(i), %c$(i);
#endif
#endrep
#endrep
    #ROWSUM %c, %r, %ft
    sub.f32 %d, %v, %c0;
    mul.f32 %d, %d, %beta;
    // sweep 2: M += d k^, b = <M, q^>
#rep j 0 4
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%pk + $(128 * j)];
    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%pk + $(512 + 128 * j)];
#rep i 0 4
    fma.rn.f32 %m$(4*j+i), %d, %k$(i), %m$(4*j+i);
#if j == 0
    mul.f32 %c$(i), %m$(4*j+i), %q$(i);
#else
    fma.rn.f32 %c$(i), %m$(4*j+i), %q$(i), %c$(i);
#endif
#endrep
#endrep
    #ROWSUM %c, %r, %ft
    mul.f32 %o, %c0, %os;
    @%lead st.shared.f32 [%po], %o;
#endmacro

// %g = 1 / sqrt(mean(o^2) + %eps) of a head's 128 outputs, 4 per lane in
// %c0..3 (fma chain per lane, then the warp butterfly).
#macro GNORM_SCALE
    mul.f32 %g, %c0, %c0;
    fma.rn.f32 %g, %c1, %c1, %g;
    fma.rn.f32 %g, %c2, %c2, %g;
    fma.rn.f32 %g, %c3, %c3, %g;
    #WARPSUM %g, %r, %ft
    mul.f32 %g, %g, $(f32 0.0078125);
    add.f32 %g, %g, %eps;
    sqrt.rn.f32 %g, %g;
    rcp.rn.f32 %g, %g;
#endmacro

// %c_i = %c_i * %g * %w_i * sigmoid(%k_i) (%k0..3 = z; %q0..3 scratch).
#macro GNORM_APPLY
#rep i 0 4
    #SIGMOID %q$(i), %k$(i)
    mul.f32 %c$(i), %c$(i), %g;
    mul.f32 %c$(i), %c$(i), %w$(i);
    mul.f32 %c$(i), %c$(i), %q$(i);
#endrep
#endmacro
