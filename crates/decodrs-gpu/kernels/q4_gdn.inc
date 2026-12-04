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

// One row of the recurrence (kernels/q4_gdn_rec.ptx) for a pair of state
// rows, with a 2 x 8 tile per lane: 16 lanes (l16) share a pair of state
// rows, lane l16 holds columns 64 j + 4 l16 + {0..3} (j = 0, 1) of both
// (%m0..7 row 0, %m8..15 row 1), so each k^ / q^ value loaded serves two
// rows. Sums: per row (c0 + c1) + (c2 + c3), then over the 16 lanes:
// butterfly 8 exchanging the rows (a lane keeps row p8 = lane & 8 != 0),
// then 4, 2, 1. The row's d goes back to the partner lane with one shuffle.
// %pv / %po point at the lane's row p8. Uses %k0..3, %q0..3, %c0..3,
// %e0..3, %eg, %beta, %v, %d, %dn, %o, %os, %r, %ft, %p8.
#macro ROW_STEP2
    ld.shared.v2.f32 {%eg, %beta}, [%psc];
    ld.shared.f32 %v, [%pv];
#rep j 0 2
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%pk + $(256 * j)];
#rep i 0 4
    mul.f32 %m$(4*j+i), %m$(4*j+i), %eg;
    mul.f32 %m$(8+4*j+i), %m$(8+4*j+i), %eg;
#if j == 0
    mul.f32 %c$(i), %m$(4*j+i), %k$(i);
    mul.f32 %s$(i), %m$(8+4*j+i), %k$(i);
#else
    fma.rn.f32 %c$(i), %m$(4*j+i), %k$(i), %c$(i);
    fma.rn.f32 %s$(i), %m$(8+4*j+i), %k$(i), %s$(i);
#endif
#endrep
#endrep
    #PAIRSUM
    sub.f32 %d, %v, %c0;
    mul.f32 %d, %d, %beta;
    mov.b32 %r, %d;
    shfl.sync.bfly.b32 %r, %r, 8, 31, 0xffffffff;
    mov.b32 %dn, %r;
    selp.f32 %v, %dn, %d, %p8;       // d of row 0
    selp.f32 %dn, %d, %dn, %p8;      // d of row 1
#rep j 0 2
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%pk + $(256 * j)];
    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%pk + $(512 + 256 * j)];
#rep i 0 4
    fma.rn.f32 %m$(4*j+i), %v, %k$(i), %m$(4*j+i);
    fma.rn.f32 %m$(8+4*j+i), %dn, %k$(i), %m$(8+4*j+i);
#endrep
#rep i 0 4
#if j == 0
    mul.f32 %c$(i), %m$(4*j+i), %q$(i);
    mul.f32 %s$(i), %m$(8+4*j+i), %q$(i);
#else
    fma.rn.f32 %c$(i), %m$(4*j+i), %q$(i), %c$(i);
    fma.rn.f32 %s$(i), %m$(8+4*j+i), %q$(i), %s$(i);
#endif
#endrep
#endrep
    #PAIRSUM
    mul.f32 %o, %c0, %os;
    @%lead st.shared.f32 [%po], %o;
#endmacro

// %c0 = the full sum of row p8 (rows' partials in %c0..3, %s0..3).
#macro PAIRSUM
    add.f32 %c0, %c0, %c1;
    add.f32 %c2, %c2, %c3;
    add.f32 %c0, %c0, %c2;
    add.f32 %s0, %s0, %s1;
    add.f32 %s2, %s2, %s3;
    add.f32 %s0, %s0, %s2;
    selp.f32 %c1, %c0, %s0, %p8;     // sent: the other lane's row
    selp.f32 %c0, %s0, %c0, %p8;     // kept
    mov.b32 %r, %c1;
    shfl.sync.bfly.b32 %r, %r, 8, 31, 0xffffffff;
    mov.b32 %ft, %r;
    add.f32 %c0, %c0, %ft;
#rep rs_s 0 3
    mov.b32 %r, %c0;
    shfl.sync.bfly.b32 %r, %r, $(4 >> rs_s), 31, 0xffffffff;
    mov.b32 %ft, %r;
    add.f32 %c0, %c0, %ft;
#endrep
#endmacro
