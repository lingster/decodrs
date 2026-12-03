// Scalar formulas of the Inkling-2 glue kernels (kernels/inkg_*.ptx),
// written to mirror cpu_ink/math.rs operation for operation.
//
// Accuracy (f32, against the exactly rounded value):
//   TANH     relative error <= 2.5e-7 (|x| < 0.55: odd polynomial, max 6.5e-8
//            on the host model; |x| >= 0.55: 1 - 2/(2^(2|x| log2 e) + 1) with
//            ex2.approx (2 ulp) and rcp.rn; 0 and the sign are exact,
//            +-1 from |x| >= 9.01, NaN in -> NaN out)
//   SIGMOID  relative error <= 2e-7 + 6e-8 |x| (the rounding of -x log2 e
//            in the exponent grows with |x|; ex2.approx 2 ulp)
// The test `ink_glue_math_error` measures both on a sweep.

// dst = tanh(src).  a, e, t, u: .f32 scratch; p: .pred scratch.  dst may be src.
#macro TANH dst, src, a, e, t, u, p
    abs.f32 $(a), $(src);
    // large branch: 1 - 2 / (exp(2a) + 1)
    mul.f32 $(e), $(a), $(f32 2.8853900817779268);
    ex2.approx.f32 $(e), $(e);
    add.f32 $(e), $(e), $(f32 1.0);
    rcp.rn.f32 $(e), $(e);
    fma.rn.f32 $(t), $(e), $(f32 -2.0), $(f32 1.0);
    // small branch: a + a^3 P(a^2)
    mul.f32 $(e), $(a), $(a);
    fma.rn.f32 $(u), $(e), $(f32 -0.006657488644123077), $(f32 0.0213397778570652);
    fma.rn.f32 $(u), $(u), $(e), $(f32 -0.05391574651002884);
    fma.rn.f32 $(u), $(u), $(e), $(f32 0.13333159685134888);
    fma.rn.f32 $(u), $(u), $(e), $(f32 -0.3333333134651184);
    mul.f32 $(u), $(u), $(e);
    fma.rn.f32 $(u), $(u), $(a), $(a);
    setp.lt.f32 $(p), $(a), $(f32 0.55);
    selp.f32 $(t), $(u), $(t), $(p);
    copysign.f32 $(dst), $(src), $(t);
#endmacro

// dst = 1 / (1 + exp(-src)).  e: .f32 scratch.
#macro SIGMOID dst, src, e
    mul.f32 $(e), $(src), $(f32 -1.4426950408889634);
    ex2.approx.f32 $(e), $(e);
    add.f32 $(e), $(e), $(f32 1.0);
    rcp.rn.f32 $(dst), $(e);
#endmacro

// dst = cap * tanh(src * inv), inv = 1 / cap rounded (cpu: (x * (1 / b)).tanh() * b)
#macro SOFTCAP dst, src, inv, cap, a, e, t, u, p
    mul.rn.f32 $(a), $(src), $(inv);
    #TANH $(a), $(a), $(e), $(t), $(u), $(dst), $(p)
    mul.rn.f32 $(dst), $(a), $(cap);
#endmacro

// f = sum of f over the 32 lanes (butterfly 16, 8, 4, 2, 1; every lane ends
// with the same bits). r: .b32 scratch, ft: .f32 scratch.
#macro BFLY_SUM f, r, ft
#rep bs 0 5
    mov.b32 $(r), $(f);
    shfl.sync.bfly.b32 $(r), $(r), $(16 >> bs), 31, 0xffffffff;
    mov.b32 $(ft), $(r);
    add.rn.f32 $(f), $(f), $(ft);
#endrep
#endmacro
