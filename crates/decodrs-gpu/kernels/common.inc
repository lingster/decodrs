// Shared macros for the hand-written PTX kernels (expanded by build.rs).

// reg = ctaid.x * ntid.x + tid.x   (flat 1D thread index)
#macro GIDX reg, tmp
    mov.u32 $(reg), %ctaid.x;
    mov.u32 $(tmp), %ntid.x;
    mul.lo.u32 $(reg), $(reg), $(tmp);
    mov.u32 $(tmp), %tid.x;
    add.u32 $(reg), $(reg), $(tmp);
#endmacro

// dst = exp(-src)  via 2^(-src*log2(e)); ex2.approx is within 2 ulp
#macro EXPNEG dst, src
    mul.f32 $(dst), $(src), $(f32 -1.4426950408889634);
    ex2.approx.f32 $(dst), $(dst);
#endmacro

// dst = exp(src)
#macro EXP dst, src
    mul.f32 $(dst), $(src), $(f32 1.4426950408889634);
    ex2.approx.f32 $(dst), $(dst);
#endmacro

// f = sum of f over the 32 lanes of the warp (butterfly, fixed order).
// r (.b32) and ft (.f32) are scratch.
#macro WARPSUM f, r, ft
#rep ws_s 0 5
    mov.b32 $(r), $(f);
    shfl.sync.bfly.b32 $(r), $(r), $(16 >> ws_s), 31, 0xffffffff;
    mov.b32 $(ft), $(r);
    add.f32 $(f), $(f), $(ft);
#endrep
#endmacro

// f = max of f over the 32 lanes of the warp
#macro WARPMAX f, r, ft
#rep ws_s 0 5
    mov.b32 $(r), $(f);
    shfl.sync.bfly.b32 $(r), $(r), $(16 >> ws_s), 31, 0xffffffff;
    mov.b32 $(ft), $(r);
    max.f32 $(f), $(f), $(ft);
#endrep
#endmacro
