// Macros shared by the K-quant mat-vec kernels (kq.ptx: column chunks plus a
// reduce launch; kq_rows.ptx: whole rows in one CTA). See kq.ptx for the
// device format and the arithmetic. The including entry declares the
// registers: %wa<12>, %wb<12>, %h<5>, %qh<8>, %t, %u, %e (b32), %xb (b32,
// the activation buffer in shared memory: [256 * NT] activations, then the
// sub-block sums), %wp (b64, the lane's cell pointer), %acc<NT>, %g<NT>,
// %x<NT>, %fq, %fs, %fm, %d, %ndmin (f32).

// g_t += fq * x[col][t] for all columns
#macro KQ_MAC NT, col
#if NT == 1
    ld.shared.f32 %x0, [%xb + $(col * 4)];
    fma.rn.f32 %g0, %fq, %x0, %g0;
#endif
#if NT == 2
    ld.shared.v2.f32 {%x0, %x1}, [%xb + $(col * 8)];
    fma.rn.f32 %g0, %fq, %x0, %g0;
    fma.rn.f32 %g1, %fq, %x1, %g1;
#endif
#if NT == 8
    ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%xb + $(col * 32)];
    ld.shared.v4.f32 {%x4, %x5, %x6, %x7}, [%xb + $(col * 32 + 16)];
#rep mt 0 8
    fma.rn.f32 %g$(mt), %fq, %x$(mt), %g$(mt);
#endrep
#endif
#endmacro

// plane (word index in the block) of register i of quarter qt
#macro KQ_PLANE FMT, qt, i
#if FMT == 4
#def PL $(4 + 8 * qt + i)
#endif
#if FMT == 5
#def PL $(12 + 8 * qt + i)
#endif
#if FMT == 6
#if i < 4
#def PL $((qt / 2) * 16 + (qt % 2) * 4 + i)
#else
#if i < 8
#def PL $((qt / 2) * 16 + 8 + (qt % 2) * 4 + i - 4)
#else
#def PL $(32 + (qt / 2) * 8 + (qt % 2) * 4 + i - 8)
#endif
#endif
#endif
#endmacro

// issue the plane loads of quarter qt into register set `set`
#macro KQ_LOADQ FMT, set, qt
#rep li 0 $(8 + 4 * (FMT == 6))
    #KQ_PLANE $(FMT), $(qt), $(li)
    ld.global.nc.u32 $(set)$(li), [%wp + $(PL * 128)];
#endrep
#endmacro

// header words of the block: Q4_K d|dmin and scales (words 0..3), Q5_K also
// qh (words 4..11), Q6_K the 16 scales and d (words 48..52)
#macro KQ_LOADH FMT
#if FMT == 6
#rep li 0 5
    ld.global.nc.u32 %h$(li), [%wp + $((48 + li) * 128)];
#endrep
#else
#rep li 0 4
    ld.global.nc.u32 %h$(li), [%wp + $(li * 128)];
#endrep
#endif
#if FMT == 5
#rep li 0 8
    ld.global.nc.u32 %qh$(li), [%wp + $((4 + li) * 128)];
#endrep
#endif
#endmacro

// Q4_K / Q5_K sub-block j: %fs = d * sc_j, %fm = -dmin * m_j. Byte i of
// `scales` is byte i%4 of header word 1 + i/4.
#macro KQ_SCMIN j
#if j < 4
    bfe.u32 %t, %h$(1 + j / 4), $(8 * (j % 4)), 6;
    bfe.u32 %u, %h$(1 + (j + 4) / 4), $(8 * ((j + 4) % 4)), 6;
#else
    bfe.u32 %t, %h$(1 + (j + 4) / 4), $(8 * ((j + 4) % 4)), 4;
    bfe.u32 %u, %h$(1 + (j - 4) / 4), $(8 * ((j - 4) % 4) + 6), 2;
    shl.b32 %u, %u, 4;
    or.b32 %t, %t, %u;
    bfe.u32 %u, %h$(1 + (j + 4) / 4), $(8 * ((j + 4) % 4) + 4), 4;
    bfe.u32 %e, %h$(1 + j / 4), $(8 * (j % 4) + 6), 2;
    shl.b32 %e, %e, 4;
    or.b32 %u, %u, %e;
#endif
    cvt.rn.f32.u32 %fs, %t;
    mul.f32 %fs, %fs, %d;
    cvt.rn.f32.u32 %fm, %u;
    mul.f32 %fm, %fm, %ndmin;
#endmacro

// dst = (src's bit field at `from`, masked) moved to bit `to`
#macro KQ_FIELD dst, src, from, to, mask
#if from < to
    shl.b32 $(dst), $(src), $(to - from);
#else
    shr.u32 $(dst), $(src), $(from - to);
#endif
    and.b32 $(dst), $(dst), $(mask);
#endmacro

// the 64 columns of quarter qt from register set `set`
#macro KQ_QUARTER FMT, NT, set, qt
#if FMT == 6
#rep v 0 4
#rep tt 0 NT
    mov.f32 %g$(tt), 0f00000000;
#endrep
#rep wi 0 4
#rep ki 0 4
    // 64 + q as an f32 bit pattern (no int -> float convert): the 6 code
    // bits dropped into the mantissa of 64.0
    #KQ_FIELD %t, $(set)$(4 * (v % 2) + wi), $(8 * ki + 4 * (v / 2)), 17, 0x001E0000
    #KQ_FIELD %u, $(set)$(8 + wi), $(8 * ki + 2 * v), 21, 0x00600000
    or.b32 %t, %t, %u;
    or.b32 %t, %t, 0x42800000;
    mov.b32 %fq, %t;
    #KQ_MAC $(NT), $((qt / 2) * 128 + v * 32 + (qt % 2) * 16 + wi * 4 + ki)
#endrep
#endrep
    // scale of group (qt/2)*8 + qt%2 + 2v
    bfe.s32 %t, %h$(((qt / 2) * 8 + (qt % 2) + 2 * v) / 4), $(8 * (((qt / 2) * 8 + (qt % 2) + 2 * v) % 4)), 8;
    cvt.rn.f32.s32 %fs, %t;
    mul.f32 %fs, %fs, %d;
    // sum (q - 32) x = sum (64 + q) x - 96 S, S = the group's sum of x
#rep tt 0 NT
    ld.shared.f32 %x0, [%xb + $(1024 * NT + (((qt / 2) * 8 + (qt % 2) + 2 * v) * NT + tt) * 4)];
    fma.rn.f32 %g$(tt), %x0, $(f32 -96.0), %g$(tt);
    fma.rn.f32 %acc$(tt), %fs, %g$(tt), %acc$(tt);
#endrep
#endrep
#else
#rep sb 0 2
#rep tt 0 NT
    mov.f32 %g$(tt), 0f00000000;
#endrep
#rep wi 0 8
#rep ki 0 4
    // the code as a float without an int -> float convert (2.4 SM-cycles
    // per weight went there): its bits dropped into the mantissa of 16.0
    // (Q5_K: 32.0) give 16 + q exactly; the bias leaves with the S_j term
#if FMT == 4
    #KQ_FIELD %t, $(set)$(wi), $(8 * ki + 4 * sb), 19, 0x00780000
    or.b32 %t, %t, 0x41800000;
#else
    #KQ_FIELD %t, $(set)$(wi), $(8 * ki + 4 * sb), 18, 0x003C0000
    #KQ_FIELD %u, %qh$(wi), $(8 * ki + 2 * qt + sb), 22, 0x00400000
    or.b32 %t, %t, %u;
    or.b32 %t, %t, 0x42000000;
#endif
    mov.b32 %fq, %t;
    #KQ_MAC $(NT), $(qt * 64 + sb * 32 + wi * 4 + ki)
#endrep
#endrep
    #KQ_SCMIN $(2 * qt + sb)
    // sum (q + B) x = sum q x + B S_j:  fm <- fm - B fs
#if FMT == 4
    fma.rn.f32 %fm, %fs, $(f32 -16.0), %fm;
#else
    fma.rn.f32 %fm, %fs, $(f32 -32.0), %fm;
#endif
#rep tt 0 NT
    fma.rn.f32 %acc$(tt), %fs, %g$(tt), %acc$(tt);
    ld.shared.f32 %x0, [%xb + $(1024 * NT + ((2 * qt + sb) * NT + tt) * 4)];
    fma.rn.f32 %acc$(tt), %fm, %x0, %acc$(tt);
#endrep
#endrep
#endif
#endmacro

// x <- rint(x * (127 / amax)) * (amax / 127), amax = max |x| over the warp's
// 32 lanes; unchanged when amax is not > 0 (g4_round_q8, gemma_fused.ptx)
#macro KQ_ROUND8 x, m, id, d, f, r, ft, p
    abs.f32 $(m), $(x);
    #WARPMAX $(m), $(r), $(ft)
    setp.gt.f32 $(p), $(m), 0f00000000;
    div.rn.f32 $(id), $(f32 127.0), $(m);
    div.rn.f32 $(d), $(m), $(f32 127.0);
    mul.rn.f32 $(f), $(x), $(id);
    cvt.rni.f32.f32 $(f), $(f);
    mul.rn.f32 $(f), $(f), $(d);
    selp.f32 $(x), $(f), $(x), $(p);
#endmacro

