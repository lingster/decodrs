// q4_prep (kernels/q4_prep.ptx), inline: y = rope_rp(x / sqrt(mean(x^2) + eps) * g)
// for the thread's two elements. Every thread runs it (one CTA barrier).
// Sum of squares: f32 squares, f64 sums: the pair, the warp (butterfly: every
// lane gets the same bits), then the warps of the vector ((w0 + w1) + (w2 + w3)
// for 256 elements, w0 + w1 / w2 + w3 for the two 128-element vectors).
    mul.rn.f32 %f, %x0, %x0;
    cvt.f64.f32 %d0, %f;
    mul.rn.f32 %f, %x1, %x1;
    cvt.f64.f32 %d1, %f;
    add.rn.f64 %ss, %d0, %d1;
#rep k 0 5
    mov.b64 {%lo, %hi}, %ss;
    shfl.sync.bfly.b32 %lo, %lo, $(16 >> k), 31, 0xffffffff;
    shfl.sync.bfly.b32 %hi, %hi, $(16 >> k), 31, 0xffffffff;
    mov.b64 %dt, {%lo, %hi};
    add.rn.f64 %ss, %ss, %dt;
#endrep
    mov.u32 %e, q4_prep_sm;
    shl.b32 %u, %warp, 3;
    add.u32 %u, %u, %e;
    setp.eq.u32 %p, %lane, 0;
    @%p st.shared.f64 [%u], %ss;
    bar.sync 0;
    @%half bra L_nr_half;
    ld.shared.v2.f64 {%d0, %d1}, [%e];
    add.rn.f64 %ss, %d0, %d1;
    ld.shared.v2.f64 {%d0, %d1}, [%e + 16];
    add.rn.f64 %dt, %d0, %d1;
    add.rn.f64 %ss, %ss, %dt;
    div.rn.f64 %ss, %ss, 0d4070000000000000;
    bra L_nr_mean;
L_nr_half:
    shr.u32 %u, %me, 6;
    shl.b32 %u, %u, 4;
    add.u32 %u, %u, %e;
    ld.shared.v2.f64 {%d0, %d1}, [%u];
    add.rn.f64 %ss, %d0, %d1;
    div.rn.f64 %ss, %ss, 0d4060000000000000;
L_nr_mean:
    cvt.rn.f32.f64 %f, %ss;
    ld.param.f32 %eps, [p_eps];
    add.rn.f32 %f, %f, %eps;
    sqrt.rn.f32 %f, %f;
    div.rn.f32 %sc, 0f3F800000, %f;
    mul.rn.f32 %y0, %x0, %sc;
    mul.rn.f32 %y0, %y0, %g0;
    mul.rn.f32 %y1, %x1, %sc;
    mul.rn.f32 %y1, %y1, %g1;
    // RoPE: elements 0..63 are threads li < 32 (a whole warp); pair (e, e + 32)
    // is lanes (l, l ^ 16); pair i uses (cos, sin) at rope[rp][i]
    setp.ge.u32 %p, %li, 32;
    @%p bra L_nr_done;
    shfl.sync.bfly.b32 %z0, %y0, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %z1, %y1, 16, 31, 0xffffffff;
    ld.param.u64 %a, [p_rope];
    mul.wide.u32 %off, %rp, 256;
    add.u64 %a, %a, %off;
    and.b32 %u, %li, 15;
    mul.wide.u32 %off, %u, 16;
    add.u64 %a, %a, %off;
    ld.global.v4.f32 {%c0, %s0, %c1, %s1}, [%a];
    setp.ge.u32 %p, %li, 16;
    @%p bra L_nr_hi;
    mul.rn.f32 %x0, %y0, %c0;
    mul.rn.f32 %f, %z0, %s0;
    sub.rn.f32 %y0, %x0, %f;
    mul.rn.f32 %x1, %y1, %c1;
    mul.rn.f32 %f, %z1, %s1;
    sub.rn.f32 %y1, %x1, %f;
    bra L_nr_done;
L_nr_hi:
    mul.rn.f32 %x0, %z0, %s0;
    mul.rn.f32 %f, %y0, %c0;
    add.rn.f32 %y0, %x0, %f;
    mul.rn.f32 %x1, %z1, %s1;
    mul.rn.f32 %f, %y1, %c1;
    add.rn.f32 %y1, %x1, %f;
L_nr_done:
