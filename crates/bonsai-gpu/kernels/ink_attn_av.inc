// ink_attn (kernels/ink_attn.ptx), inline: acc = acc * alpha + sum_j p_j V_j
// for the sub-block. Warp w takes keys 32w .. 32w + 31 (8 at a time, their
// loads together), lane L dims 4L..4L+3 of every vector. Keys outside the
// tile have p = 0 and a valid row (clamped offset): they add exactly 0.
#rep i 0 RT
    @!%rv$(i) bra L_rs_$(i);
#rep hh 0 G
    ld.shared.f32 %al, [%base + $(STA_OFF + (i * G + hh) * 4)];
#rep x 0 4
    mul.f32 %acc$((i * G + hh) * 4 + x), %acc$((i * G + hh) * 4 + x), %al;
#endrep
#endrep
L_rs_$(i):
#endrep
    mul.wide.u32 %off, %lane, 8;
    add.u64 %rowk, %vb, %off;
#rep bt 0 4
    mad.lo.u32 %k, %warp, 32, $(bt * 8);
    add.u32 %j, %jsb, %k;
    add.u32 %u, %j, 7;
    setp.lt.u32 %p, %u, %ja;
    setp.gt.u32 %q, %j, %jb;
    or.pred %p, %p, %q;
    @%p bra L_av_$(bt);
    shl.b32 %e, %k, 3;
    add.u32 %e, %e, %base;
#rep z 0 8
    ld.shared.u64 %off, [%e + $(AD_OFF + 8 * z)];
    add.u64 %a, %rowk, %off;
    ld.global.v2.u32 {%kw$(2 * z), %kw$(2 * z + 1)}, [%a];
#endrep
    shl.b32 %e, %k, 2;
    add.u32 %e, %e, %base;
#rep z 0 8
    mov.b32 {%hl, %hh}, %kw$(2 * z);
    cvt.f32.f16 %kf0, %hl;
    cvt.f32.f16 %kf1, %hh;
    mov.b32 {%hl, %hh}, %kw$(2 * z + 1);
    cvt.f32.f16 %kf2, %hl;
    cvt.f32.f16 %kf3, %hh;
#rep i 0 RT
    @!%rv$(i) bra L_avr_$(bt)_$(z)_$(i);
#rep hh 0 G
    ld.shared.f32 %f, [%e + $(SC_OFF + (i * G + hh) * SUB * 4 + 4 * z)];
#rep x 0 4
    fma.rn.f32 %acc$((i * G + hh) * 4 + x), %f, %kf$(x), %acc$((i * G + hh) * 4 + x);
#endrep
#endrep
L_avr_$(bt)_$(z)_$(i):
#endrep
#endrep
L_av_$(bt):
#endrep
