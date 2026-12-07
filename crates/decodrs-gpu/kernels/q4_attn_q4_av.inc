// q4_attn_q4: acc = acc * alpha + sum_j p_j V_j reading planar Q4_0 V rows.
// Lane L handles dims 8L..8L+7: 1 u32 (4 bytes) at +4L, 1 f16 scale at +128 + 2*(L>>2).
#rep v 0 G
    ld.shared.f32 %al, [%base + $(STA_OFF + v * 4)];
#rep x 0 8
    mul.f32 %acc$(v * 8 + x), %acc$(v * 8 + x), %al;
#endrep
#endrep
    mul.wide.u32 %vnoff, %lane, 4;
    add.u64 %vnoff, %vb, %vnoff;
    shr.u32 %u, %lane, 2;
    shl.b32 %u, %u, 1;
    add.u32 %u, %u, 128;
    cvt.u64.u32 %vsoff, %u;
    add.u64 %vsoff, %vb, %vsoff;
#rep bt 0 4
    mad.lo.u32 %k, %warp, 32, $(bt * 8);
    add.u32 %i, %jsb, %k;
    setp.gt.u32 %p, %i, %ib;
    @%p bra L_av_$(bt);
    shl.b32 %e, %k, 3;
    add.u32 %e, %e, %base;
#rep z 0 8
    ld.shared.u64 %off, [%e + $(AD_OFF + 8 * z)];
    add.u64 %a, %vnoff, %off;
    ld.global.u32 %kw$(z), [%a];
    add.u64 %b, %vsoff, %off;
    ld.global.u16 %vh$(z), [%b];
#endrep
    shl.b32 %e, %k, 2;
    add.u32 %e, %e, %base;
#rep z 0 8
    cvt.f32.f16 %sc, %vh$(z);
#rep x 0 8
    bfe.u32 %d, %kw$(z), $(4 * x), 4;
    cvt.rn.f32.u32 %kf$(x), %d;
    sub.rn.f32 %kf$(x), %kf$(x), 0f41000000;
#endrep
#rep v 0 G
    ld.shared.f32 %f, [%e + $(SC_OFF + v * SUB * 4 + 4 * z)];
    mul.f32 %f, %f, %sc;
#rep x 0 8
    fma.rn.f32 %acc$(v * 8 + x), %f, %kf$(x), %acc$(v * 8 + x);
#endrep
#endrep
#endrep
L_av_$(bt):
#endrep
