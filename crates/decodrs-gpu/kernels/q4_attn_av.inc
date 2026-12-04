// q4_attn (kernels/q4_attn.ptx), inline: acc = acc * alpha + sum_j p_j V_j for
// the sub-block. Warp w takes entries 32w .. 32w + 31 (8 at a time, their
// loads together), lane L dims 8L..8L+7 of every vector. Entries past ib
// have p = 0 and the row of entry ib: they add exactly 0.
#rep v 0 G
    ld.shared.f32 %al, [%base + $(STA_OFF + v * 4)];
#rep x 0 8
    mul.f32 %acc$(v * 8 + x), %acc$(v * 8 + x), %al;
#endrep
#endrep
    mul.wide.u32 %off, %lane, 16;
    add.u64 %rowk, %vb, %off;
#rep bt 0 4
    mad.lo.u32 %k, %warp, 32, $(bt * 8);
    add.u32 %i, %jsb, %k;
    setp.gt.u32 %p, %i, %ib;
    @%p bra L_av_$(bt);
    shl.b32 %e, %k, 3;
    add.u32 %e, %e, %base;
#rep z 0 8
    ld.shared.u64 %off, [%e + $(AD_OFF + 8 * z)];
    add.u64 %a, %rowk, %off;
    ld.global.v4.u32 {%kw$(4 * z), %kw$(4 * z + 1), %kw$(4 * z + 2), %kw$(4 * z + 3)}, [%a];
#endrep
    shl.b32 %e, %k, 2;
    add.u32 %e, %e, %base;
#rep z 0 8
#rep x 0 4
    mov.b32 {%hl, %hh}, %kw$(4 * z + x);
    cvt.f32.f16 %kf$(2 * x), %hl;
    cvt.f32.f16 %kf$(2 * x + 1), %hh;
#endrep
#rep v 0 G
    ld.shared.f32 %f, [%e + $(SC_OFF + v * SUB * 4 + 4 * z)];
#rep x 0 8
    fma.rn.f32 %acc$(v * 8 + x), %f, %kf$(x), %acc$(v * 8 + x);
#endrep
#endrep
#endrep
L_av_$(bt):
#endrep
