// q4_score (kernels/q4_score_body.inc), inline: pool j's f16 key (the block of
// its first position j * ratio of sequence s), two halves of 64 dims with the
// loads of a half in flight together; per row of the tile with a selection,
// IH fma chains in dim order; then the rows that see pool j store
// ((0 + relu(d_0)) + relu(d_1) + ...) * inv.
    ld.param.u32 %e, [p_tstride];
    mul.lo.u32 %e, %e, %s;
    mul.lo.u32 %pj, %j, %ratio;
    ld.param.u32 %prows, [p_prows];
    div.u32 %u, %pj, %prows;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_table];
    add.u64 %a, %a, %off;
    ld.global.u32 %e, [%a];
    cvt.u64.u32 %row, %e;
    ld.param.u64 %off, [p_bb];
    mul.lo.u64 %row, %row, %off;
    rem.u32 %u, %pj, %prows;
    div.u32 %u, %u, %ratio;
    mul.wide.u32 %off, %u, $(IHD * 2);
    add.u64 %row, %row, %off;
    ld.param.u64 %a, [p_obase];
    add.u64 %row, %row, %a;
#rep z 0 RT * IH
    mov.f32 %acc$(z), 0f00000000;
#endrep
#rep hf 0 2
#rep u 0 8
    ld.global.v4.u32 {%kw$(4 * u), %kw$(4 * u + 1), %kw$(4 * u + 2), %kw$(4 * u + 3)}, [%row + $(hf * 128 + u * 16)];
#endrep
    fence.cta;
#rep u 0 8
#rep z 0 4
    mov.b32 {%hl, %hh}, %kw$(4 * u + z);
    cvt.f32.f16 %kf$(2 * z), %hl;
    cvt.f32.f16 %kf$(2 * z + 1), %hh;
#endrep
#rep i 0 RT
    @!%rv$(i) bra L_d$(hf)_$(u)_$(i);
#rep h 0 IH
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%base + $(((i * IH + h) * IHD + hf * 64 + u * 8) * 4)];
    ld.shared.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%base + $(((i * IH + h) * IHD + hf * 64 + u * 8) * 4 + 16)];
#rep z 0 8
    fma.rn.f32 %acc$(i * IH + h), %qf$(z), %kf$(z), %acc$(i * IH + h);
#endrep
#endrep
L_d$(hf)_$(u)_$(i):
#endrep
#endrep
#endrep
    ld.param.f32 %inv, [p_inv];
    ld.param.u32 %u, [p_scs];
    ld.param.u64 %a, [p_sc];
#rep i 0 RT
    // row t0 + i sees pool j: j < (p0 + i + 1) / ratio
    add.u32 %e, %p0, $(i + 1);
    div.u32 %e, %e, %ratio;
    setp.lt.u32 %p, %j, %e;
    and.pred %p, %p, %rv$(i);
    mov.f32 %sc, 0f00000000;
#rep h 0 IH
    max.f32 %f, %acc$(i * IH + h), 0f00000000;
    add.rn.f32 %sc, %sc, %f;
#endrep
    mul.rn.f32 %sc, %sc, %inv;
    add.u32 %e, %t0, $(i);
    mad.lo.u32 %e, %e, %u, %j;
    mul.wide.u32 %off, %e, 4;
    add.u64 %off, %a, %off;
    @%p st.global.f32 [%off], %sc;
#endrep
