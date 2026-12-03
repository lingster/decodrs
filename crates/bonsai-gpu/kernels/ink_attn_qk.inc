// ink_attn (kernels/ink_attn.ptx), inline: scores of sub-block jsb. Thread me
// takes key j = jsb + me: its pool offset -> shared (clamped into the tile's
// [ja, jb], so every row any thread reads is one the tile may see), its K row
// (two halves of 64 dims, all loads of a half in flight), the dot products
// with the tile's vectors (dims in order), and
//   s = dot * scale + (bias(p_i - j) - sink)   or -inf outside [lo_i, p_i].
    add.u32 %j, %jsb, %me;
    setp.ge.u32 %inr, %j, %ja;
    setp.le.u32 %p, %j, %jb;
    and.pred %inr, %inr, %p;
    max.u32 %jc, %j, %ja;
    min.u32 %jc, %jc, %jb;
    ld.param.u32 %u, [p_prows];
    div.u32 %e, %jc, %u;
    rem.u32 %d, %jc, %u;
    ld.param.u32 %u, [p_wrap];
    @%wr rem.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %tbl, %off;
    ld.global.u32 %e, [%a];
    cvt.u64.u32 %off, %e;
    mul.lo.u64 %off, %off, %bb;
    mul.wide.u32 %b, %d, %rr;
    add.u64 %off, %off, %b;
    shl.b32 %e, %me, 3;
    add.u32 %e, %e, %base;
    st.shared.u64 [%e + $(AD_OFF)], %off;
    add.u64 %rowk, %kb, %off;
#rep z 0 NV
    mov.f32 %dt$(z), 0f00000000;
#endrep
#rep hf 0 2
#rep u 0 8
    ld.global.v4.u32 {%kw$(4 * u), %kw$(4 * u + 1), %kw$(4 * u + 2), %kw$(4 * u + 3)}, [%rowk + $(hf * 128 + u * 16)];
#endrep
    // ptxas may not sink the loads past a fence: they stay one batch
    fence.cta;
#rep u 0 8
#rep z 0 4
    mov.b32 {%hl, %hh}, %kw$(4 * u + z);
    cvt.f32.f16 %kf$(2 * z), %hl;
    cvt.f32.f16 %kf$(2 * z + 1), %hh;
#endrep
#rep i 0 RT
    @!%rv$(i) bra L_qk_$(hf)_$(u)_$(i);
#rep hh 0 G
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%base + $(QS_OFF + (i * G + hh) * HD * 4 + (hf * 64 + u * 8) * 4)];
    ld.shared.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%base + $(QS_OFF + (i * G + hh) * HD * 4 + (hf * 64 + u * 8) * 4 + 16)];
#rep z 0 8
    fma.rn.f32 %dt$(i * G + hh), %qf$(z), %kf$(z), %dt$(i * G + hh);
#endrep
#endrep
L_qk_$(hf)_$(u)_$(i):
#endrep
#endrep
#endrep
    shl.b32 %w, %me, 2;
    add.u32 %w, %w, %base;
#rep i 0 RT
    @!%rv$(i) bra L_sc_$(i);
    setp.ge.u32 %p, %j, %lo$(i);
    setp.le.u32 %q, %j, %pos$(i);
    and.pred %p, %p, %q;
    and.pred %p, %p, %inr;
    sub.u32 %d, %pos$(i), %jc;
    setp.lt.u32 %q, %d, %ext;
    and.pred %q, %q, %p;
#rep hh 0 G
    mov.f32 %bs$(hh), 0f00000000;
#endrep
    @!%q bra L_nb_$(i);
    ld.param.u64 %a, [p_relb];
    mul.wide.u32 %off, %d, $(NREL * 4);
    add.u64 %a, %a, %off;
    ld.global.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%a];
    ld.global.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%a + 16];
    ld.global.v4.f32 {%kf0, %kf1, %kf2, %kf3}, [%a + 32];
    ld.global.v4.f32 {%kf4, %kf5, %kf6, %kf7}, [%a + 48];
#rep hh 0 G
#rep z 0 8
    ld.shared.f32 %f, [%base + $(RS_OFF + ((i * G + hh) * NREL + z) * 4)];
    fma.rn.f32 %bs$(hh), %f, %qf$(z), %bs$(hh);
#endrep
#rep z 0 8
    ld.shared.f32 %f, [%base + $(RS_OFF + ((i * G + hh) * NREL + 8 + z) * 4)];
    fma.rn.f32 %bs$(hh), %f, %kf$(z), %bs$(hh);
#endrep
#endrep
L_nb_$(i):
#rep hh 0 G
    ld.shared.f32 %f, [%base + $(SK_OFF + (i * G + hh) * 4)];
    sub.f32 %x, %bs$(hh), %f;
    mul.f32 %f, %dt$(i * G + hh), %scale;
    add.f32 %f, %f, %x;
    selp.f32 %f, %f, 0fFF800000, %p;
    st.shared.f32 [%w + $(SC_OFF + (i * G + hh) * SUB * 4)], %f;
#endrep
L_sc_$(i):
#endrep
