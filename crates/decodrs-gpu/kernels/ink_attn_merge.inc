// ink_attn (kernels/ink_attn.ptx), inline: the last CTA of a tile and KV head
// merges every row's records (read with ld.cg: other CTAs wrote them). Warp w
// takes vectors w, w + 4, ...; lanes the dims 4L..4L+3. For each vector:
//   M = max(0, m_c) (lanes over chunks), den = exp(-M) + sum_c l_c e_c and
//   num = sum_c acc_c e_c in chunk order, e_c = exp(m_c - M),
//   out = num / den [* sigmoid(gate)].
    ld.param.u64 %b, [p_part];
#rep z 0 (NV + 3) / 4
    add.u32 %u, %warp, $(4 * z);
    div.u32 %d, %u, $(G);            // row in the tile
    setp.ge.u32 %p, %d, %nrow;
    @%p bra L_mg_$(z);
    shl.b32 %e, %d, 2;
    add.u32 %e, %e, %base;
    ld.shared.u32 %e, [%e + $(FL_OFF)];
    setp.eq.u32 %p, %e, 0;           // completed by another CTA
    @%p bra L_mg_$(z);
    rem.u32 %e, %u, $(G);
    mad.lo.u32 %e, %d, %nh, %e;
    add.u32 %e, %e, %rh0;            // row * n_head + head
    mov.u32 %k, %e;
    mov.u32 %j, %pos0;               // the row's position, its chunks
#rep i 1 RT
    setp.eq.u32 %p, %d, $(i);
    selp.b32 %j, %pos$(i), %j, %p;
#endrep
    add.u32 %u, %j, 1;
    sub.u32 %jc, %u, %win;
    setp.gt.u32 %p, %u, %win;
    setp.ne.u32 %q, %win, 0;
    and.pred %p, %p, %q;
    selp.b32 %jc, %jc, 0, %p;
    div.u32 %jc, %jc, %ck;
    div.u32 %nchr, %j, %ck;
    sub.u32 %nchr, %nchr, %jc;
    add.u32 %nchr, %nchr, 1;
    ld.param.u32 %u, [p_maxch];
    mul.lo.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, $(REC * 4);
    add.u64 %a, %b, %off;            // the row's first record
#if PLAIN
    mov.f32 %mx, 0fFF800000;         // no sink logit: M = max_c m_c
#else
    mov.f32 %mx, 0f00000000;
#endif
    mov.u32 %slot, %lane;
L_mgm_$(z):
    setp.ge.u32 %p, %slot, %nchr;
    @%p bra L_mgm_done_$(z);
    mul.wide.u32 %off, %slot, $(REC * 4);
    add.u64 %rowk, %a, %off;
    ld.global.cg.f32 %f, [%rowk];
    max.f32 %mx, %mx, %f;
    add.u32 %slot, %slot, 32;
    bra L_mgm_$(z);
L_mgm_done_$(z):
    #WARPMAX %mx, %d, %f
#if PLAIN
    mov.f32 %den, 0f00000000;
#else
    #EXPNEG %den, %mx
#endif
#rep x 0 4
    mov.f32 %acc$(x), 0f00000000;
#endrep
    mul.wide.u32 %off, %lane, 16;
    add.u64 %rowk, %a, %off;
    mov.u32 %slot, 0;
L_mgs_$(z):
    ld.global.cg.f32 %f, [%a];
    sub.f32 %al, %f, %mx;
    #EXP %al, %al
    ld.global.cg.f32 %f, [%a + 4];
    fma.rn.f32 %den, %f, %al, %den;
    ld.global.cg.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%rowk + 16];
#rep x 0 4
    fma.rn.f32 %acc$(x), %qf$(x), %al, %acc$(x);
#endrep
    add.u64 %a, %a, $(REC * 4);
    add.u64 %rowk, %rowk, $(REC * 4);
    add.u32 %slot, %slot, 1;
    setp.lt.u32 %p, %slot, %nchr;
    @%p bra L_mgs_$(z);
#rep x 0 4
    div.rn.f32 %acc$(x), %acc$(x), %den;
#endrep
    mul.lo.u32 %e, %k, $(HD);
    shl.b32 %u, %lane, 2;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_gate];
    setp.eq.u64 %p, %a, 0;
    @%p bra L_mgo_$(z);
    add.u64 %a, %a, %off;
    ld.global.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%a];
#rep x 0 4
    #EXPNEG %f, %qf$(x)
    add.f32 %f, %f, 0f3F800000;
    rcp.rn.f32 %f, %f;
    mul.f32 %acc$(x), %acc$(x), %f;
#endrep
L_mgo_$(z):
    ld.param.u64 %a, [p_out];
    add.u64 %a, %a, %off;
    st.global.v4.f32 [%a], {%acc0, %acc1, %acc2, %acc3};
L_mg_$(z):
#endrep
