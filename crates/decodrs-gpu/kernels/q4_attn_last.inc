// q4_attn (kernels/q4_attn.ptx), inline: after the CTA's records. A counter
// per (row, KV head, head part) = grid.y counts the CTAs done; the last one
// (it resets the counter) merges the records of its G heads in record order
// (read with ld.cg: other CTAs wrote them):
//   M = max_c m_c,  e_c = exp(m_c - M),  den = sum_c l_c e_c,
//   o = (sum_c acc_c e_c) / den * sigmoid(gate)
// Warp w takes heads w, w + 4, ...; lane L dims 8L..8L+7.
    membar.gl;
    bar.sync 0;
    setp.ne.u32 %p, %me, 0;
    @%p bra L_cnt_done;
    ld.param.u64 %a, [p_cnt];
    mov.u32 %e, %ctaid.y;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %a, %off;
    atom.global.add.u32 %d, [%a], 1;
    // CTAs of this row: ceil(ceil(nkeys / SUB) / span)
    add.u32 %u, %nkeys, $(SUB - 1);
    shr.u32 %u, %u, 7;
    ld.param.u32 %w, [p_span];
    add.u32 %u, %u, %w;
    add.u32 %u, %u, -1;
    div.u32 %u, %u, %w;
    add.u32 %u, %u, -1;
    setp.eq.u32 %q, %d, %u;
    selp.u32 %e, 1, 0, %q;
    @%q st.global.u32 [%a], 0;       // the last: reset for the next call
    st.shared.u32 [%base + $(FL_OFF)], %e;
L_cnt_done:
    bar.sync 0;
    ld.shared.u32 %e, [%base + $(FL_OFF)];
    setp.eq.u32 %p, %e, 0;
    @%p bra L_exit;
    membar.gl;
    add.u32 %u, %nkeys, $(SUB - 1);
    shr.u32 %ia, %u, 7;              // records of the row
    ld.param.u32 %u, [p_maxch];
#rep z 0 (G + 3) / 4
    add.u32 %k, %warp, $(4 * z);
    setp.ge.u32 %p, %k, $(G);
    @%p bra L_mg_$(z);
    add.u32 %k, %k, %h0;
    mad.lo.u32 %k, %t, %nh, %k;      // row * n_head + head
    mul.lo.u32 %e, %k, %u;
    mul.wide.u32 %off, %e, $(REC * 4);
    ld.param.u64 %b, [p_part];
    add.u64 %b, %b, %off;            // the first record
    mov.f32 %mx, 0fFF800000;
    mov.u32 %c, 0;
    mov.u64 %a, %b;
L_mm_$(z):
    ld.global.cg.f32 %f, [%a];
    max.f32 %mx, %mx, %f;
    add.u64 %a, %a, $(REC * 4);
    add.u32 %c, %c, 1;
    setp.lt.u32 %p, %c, %ia;
    @%p bra L_mm_$(z);
    mov.f32 %ps, 0f00000000;
#rep x 0 8
    mov.f32 %acc$(x), 0f00000000;
#endrep
    mul.wide.u32 %off, %lane, 32;
    mov.u32 %c, 0;
    mov.u64 %a, %b;
L_ms_$(z):
    ld.global.cg.f32 %f, [%a];
    sub.f32 %al, %f, %mx;
    #EXP %al, %al
    ld.global.cg.f32 %f, [%a + 4];
    fma.rn.f32 %ps, %f, %al, %ps;
    add.u64 %rowk, %a, %off;
    ld.global.cg.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%rowk + 16];
    ld.global.cg.v4.f32 {%qf4, %qf5, %qf6, %qf7}, [%rowk + 32];
#rep x 0 8
    fma.rn.f32 %acc$(x), %qf$(x), %al, %acc$(x);
#endrep
    add.u64 %a, %a, $(REC * 4);
    add.u32 %c, %c, 1;
    setp.lt.u32 %p, %c, %ia;
    @%p bra L_ms_$(z);
    // the gate: (row, head) at gate + (row * n_head + head) * stride
    ld.param.u32 %e, [p_gstride];
    mul.lo.u32 %e, %e, %k;
    shl.b32 %w, %lane, 3;
    add.u32 %e, %e, %w;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_gate];
    add.u64 %a, %a, %off;
#rep x 0 8
    div.rn.f32 %acc$(x), %acc$(x), %ps;
    ld.global.f32 %f, [%a + $(4 * x)];
    #EXPNEG %f, %f
    add.f32 %f, %f, 0f3F800000;
    rcp.rn.f32 %f, %f;
    mul.f32 %acc$(x), %acc$(x), %f;
#endrep
    mul.lo.u32 %e, %k, $(HD);
    add.u32 %e, %e, %w;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_out];
    add.u64 %a, %a, %off;
    st.global.v4.f32 [%a], {%acc0, %acc1, %acc2, %acc3};
    st.global.v4.f32 [%a + 16], {%acc4, %acc5, %acc6, %acc7};
L_mg_$(z):
#endrep
