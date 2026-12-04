// q4g_tcv_down's end (warp 0, the group sum in acc): one group -> the
// epilogue; several -> part, the last CTA of the tile adds the groups in
// order (from the first) and runs the epilogue. Element (j, e): output
// o0 + g8 + 8 (e / 2), row t0 + 8 j + 2 tig + e % 2.
    ld.param.f32 %inv, [p_inv];
    setp.eq.u32 %p, %ng, 1;
    @%p bra L_epi;
    ld.param.u64 %pa64, [p_part];
#rep j 0 NT
#rep e 0 4
    add.u32 %row, %o0, %g8;
    add.u32 %row, %row, $(8 * (e / 2));
    mad.lo.u32 %col, %tig, 2, $(8 * j + e % 2);
    add.u32 %col, %col, %t0;
    setp.lt.u32 %p, %row, %nout;
    setp.lt.and.u32 %p, %col, %nr, %p;
    mad.lo.u32 %c, %gi, %nr, %col;
    mad.lo.u32 %c, %c, %nout, %row;
    mul.wide.u32 %a, %c, 4;
    add.u64 %a, %a, %pa64;
    @%p st.global.cg.f32 [%a], %acc$(4*j+e);
#endrep
#endrep
    membar.gl;
    bar.warp.sync 0xffffffff;
    setp.ne.u32 %p, %lane, 0;
    @%p bra L_cw;
    ld.param.u64 %a, [p_cnt];
    mov.u32 %u, %nctaid.x;
    mov.u32 %c, %ctaid.x;
    mad.lo.u32 %c, %rt, %u, %c;
    mul.wide.u32 %pa64, %c, 4;
    add.u64 %a, %a, %pa64;
    atom.global.add.u32 %c, [%a], 1;
    sub.u32 %u, %ng, 1;
    setp.eq.u32 %p, %c, %u;
    selp.u32 %c, 1, 0, %p;
    st.shared.u32 [$(NAME)_last], %c;
    @%p st.global.u32 [%a], 0;
L_cw:
    bar.warp.sync 0xffffffff;
    ld.shared.u32 %c, [$(NAME)_last];
    setp.eq.u32 %p, %c, 0;
    @%p bra L_end;
    membar.gl;
    ld.param.u64 %pa64, [p_part];
    mul.lo.u32 %c, %nr, %nout;
    mul.wide.u32 %wst, %c, 4;
#rep j 0 NT
#rep e 0 4
    add.u32 %row, %o0, %g8;
    add.u32 %row, %row, $(8 * (e / 2));
    mad.lo.u32 %col, %tig, 2, $(8 * j + e % 2);
    add.u32 %col, %col, %t0;
    setp.lt.u32 %p, %row, %nout;
    setp.lt.and.u32 %p, %col, %nr, %p;
    @!%p bra L_g$(j)_$(e);
    mad.lo.u32 %c, %col, %nout, %row;
    mul.wide.u32 %a, %c, 4;
    add.u64 %a, %a, %pa64;
    ld.global.cg.f32 %acc$(4*j+e), [%a];
    mov.u32 %u, 1;
L_gs$(j)_$(e):
    setp.ge.u32 %q, %u, %ng;
    @%q bra L_g$(j)_$(e);
    add.u64 %a, %a, %wst;
    ld.global.cg.f32 %f, [%a];
    add.rn.f32 %acc$(4*j+e), %acc$(4*j+e), %f;
    add.u32 %u, %u, 1;
    bra L_gs$(j)_$(e);
L_g$(j)_$(e):
#endrep
#endrep
L_epi:
#rep j 0 NT
#rep e 0 4
    add.u32 %row, %o0, %g8;
    add.u32 %row, %row, $(8 * (e / 2));
    mad.lo.u32 %col, %tig, 2, $(8 * j + e % 2);
    add.u32 %col, %col, %t0;
    setp.lt.u32 %p, %row, %nout;
    setp.lt.and.u32 %p, %col, %nr, %p;
    @!%p bra L_e$(j)_$(e);
    mul.rn.f32 %res, %acc$(4*j+e), %inv;
    setp.lt.u32 %q, %row, %rank;
    @!%q bra L_ei$(j)_$(e);
    ld.param.u32 %c, [p_raw];
    setp.ne.u32 %p, %c, 0;
    @%p bra L_es$(j)_$(e);
    mov.f32 %f, %res;
    #SILU %res, %f, %e
L_es$(j)_$(e):
    ld.param.u64 %a, [p_lo];
    mad.lo.u32 %c, %col, %rank, %row;
    bra L_est$(j)_$(e);
L_ei$(j)_$(e):
    ld.param.u64 %a, [p_inj];
    sub.u32 %u, %nout, %rank;
    sub.u32 %c, %row, %rank;
    mad.lo.u32 %c, %col, %u, %c;
L_est$(j)_$(e):
    mul.wide.u32 %wst, %c, 4;
    add.u64 %a, %a, %wst;
    st.global.f32 [%a], %res;
L_e$(j)_$(e):
#endrep
#endrep
