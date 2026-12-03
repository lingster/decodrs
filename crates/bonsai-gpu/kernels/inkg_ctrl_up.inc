// inkg_ctrl_up[_s] (included by inkg_ctrl.ptx; see its header).
//
// $(NAME)(cur, cs, msg, ms, gain, forget, g, n, rank, out, post, peps, nrows,
//         part, cnt) for up to CMAX controllers (inkg_ctrl.ptx): grid
// (CMAX x n / 32, rows / RT), CTA of 4 warps = 32 channels of the tile's
// RT rows of one controller; rank <= 128, rank % 4 == 0.
//
// Lanes 4c .. 4c+3 of a warp share channel c: lane quarter q takes
// k in [q kq, q kq + kq), kq = 4 ceil(rank / 16) (the four lanes read 256
// contiguous bytes of a gain / forget row). Per row: a_q = fma chain over
// its k ascending; gn = (((0 + a_0) + a_1) + a_2) + a_3 (likewise fg).
// cpu: y = (cur - tanh(fg) cur) + tanh(gn) msg; lane q = 0 stores it.
// With post: the CTA's sum of y^2 per row (warp butterfly, warps in order)
// goes to part[t][cta]; the last CTA of the row tile (atomic count in cnt,
// reset by it) totals a row as: lane l sums part[l], part[l + 32], ... in
// order, then a butterfly; and rescales the tile's rows in place.

#def UK 4
#def EL 9
.shared .align 16 .f32 cu_g[$(8 * 128)];
.shared .align 16 .f32 cu_red[$(4 * 8)];
.shared .align 16 .f32 cu_sc[8];
.shared .u32 cu_last;

#macro CTRL_UP NAME
.visible .entry $(NAME)(
    .param .u32 p_n, .param .u32 p_rank, .param .f32 p_peps, .param .u32 p_nrows,
    .param .u64 p_g, .param .u64 p_part, .param .u64 p_cnt, .param .u32 p_bpc
#rep j 0 CMAX
    , .param .u64 p_cur$(j), .param .u64 p_msg$(j), .param .u64 p_gain$(j), .param .u64 p_forget$(j)
    , .param .u64 p_out$(j), .param .u64 p_post$(j), .param .u64 p_st$(j)
#endrep
    )
{
    .reg .b32 %cj, %cxl, %cs, %ms;
    .reg .b64 %pcur, %pmsg, %pgain, %pfgt, %pout, %ppost, %pst, %pg, %ppart, %pcnt;
    .reg .pred %p, %q, %act, %q0, %pr<$(RT)>, %pk<$(UK)>;
    .reg .b32 %me, %lane, %warp, %i, %n, %rank, %nr, %t0, %t, %k, %kend, %kq, %c, %sg, %nb, %b, %e, %lim, %src;
    .reg .b64 %a, %off, %ga, %fa, %pa, %pw;
    .reg .f32 %gn<$(RT)>, %fg<$(RT)>, %x<$(RT)>, %m<$(RT)>, %wa<$(4 * UK)>, %wb<$(4 * UK)>, %g<4>;
    .reg .f32 %f, %v, %ft, %ta, %te, %tt, %tu, %yv<$(EL)>, %wv<$(EL)>;
    mov.u32 %me, %tid.x;
    and.b32 %lane, %me, 31;
    shr.u32 %warp, %me, 5;
    ld.param.u32 %n, [p_n];
    ld.param.u32 %rank, [p_rank];
    ld.param.u32 %nr, [p_nrows];
    // controller cj, its CTA cxl of nb; its g, part and count regions
    ld.param.u32 %nb, [p_bpc];
    mov.u32 %cxl, %ctaid.x;
    div.u32 %cj, %cxl, %nb;
    rem.u32 %cxl, %cxl, %nb;
#rep j 0 CMAX
    setp.eq.u32 %p, %cj, $(j);
    @%p ld.param.u64 %pcur, [p_cur$(j)];
    @%p ld.param.u64 %pmsg, [p_msg$(j)];
    @%p ld.param.u64 %pgain, [p_gain$(j)];
    @%p ld.param.u64 %pfgt, [p_forget$(j)];
    @%p ld.param.u64 %pout, [p_out$(j)];
    @%p ld.param.u64 %ppost, [p_post$(j)];
    @%p ld.param.u64 %pst, [p_st$(j)];
#endrep
    cvt.u32.u64 %cs, %pst;
    shr.b64 %pst, %pst, 32;
    cvt.u32.u64 %ms, %pst;
    mul.lo.u32 %c, %cj, %nr;
    mul.lo.u32 %e, %c, %rank;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %pg, [p_g];
    add.u64 %pg, %pg, %off;
    mul.lo.u32 %e, %c, %nb;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %ppart, [p_part];
    add.u64 %ppart, %ppart, %off;
    mov.u32 %e, %nctaid.y;
    mul.lo.u32 %e, %e, %cj;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %pcnt, [p_cnt];
    add.u64 %pcnt, %pcnt, %off;
    mov.u32 %c, %ctaid.y;
    mul.lo.u32 %t0, %c, $(RT);
    // channel and quarter
    mov.u32 %c, %cxl;
    shl.b32 %i, %c, 5;
    shl.b32 %c, %warp, 3;
    add.u32 %i, %i, %c;
    shr.u32 %c, %lane, 2;
    add.u32 %i, %i, %c;
    setp.lt.u32 %act, %i, %n;
    and.b32 %c, %lane, 3;
    setp.eq.u32 %q0, %c, 0;
    add.u32 %kq, %rank, 15;
    shr.u32 %kq, %kq, 4;
    shl.b32 %kq, %kq, 2;
    mul.lo.u32 %k, %c, %kq;
    add.u32 %kend, %k, %kq;
    min.u32 %kend, %kend, %rank;
    // ---- the tile's g rows into shared memory (contiguous in g)
    sub.u32 %lim, %nr, %t0;
    min.u32 %lim, %lim, $(RT);
    mul.lo.u32 %lim, %lim, %rank;
    mul.lo.u32 %c, %t0, %rank;
    mul.wide.u32 %off, %c, 4;
    mov.u64 %ga, %pg;
    add.u64 %ga, %ga, %off;
    mov.u32 %sg, cu_g;
    // RT rows x rank <= 8 x 128 floats: up to 8 per thread, loads together
#rep j 0 RT
    add.u32 %e, %me, $(128 * j);
    setp.lt.u32 %pr$(j), %e, %lim;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %ga, %off;
    @%pr$(j) ld.global.f32 %x$(j), [%a];
#endrep
#rep j 0 RT
    add.u32 %e, %me, $(128 * j);
    shl.b32 %c, %e, 2;
    add.u32 %c, %c, %sg;
    @%pr$(j) st.shared.f32 [%c], %x$(j);
#endrep
    // ---- cur and msg of the tile's rows (lane quarter 0)
#rep r 0 RT
    add.u32 %t, %t0, $(r);
    setp.lt.and.u32 %pr$(r), %t, %nr, %act;
    and.pred %p, %pr$(r), %q0;
    mov.u32 %c, %cs;
    mad.lo.u32 %c, %t, %c, %i;
    mul.wide.u32 %off, %c, 4;
    mov.u64 %a, %pcur;
    add.u64 %a, %a, %off;
    @%p ld.global.nc.f32 %x$(r), [%a];
    mov.u32 %c, %ms;
    mad.lo.u32 %c, %t, %c, %i;
    mul.wide.u32 %off, %c, 4;
    mov.u64 %a, %pmsg;
    add.u64 %a, %a, %off;
    @%p ld.global.nc.f32 %m$(r), [%a];
    mov.f32 %gn$(r), 0f00000000;
    mov.f32 %fg$(r), 0f00000000;
#endrep
    bar.sync 0;
    @!%act bra L_comb;
    mul.wide.u32 %off, %i, %rank;
    shl.b64 %off, %off, 2;
    mov.u64 %ga, %pgain;
    add.u64 %ga, %ga, %off;
    mov.u64 %fa, %pfgt;
    add.u64 %fa, %fa, %off;
L_k:
    setp.ge.u32 %p, %k, %kend;
    @%p bra L_comb;
#rep u 0 UK
    add.u32 %c, %k, $(4 * u);
    setp.lt.u32 %pk$(u), %c, %kend;
    mul.wide.u32 %off, %c, 4;
    add.u64 %a, %ga, %off;
    @%pk$(u) ld.global.nc.v4.f32 {%wa$(4*u), %wa$(4*u+1), %wa$(4*u+2), %wa$(4*u+3)}, [%a];
    add.u64 %a, %fa, %off;
    @%pk$(u) ld.global.nc.v4.f32 {%wb$(4*u), %wb$(4*u+1), %wb$(4*u+2), %wb$(4*u+3)}, [%a];
#endrep
#rep u 0 UK
#rep r 0 RT
    mad.lo.u32 %c, %rank, $(r), %k;
    add.u32 %c, %c, $(4 * u);
    shl.b32 %c, %c, 2;
    add.u32 %c, %c, %sg;
    @%pk$(u) ld.shared.v4.f32 {%g0, %g1, %g2, %g3}, [%c];
#rep j 0 4
    @%pk$(u) fma.rn.f32 %gn$(r), %wa$(4*u+j), %g$(j), %gn$(r);
    @%pk$(u) fma.rn.f32 %fg$(r), %wb$(4*u+j), %g$(j), %fg$(r);
#endrep
#endrep
#endrep
    add.u32 %k, %k, $(4 * UK);
    bra L_k;
L_comb:
    // ---- quarters in order (every lane of the channel), then y
    and.b32 %src, %lane, 28;
#rep r 0 RT
    mov.f32 %v, 0f00000000;
    mov.f32 %f, 0f00000000;
#rep j 0 4
    add.u32 %c, %src, $(j);
    mov.b32 %e, %gn$(r);
    shfl.sync.idx.b32 %e, %e, %c, 31, 0xffffffff;
    mov.b32 %ft, %e;
    add.rn.f32 %v, %v, %ft;
    mov.b32 %e, %fg$(r);
    shfl.sync.idx.b32 %e, %e, %c, 31, 0xffffffff;
    mov.b32 %ft, %e;
    add.rn.f32 %f, %f, %ft;
#endrep
    #TANH %f, %f, %ta, %te, %tt, %tu, %q
    #TANH %v, %v, %ta, %te, %tt, %tu, %q
    mul.rn.f32 %f, %f, %x$(r);
    sub.rn.f32 %f, %x$(r), %f;
    mul.rn.f32 %v, %v, %m$(r);
    add.rn.f32 %gn$(r), %f, %v;
    and.pred %pr$(r), %pr$(r), %q0;
    add.u32 %t, %t0, $(r);
    mad.lo.u32 %c, %t, %n, %i;
    mul.wide.u32 %off, %c, 4;
    mov.u64 %a, %pout;
    add.u64 %a, %a, %off;
    @%pr$(r) st.global.f32 [%a], %gn$(r);
#endrep
    mov.u64 %pw, %ppost;
    setp.eq.u64 %p, %pw, 0;
    @%p bra L_done;
    // ---- post norm: per row, this CTA's sum of squares
    mov.u32 %b, cu_red;
    mad.lo.u32 %b, %warp, $(4 * RT), %b;
    setp.eq.u32 %q, %lane, 0;
#rep r 0 RT
    mul.rn.f32 %f, %gn$(r), %gn$(r);
    @!%pr$(r) mov.f32 %f, 0f00000000;
    #BFLY_SUM %f, %c, %ft
    @%q st.shared.f32 [%b + $(4 * r)], %f;
#endrep
    bar.sync 0;
    setp.ge.u32 %p, %me, $(RT);
    add.u32 %t, %t0, %me;
    setp.ge.or.u32 %p, %t, %nr, %p;
    @%p bra L_part_done;
    mov.u32 %b, cu_red;
    shl.b32 %c, %me, 2;
    add.u32 %b, %b, %c;
    mov.f32 %v, 0f00000000;
#rep w 0 4
    ld.shared.f32 %f, [%b + $(4 * RT * w)];
    add.rn.f32 %v, %v, %f;
#endrep
    mov.u32 %e, %cxl;
    mad.lo.u32 %c, %t, %nb, %e;
    mul.wide.u32 %off, %c, 4;
    mov.u64 %a, %ppart;
    add.u64 %a, %a, %off;
    st.global.cg.f32 [%a], %v;
L_part_done:
    membar.gl;
    bar.sync 0;
    setp.ne.u32 %p, %me, 0;
    @%p bra L_wait;
    mov.u64 %pa, %pcnt;
    mov.u32 %c, %ctaid.y;
    mul.wide.u32 %off, %c, 4;
    add.u64 %pa, %pa, %off;
    atom.global.add.u32 %c, [%pa], 1;
    sub.u32 %e, %nb, 1;
    setp.eq.u32 %q, %c, %e;
    selp.u32 %c, 1, 0, %q;
    st.shared.u32 [cu_last], %c;
    @%q st.global.u32 [%pa], 0;
L_wait:
    bar.sync 0;
    ld.shared.u32 %c, [cu_last];
    setp.eq.u32 %p, %c, 0;
    @%p bra L_done;
    membar.gl;
    // ---- the last CTA: warp w totals rows w, w + 4, ... (scales to cu_sc)
    ld.param.f32 %ft, [p_peps];
    cvt.rn.f32.u32 %tu, %n;
    mov.u32 %e, %warp;
L_tot:
    setp.ge.u32 %p, %e, $(RT);
    add.u32 %t, %t0, %e;
    setp.ge.or.u32 %p, %t, %nr, %p;
    @%p bra L_tot_end;
    mul.lo.u32 %c, %t, %nb;
    mul.wide.u32 %off, %c, 4;
    mov.u64 %a, %ppart;
    add.u64 %a, %a, %off;
    mov.f32 %v, 0f00000000;
#rep j 0 4
    add.u32 %c, %lane, $(32 * j);
    setp.lt.u32 %p, %c, %nb;
    mul.wide.u32 %off, %c, 4;
    add.u64 %pa, %a, %off;
    @%p ld.global.cg.f32 %yv$(j), [%pa];
#endrep
#rep j 0 4
    add.u32 %c, %lane, $(32 * j);
    setp.lt.u32 %p, %c, %nb;
    @%p add.rn.f32 %v, %v, %yv$(j);
#endrep
    #BFLY_SUM %v, %c, %f
    div.rn.f32 %v, %v, %tu;
    add.rn.f32 %v, %v, %ft;
    sqrt.rn.f32 %v, %v;
    rcp.rn.f32 %v, %v;
    mov.u32 %c, cu_sc;
    shl.b32 %b, %e, 2;
    add.u32 %c, %c, %b;
    st.shared.f32 [%c], %v;
    add.u32 %e, %e, 4;
    bra L_tot;
L_tot_end:
    bar.sync 0;
    // rescale: every thread, EL elements of a row per round
    mov.u32 %e, 0;
L_row:
    setp.ge.u32 %p, %e, $(RT);
    add.u32 %t, %t0, %e;
    setp.ge.or.u32 %p, %t, %nr, %p;
    @%p bra L_done;
    mov.u32 %c, cu_sc;
    shl.b32 %b, %e, 2;
    add.u32 %c, %c, %b;
    ld.shared.f32 %v, [%c];
    mul.lo.u32 %c, %t, %n;
    mul.wide.u32 %off, %c, 4;
    mov.u64 %pa, %pout;
    add.u64 %pa, %pa, %off;
    mov.u32 %k, %me;
L_el:
    setp.ge.u32 %p, %k, %n;
    @%p bra L_el_end;
#rep j 0 EL
    add.u32 %c, %k, $(128 * j);
    setp.lt.u32 %pk0, %c, %n;
    mul.wide.u32 %off, %c, 4;
    add.u64 %a, %pa, %off;
    @%pk0 ld.global.cg.f32 %yv$(j), [%a];
    add.u64 %a, %pw, %off;
    @%pk0 ld.global.nc.f32 %wv$(j), [%a];
#endrep
#rep j 0 EL
    add.u32 %c, %k, $(128 * j);
    setp.lt.u32 %pk0, %c, %n;
    mul.wide.u32 %off, %c, 4;
    add.u64 %a, %pa, %off;
    mul.rn.f32 %yv$(j), %yv$(j), %v;
    mul.rn.f32 %yv$(j), %yv$(j), %wv$(j);
    @%pk0 st.global.f32 [%a], %yv$(j);
#endrep
    add.u32 %k, %k, $(128 * EL);
    bra L_el;
L_el_end:
    add.u32 %e, %e, 1;
    bra L_row;
L_done:
    ret;
}
#endmacro

#def RT 8
#CTRL_UP inkg_ctrl_up
#def RT 2
#CTRL_UP inkg_ctrl_up_s
