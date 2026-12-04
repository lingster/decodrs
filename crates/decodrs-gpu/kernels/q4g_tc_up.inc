// The body of the tiled up kernels (q4g_tc_up.ptx, q4g_tc_up_p1.ptx): tile
// constants and the TC_UP macro. The including file declares the shared
// memory (tu_a, tu_b static, or tu_dyn dynamic for P1).
#def TR 64
#def KB 64
#def SS 80
// g tile: [64 rows][64 outputs + 4 pad] f32
#def GS 68
#def SPT 32
#def NTW 8
// B (lo) is f32, rounded in the staging
#def BH 0
#def CPA 0
#def P1 0


#macro TC_UP NAME
.visible .entry $(NAME)(.param .u32 p_n, .param .u32 p_rank, .param .u32 p_nrows,
    .param .u64 p_lo, .param .u64 p_up, .param .u64 p_xn, .param .u64 p_cur, .param .f32 p_inv,
    .param .u64 p_ijs, .param .u64 p_injo)
    .maxntid 128, 1, 1
{
    .reg .pred %p, %q, %pa, %pb;
    .reg .b32 %wo, %wr, %buf, %c, %u, %tx, %lane, %warp, %g8, %tig, %kk, %n, %nr, %i0, %t0, %nkb, %kb, %kb0, %kb1, %sr, %scol, %row, %col, %s;
    .reg .b32 %aw<16>, %bw<16>, %fa<4>, %fb<2>, %as, %bs;
    .reg .b64 %a, %wrow, %xrow, %b;
    .reg .f32 %acc<32>, %grp<32>, %xv<48>, %f, %e, %inv, %cur, %x;
#if P1
    .reg .b32 %sa_r, %sb_r;
    .reg .b16 %lh<2>;
    .reg .f32 %lp<2>;
#endif
    mov.u32 %tx, %tid.x;
    and.b32 %lane, %tx, 31;
    shr.u32 %warp, %tx, 5;
    shr.u32 %g8, %lane, 2;
    and.b32 %tig, %lane, 3;
    ld.param.u32 %n, [p_n];
    ld.param.u32 %kk, [p_rank];
    ld.param.u32 %nr, [p_nrows];
    ld.param.f32 %inv, [p_inv];
    mov.u32 %c, %ctaid.x;
    shl.b32 %i0, %c, 4;
    mov.u32 %c, %ctaid.y;
    mul.lo.u32 %t0, %c, $(TR);
    add.u32 %nkb, %kk, $(KB - 1);
    shr.u32 %nkb, %nkb, 6;
    mov.u32 %kb0, 0;
    mov.u32 %kb1, %nkb;
    // staging rows: A row sr = 16 s + c -> up row s n + i0 + c; B row t0 + sr
    shr.u32 %sr, %tx, 1;
    and.b32 %scol, %tx, 1;
    shl.b32 %scol, %scol, 5;
    shr.u32 %s, %sr, 4;
    and.b32 %c, %sr, 15;
    add.u32 %row, %i0, %c;
    setp.lt.u32 %pa, %row, %n;
    mad.lo.u32 %row, %s, %n, %row;
    mul.wide.u32 %wrow, %row, %kk;
    shl.b64 %wrow, %wrow, 1;
    ld.param.u64 %a, [p_up];
    add.u64 %wrow, %wrow, %a;
    add.u32 %row, %t0, %sr;
    setp.lt.u32 %pb, %row, %nr;
    mul.wide.u32 %xrow, %row, %kk;
    shl.b64 %xrow, %xrow, 2;
    ld.param.u64 %a, [p_lo];
    add.u64 %xrow, %xrow, %a;
#if P1
    mov.u32 %sa_r, tu_dyn;
    add.u32 %sb_r, %sa_r, $(2 * 64 * SS * 2);
    mov.u32 %as, %sa_r;
#else
    mov.u32 %as, tu_a;
#endif
    mad.lo.u32 %c, %sr, $(SS * 2), %scol;
    add.u32 %c, %c, %scol;
    add.u32 %as, %as, %c;
#if P1
    mov.u32 %bs, %sb_r;
#else
    mov.u32 %bs, tu_b;
#endif
    add.u32 %bs, %bs, %c;
#rep z 0 32
    mov.f32 %acc$(z), 0f00000000;
    mov.f32 %grp$(z), 0f00000000;
#endrep
    mul.lo.u32 %wo, %warp, $(16 * SS * 2);
    mov.u32 %wr, 0;
#if P1
    #TC_BLOCKS %sa_r, %sb_r
#else
    #TC_BLOCKS tu_a, tu_b
#endif
    // g to shared (aliases the A buffers: every warp is past the loop's
    // last barrier, and no one reads them again)
    // g to shared: element (j, e): output 16 warp + g8 + 8 (e / 2), row 8 j + 2 tig + e % 2
#if P1
    mov.u32 %u, %sa_r;
#else
    mov.u32 %u, tu_a;
#endif
#rep j 0 8
#rep e 0 4
    mad.lo.u32 %row, %tig, 2, $(8 * j + e % 2);
    mad.lo.u32 %col, %warp, 16, %g8;
    add.u32 %col, %col, $(8 * (e / 2));
    mad.lo.u32 %c, %row, $(GS), %col;
    shl.b32 %c, %c, 2;
    add.u32 %c, %c, %u;
    st.shared.f32 [%c], %grp$(4*j+e);
#endrep
#endrep
    bar.sync 0;
    // cur of (channel c = tx % 16, rows tx / 16 + 8 m)
    and.b32 %c, %tx, 15;
    add.u32 %col, %i0, %c;
    setp.lt.u32 %pa, %col, %n;
    shr.u32 %s, %tx, 4;
#rep m 0 8
    add.u32 %row, %s, $(8 * m);
    add.u32 %kb, %t0, %row;
    setp.lt.u32 %p, %kb, %nr;
    and.pred %p, %p, %pa;
    @!%p bra L_c$(m);
    // xn[t][s][i] at (4 t + s) n + i
    shl.b32 %c, %kb, 2;
    mad.lo.u32 %c, %c, %n, %col;
    mul.wide.u32 %a, %c, 4;
    ld.param.u64 %b, [p_xn];
    add.u64 %a, %a, %b;
    mul.wide.u32 %b, %n, 4;
    mov.f32 %cur, 0f00000000;
    and.b32 %c, %tx, 15;
    mad.lo.u32 %c, %row, $(GS), %c;
    shl.b32 %c, %c, 2;
    add.u32 %c, %c, %u;
#rep q4 0 4
    ld.shared.f32 %f, [%c + $(64 * q4)];
    #SIGMOID %f, %f, %e
    ld.global.f32 %x, [%a];
    mul.rn.f32 %x, %x, %f;
    add.rn.f32 %cur, %cur, %x;
    add.u64 %a, %a, %b;
#endrep
    mul.rn.f32 %cur, %cur, %inv;
    mad.lo.u32 %c, %kb, %n, %col;
    mul.wide.u32 %a, %c, 4;
    ld.param.u64 %b, [p_cur];
    add.u64 %a, %a, %b;
    st.global.f32 [%a], %cur;
L_c$(m):
#endrep
    ret;
}
#endmacro
