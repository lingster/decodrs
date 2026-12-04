// The body of the tiled down kernels (q4g_tc_down.ptx, q4g_tc_down_p1.ptx):
// tile constants and the TC_DOWN macro. The including file declares the
// shared memory (tc_a, tc_b static, or tc_dyn dynamic for P1) and tc_last.
#def TO 64
#def TR 64
#def KB 64
// shared row stride in halves (64 + 8 pad: conflict-free fragment loads)
#def SS 80
#def GKB 40
// 256 threads: 16 halves staged per thread; warp w: outputs 16 (w % 4),
// rows 32 (w / 4) (4 column tiles)
#def SPT 16
#def NTW 4


// BH = 1 (q4g_tc_down_h): xn arrives as f16 halves [R][K] (q4g_mix_pre_h
// rounds it exactly as the staging would), staged without a cvt.
#macro TC_DOWN NAME
.visible .entry $(NAME)(.param .u32 p_nrows, .param .u32 p_k, .param .u32 p_rank,
    .param .u32 p_nout, .param .u64 p_down, .param .u64 p_inject, .param .u64 p_xn,
    .param .u64 p_part, .param .u64 p_cnt, .param .u64 p_lo, .param .u64 p_inj,
    .param .f32 p_inv, .param .u32 p_raw)
    .maxntid 256, 1, 1
{
    .reg .pred %p, %q, %pa, %pb;
    .reg .b32 %wo, %wr, %wob, %wrb, %buf, %c, %u, %tx, %lane, %warp, %g8, %tig, %kk, %rank, %nout, %nr, %o0, %t0, %gi, %ng, %nkb, %kb, %kb0, %kb1, %sr, %scol, %wa_, %row, %col;
    .reg .b32 %aw<8>, %bw<8>, %fa<4>, %fb<2>, %as, %bs;
#if CPA
    .reg .b32 %nbuf;
#endif
#if P1
    .reg .b64 %xlo;
    .reg .b32 %sa_r, %sb_r;
    .reg .b16 %lh<2>;
    .reg .f32 %lp<2>;
#endif
    .reg .b64 %a, %wrow, %xrow, %pa64, %pdn, %pin;
    .reg .f32 %acc<16>, %grp<16>, %xv<24>, %f, %e, %inv, %res;
    mov.u32 %tx, %tid.x;
    and.b32 %lane, %tx, 31;
    shr.u32 %warp, %tx, 5;
    shr.u32 %g8, %lane, 2;
    and.b32 %tig, %lane, 3;
    ld.param.u32 %kk, [p_k];
    ld.param.u32 %rank, [p_rank];
    ld.param.u32 %nout, [p_nout];
    ld.param.u32 %nr, [p_nrows];
    ld.param.u64 %pdn, [p_down];
    ld.param.u64 %pin, [p_inject];
    // groups: ng = ceil(K / 2560); ctaid.y = row tile * ng + group
    add.u32 %ng, %kk, 2559;
    div.u32 %ng, %ng, 2560;
    mov.u32 %c, %ctaid.y;
    div.u32 %t0, %c, %ng;
    rem.u32 %gi, %c, %ng;
    mul.lo.u32 %t0, %t0, $(TR);
    mov.u32 %c, %ctaid.x;
    mul.lo.u32 %o0, %c, $(TO);
    add.u32 %nkb, %kk, $(KB - 1);
    shr.u32 %nkb, %nkb, 6;
    mul.lo.u32 %kb0, %gi, $(GKB);
    add.u32 %kb1, %kb0, $(GKB);
    min.u32 %kb1, %kb1, %nkb;
    // staging role: row sr = tx / 4 of A (output o0 + sr) and of B (row
    // t0 + sr), columns scol = 16 (tx % 4) .. + 15 of the block
    shr.u32 %sr, %tx, 2;
    and.b32 %scol, %tx, 3;
    shl.b32 %scol, %scol, 4;
    add.u32 %row, %o0, %sr;
    setp.lt.u32 %pa, %row, %nout;
    setp.lt.u32 %q, %row, %rank;
    sub.u32 %c, %row, %rank;
    selp.b32 %c, %row, %c, %q;
    selp.b64 %a, %pdn, %pin, %q;
    mul.wide.u32 %wrow, %c, %kk;
    shl.b64 %wrow, %wrow, 1;
    add.u64 %wrow, %wrow, %a;
    add.u32 %row, %t0, %sr;
    setp.lt.u32 %pb, %row, %nr;
    mul.wide.u32 %xrow, %row, %kk;
    shl.b64 %xrow, %xrow, $(2 - BH);
#if P1
    // BH: the low parts follow the high parts' R K halves
    mul.wide.u32 %xlo, %nr, %kk;
    shl.b64 %xlo, %xlo, 1;
#endif
    ld.param.u64 %a, [p_xn];
    add.u64 %xrow, %xrow, %a;
    // shared addresses of this thread's staging slots
#if P1
    mov.u32 %sa_r, tc_dyn;
    add.u32 %sb_r, %sa_r, $(2 * 64 * SS * 2);
    mov.u32 %as, %sa_r;
#else
    mov.u32 %as, tc_a;
#endif
    mad.lo.u32 %c, %sr, $(SS * 2), %scol;
    add.u32 %c, %c, %scol;
    add.u32 %as, %as, %c;
#if P1
    mov.u32 %bs, %sb_r;
#else
    mov.u32 %bs, tc_b;
#endif
    add.u32 %bs, %bs, %c;
#rep z 0 16
    mov.f32 %acc$(z), 0f00000000;
    mov.f32 %grp$(z), 0f00000000;
#endrep
    // warp roles: outputs 16 (warp % 4) (wob), rows 32 (warp / 4) (wrb)
    and.b32 %wob, %warp, 3;
    shl.b32 %wob, %wob, 4;
    shr.u32 %wrb, %warp, 2;
    shl.b32 %wrb, %wrb, 5;
    mul.lo.u32 %wo, %wob, $(SS * 2);
    mul.lo.u32 %wr, %wrb, $(SS * 2);
#if P1
    #TC_BLOCKS %sa_r, %sb_r
#else
    #TC_BLOCKS tc_a, tc_b
#endif
#include "q4g_tc_down_end.inc"
    ret;
}
#endmacro
