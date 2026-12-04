// The q4_score kernel (see kernels/q4_score.ptx), for an including file that
// defines IH (indexer heads), RT (rows per tile) and ENTRY.
//
// grid (pool block of 128, tile), 128 threads, thread = pool. A tile is up to
// RT consecutive rows of one sequence (each span cut into groups of RT from
// its start): they share every pooled key the CTA reads. Row i of the tile
// (position p0 + i) scores pools j < (p0 + i + 1) / ratio when it has more
// than n_top of them. Per row and head the dot is an fma chain over the dims
// in order from 0, as with a tile of one row: a row's bits never depend on
// its tile.

#def IHD 128
.shared .align 16 .b8 $(ENTRY)_sm[$(RT * IH * IHD * 4)];

.visible .entry $(ENTRY)(
    .param .u64 p_q, .param .u64 p_obase, .param .u64 p_table,
    .param .u32 p_tstride, .param .u32 p_prows, .param .u64 p_bb,
    .param .u64 p_pos, .param .u64 p_span, .param .u32 p_nseq, .param .u64 p_sc, .param .u32 p_scs,
    .param .u32 p_ratio, .param .u32 p_ntop, .param .f32 p_inv)
{
    .reg .pred %p, %q, %any, %rv<$(RT)>;
    .reg .b32 %me, %t0, %p0, %nrow, %tile, %ns, %f0, %n, %nmax, %ntop, %ratio, %j, %j0, %e, %u, %s, %base, %prows, %pj;
    .reg .b64 %a, %off, %row;
    .reg .f32 %acc<$(RT * IH)>, %kf<8>, %qf<8>, %f, %sc, %inv;
    .reg .b32 %kw<32>;
    .reg .b16 %hl, %hh;

    mov.u32 %me, %tid.x;
    mov.u32 %tile, %ctaid.y;
    ld.param.u32 %ratio, [p_ratio];
    ld.param.u32 %ntop, [p_ntop];
    // the tile: the tile-th group of RT rows, groups cut from each span's start
    ld.param.u64 %a, [p_span];
    ld.param.u32 %ns, [p_nseq];
    mov.u32 %s, 0;
L_find:
    setp.ge.u32 %p, %s, %ns;
    @%p bra L_exit;
    ld.global.u32 %f0, [%a];
    ld.global.u32 %n, [%a + 4];
    add.u32 %u, %n, $(RT - 1);
    div.u32 %u, %u, $(RT);
    setp.lt.u32 %p, %tile, %u;
    @%p bra L_found;
    sub.u32 %tile, %tile, %u;
    add.u32 %s, %s, 1;
    add.u64 %a, %a, 8;
    bra L_find;
L_found:
    mul.lo.u32 %u, %tile, $(RT);
    add.u32 %t0, %f0, %u;
    sub.u32 %nrow, %n, %u;
    min.u32 %nrow, %nrow, $(RT);
    ld.param.u64 %a, [p_pos];
    mul.wide.u32 %off, %t0, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %p0, [%a];
    // rows with a selection; the most pools any of them sees
    setp.ne.u32 %any, %me, %me;
#rep i 0 RT
    add.u32 %e, %p0, $(i + 1);
    div.u32 %e, %e, %ratio;
    setp.gt.u32 %rv$(i), %e, %ntop;
    setp.gt.u32 %p, %nrow, $(i);
    and.pred %rv$(i), %rv$(i), %p;
    or.pred %any, %any, %rv$(i);
#endrep
    @!%any bra L_exit;
    add.u32 %nmax, %p0, %nrow;
    div.u32 %nmax, %nmax, %ratio;
    mov.u32 %j0, %ctaid.x;
    shl.b32 %j0, %j0, 7;
    setp.ge.u32 %p, %j0, %nmax;
    @%p bra L_exit;
    // the tile's queries -> shared, [row][head][dim]
    mov.u32 %base, $(ENTRY)_sm;
    ld.param.u64 %a, [p_q];
    mul.lo.u32 %e, %t0, $(IH * IHD);
    add.u32 %e, %e, %me;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %a, %off;
    shl.b32 %u, %me, 2;
    add.u32 %u, %u, %base;
#rep i 0 RT
    @!%rv$(i) bra L_q$(i);
#rep h 0 IH
    ld.global.f32 %f, [%a + $(((i * IH) + h) * IHD * 4)];
    st.shared.f32 [%u + $(((i * IH) + h) * IHD * 4)], %f;
#endrep
L_q$(i):
#endrep
    bar.sync 0;
    add.u32 %j, %j0, %me;
    setp.ge.u32 %p, %j, %nmax;
    @%p bra L_exit;
#include "q4_score_key.inc"
L_exit:
    ret;
}
