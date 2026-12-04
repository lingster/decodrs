// The ink_attn kernel (see kernels/ink_attn.ptx), for an including file that
// defines RT (rows per tile), ENTRY (the entry name), G (query heads per KV
// head) and PLAIN (1: no relative queries, no sink: a plain causal softmax,
// kernels/q3_attn.ptx; p_r and p_sink are not read, p_extent must be 0).
#def HD 128
#def NREL 16
#def SUB 128
#def NV $(RT * G)
// a record: m, l, 2 floats of padding, acc[HD] (16-byte aligned)
#def REC $(HD + 4)
// shared: q[NV][HD] | r[NV][NREL] | sink[NV] | key row offsets u64[SUB] |
// s / p[NV][SUB] | alpha, m, l [NV] | warp reduction [NV][HD] | flag
#def QS_OFF 0
#def RS_OFF $(NV * HD * 4)
#def SK_OFF $(RS_OFF + NV * NREL * 4)
#def AD_OFF $(SK_OFF + 64)
#def SC_OFF $(AD_OFF + SUB * 8)
#def STA_OFF $(SC_OFF + NV * SUB * 4)
#def STM_OFF $(STA_OFF + NV * 4)
#def STL_OFF $(STM_OFF + NV * 4)
#def RED_OFF $((STL_OFF + NV * 4 + 15) / 16 * 16)
#def FL_OFF $(RED_OFF + NV * HD * 4)
#def SM_BYTES $(FL_OFF + 4 * RT + 16)

.shared .align 16 .b8 ink_attn_sm[$(SM_BYTES)];

.visible .entry $(ENTRY)(
    .param .u64 p_q, .param .u64 p_r, .param .u64 p_sink, .param .u64 p_relb,
    .param .u32 p_extent, .param .u32 p_window,
    .param .u64 p_kbase, .param .u64 p_vbase, .param .u64 p_table,
    .param .u32 p_tstride, .param .u32 p_wrap, .param .u32 p_prows, .param .u64 p_bb,
    .param .u64 p_pos, .param .u64 p_span, .param .u32 p_nseq,
    .param .u64 p_part, .param .u64 p_cnt, .param .u64 p_gate, .param .u64 p_out,
    .param .u32 p_nh, .param .u32 p_nkv, .param .f32 p_scale, .param .u32 p_maxch, .param .u32 p_ck,
    .param .u64 p_seq, .param .u32 p_nrows, .param .u32 p_ntn, .param .u32 p_sc)
{
    .reg .pred %p, %q, %inr, %wr, %rv<$(RT)>;
    .reg .b32 %me, %lane, %warp, %y, %g, %nkv, %nh, %tile, %s, %ns, %f0, %n, %t0, %nrow, %p0, %plast;
    .reg .b32 %ck, %cf, %cl, %c, %cs, %ja, %jb, %jsb, %j, %jc, %d, %e, %u, %w, %k, %base, %ext, %win, %rr, %rh0;
    .reg .b32 %pos<$(RT)>, %lo<$(RT)>, %slot, %nchr;
    .reg .b64 %a, %b, %off, %bb, %kb, %vb, %tbl, %rowk;
    .reg .f32 %f, %x, %scale, %acc<$(NV * 4)>, %dt<$(NV)>, %kf<8>, %qf<8>, %bs<$(G)>;
    .reg .f32 %mx, %mold, %al, %ps, %den;
    .reg .b32 %kw<32>;
    .reg .b16 %hl, %hh;

    mov.u32 %me, %tid.x;
    and.b32 %lane, %me, 31;
    shr.u32 %warp, %me, 5;
    mov.u32 %base, ink_attn_sm;
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %nh, [p_nh];
    mov.u32 %y, %ctaid.y;
    rem.u32 %g, %y, %nkv;
    div.u32 %tile, %y, %nkv;

    ld.param.u32 %win, [p_window];
    setp.ne.u32 %q, %win, 0;
    ld.param.u32 %ck, [p_ck];
    ld.param.u32 %u, [p_ntn];
    setp.lt.u32 %p, %tile, %u;
    @%p bra L_normal;
#include "ink_attn_shared.inc"
L_normal:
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
#rep i 0 RT
    add.u32 %pos$(i), %p0, $(i);
    setp.gt.u32 %rv$(i), %nrow, $(i);
    add.u32 %u, %pos$(i), 1;
    sub.u32 %e, %u, %win;
    setp.gt.u32 %p, %u, %win;
    and.pred %p, %p, %q;
    selp.b32 %lo$(i), %e, 0, %p;
#endrep
    add.u32 %plast, %p0, %nrow;
    add.u32 %plast, %plast, -1;
    // this CTA's chunk and the tile's keys in it, [ja, jb]; the chunks
    // below p_sc are the shared tiles' (kernels/ink_attn_shared.inc)
    div.u32 %cf, %lo0, %ck;
    ld.param.u32 %u, [p_sc];
    max.u32 %cf, %cf, %u;
    div.u32 %cl, %plast, %ck;
    mov.u32 %u, %ctaid.x;
    add.u32 %c, %cf, %u;
    setp.gt.u32 %p, %c, %cl;
    @%p bra L_exit;
    mul.lo.u32 %cs, %c, %ck;
    max.u32 %ja, %cs, %lo0;
    add.u32 %jb, %cs, %ck;
    add.u32 %jb, %jb, -1;
    min.u32 %jb, %jb, %plast;
L_tile_ready:

#include "ink_attn_load.inc"

    mov.u32 %jsb, %cs;
L_sb:
    setp.gt.u32 %p, %jsb, %jb;
    @%p bra L_sb_done;
    add.u32 %u, %jsb, $(SUB - 1);
    setp.lt.u32 %p, %u, %ja;
    @%p bra L_sb_next;
#include "ink_attn_qk.inc"
    bar.sync 0;
#include "ink_attn_soft.inc"
    bar.sync 0;
#include "ink_attn_av.inc"
    bar.sync 0;
L_sb_next:
    add.u32 %jsb, %jsb, $(SUB);
    bra L_sb;
L_sb_done:
#include "ink_attn_end.inc"
L_exit:
    ret;
}
