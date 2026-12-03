
#def QBYTES 49152
#def FRAG 264
#def KBYTES $(32 * FRAG)
#def ENTRY $(2 * KBYTES)
#def NRING 3
#def NCOP 4

.extern .shared .align 16 .b8 am_sm[];

#if CHUNK
// attn_mma_ck: chunk mode over a paged cache. The key range is cut into
// chunks of p_cb blocks; grid.x = tile * p_nch + chunk, the CTA runs chunk
// p_c0 + chunk from a fresh softmax state and writes, per row, the record
// attn_merge reads (max, row sum, 256 accumulators) at
// p_part[(token * n_head + head) * p_ns + chunk]. p_flat: every token sees
// all p_nkv keys (the queries of several sequences over keys they share).
// A row's record depends on its query and the chunk's keys only.
.visible .entry attn_mma_ck(
    .param .u64 p_q, .param .u64 p_kc, .param .u64 p_vc, .param .u64 p_part,
    .param .u32 p_ntok, .param .u32 p_nkv, .param .u32 p_nhead, .param .u32 p_nheadkv,
    .param .f32 p_scale, .param .u64 p_tbl, .param .u32 p_shift,
    .param .u32 p_cb, .param .u32 p_nch, .param .u32 p_c0, .param .u32 p_ns, .param .u32 p_flat)
{
    .reg .pred %flat;
    .reg .b32 %pg, %pshift, %pmask, %kb0, %cix;
    .reg .b64 %pb, %kcp, %vcp, %hA, %hB;
#else
#if PAGED
// p_kc / p_vc: byte offsets of this layer's K and V blocks inside a page;
// p_tbl: the sequence's page table; a page holds 1 << p_shift positions.
.visible .entry attn_mma_pg(
    .param .u64 p_q, .param .u64 p_kc, .param .u64 p_vc, .param .u64 p_out,
    .param .u32 p_ntok, .param .u32 p_nkv, .param .u32 p_nhead, .param .u32 p_nheadkv,
    .param .f32 p_scale, .param .u64 p_tbl, .param .u32 p_shift)
{
    .reg .b32 %pg, %pshift, %pmask;
    .reg .b64 %pb, %kcp, %vcp;
#else
.visible .entry attn_mma(
    .param .u64 p_q, .param .u64 p_kc, .param .u64 p_vc, .param .u64 p_out,
    .param .u32 p_ntok, .param .u32 p_nkv, .param .u32 p_nhead, .param .u32 p_nheadkv,
    .param .f32 p_scale)
{
#endif
#endif
    .reg .pred %p, %q, %okA, %okB, %lead0;
    .reg .b32 %me, %T, %lane, %warp, %nw, %g, %t, %base, %ntok, %nkv, %nh, %nkvh, %G, %kvh;
    .reg .b32 %rows, %R0, %x, %z, %e, %u, %nblk, %kb, %posA, %posB, %pmin, %qs, %rd, %rdk, %rdv, %rdkoff, %rdvoff, %ready, %key, %stride;
    .reg .b64 %qA, %qB, %oA, %oB, %a, %off, %kcb, %vcb;
    .reg .f32 %scale, %f, %ft, %mA, %mB, %MA, %MB, %MAn, %MBn, %lA, %lB, %fA, %fB, %zf;
    .reg .b16 %hp<8>;
    .reg .b32 %pa<4>, %r;
    .reg .b32 %qv<16>, %bv<16>;
    .reg .f32 %s<8>, %o<128>;
    .reg .b32 %w<8>;

    mov.u32 %me, %tid.x;
    mov.u32 %T, %ntid.x;
    and.b32 %lane, %me, 31;
    shr.u32 %warp, %me, 5;
    shr.u32 %nw, %T, 5;
    add.u32 %nw, %nw, $(0 - NCOP);   // compute warps
    shr.u32 %g, %lane, 2;
    and.b32 %t, %lane, 3;
    mov.u32 %base, am_sm;
    add.u32 %ready, %base, $(QBYTES + NRING * ENTRY);
    ld.param.u32 %ntok, [p_ntok];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %nh, [p_nhead];
    ld.param.u32 %nkvh, [p_nheadkv];
    div.u32 %G, %nh, %nkvh;
    mov.u32 %kvh, %ctaid.y;
    mul.lo.u32 %rows, %ntok, %G;     // query rows of one KV head
    mov.u32 %R0, %ctaid.x;
#if CHUNK
    ld.param.u32 %e, [p_flat];
    setp.ne.u32 %flat, %e, 0;
    ld.param.u32 %x, [p_nch];
    rem.u32 %cix, %R0, %x;
    div.u32 %R0, %R0, %x;
    ld.param.u32 %e, [p_c0];
    add.u32 %cix, %cix, %e;          // the chunk this CTA runs
#endif
    mul.lo.u32 %R0, %R0, %nw;
    shl.b32 %R0, %R0, 4;
    // blocks of 16 keys this CTA needs: up to the position of its last row
    shl.b32 %x, %nw, 4;
    add.u32 %x, %x, %R0;
    min.u32 %x, %x, %rows;
    add.u32 %x, %x, -1;
    div.u32 %x, %x, %G;              // token of the last row
    sub.u32 %z, %nkv, %ntok;
#if CHUNK
    @%flat mov.u32 %x, 0;
    add.u32 %e, %nkv, -1;
    selp.b32 %z, %e, %z, %flat;      // flat: every token at position n_kv - 1
#endif
    add.u32 %x, %x, %z;
    add.u32 %x, %x, 16;              // pos + 1 + 15
    shr.u32 %nblk, %x, 4;
#if CHUNK
    ld.param.u32 %e, [p_cb];
    mul.lo.u32 %kb0, %cix, %e;       // the chunk's blocks [kb0, min(kb0 + cb, nblk))
    add.u32 %e, %e, %kb0;
    min.u32 %nblk, %nblk, %e;
#endif
    setp.lt.u32 %p, %me, 4;
    shl.b32 %x, %me, 2;
    add.u32 %x, %x, %ready;
    mov.u32 %e, 0;
    @%p st.shared.u32 [%x], %e;      // one "blocks ready" counter per copier

    setp.ge.u32 %p, %warp, %nw;
    @%p bra L_copier;

    // =================================================== compute warps
    setp.eq.u32 %lead0, %lane, 0;
    ld.param.f32 %scale, [p_scale];
    shl.b32 %x, %warp, 4;
    add.u32 %x, %x, %R0;             // first row of the warp
    add.u32 %u, %rows, -1;
    min.u32 %e, %x, %u;
    div.u32 %e, %e, %G;
#if CHUNK
    @%flat mov.u32 %e, 0;
#endif
    add.u32 %pmin, %e, %z;           // smallest position in the warp
#rep i 0 2
#if i == 0
    add.u32 %e, %x, %g;
    setp.lt.u32 %okA, %e, %rows;
#else
    add.u32 %e, %x, %g;
    add.u32 %e, %e, 8;
    setp.lt.u32 %okB, %e, %rows;
#endif
    min.u32 %e, %e, %u;
    div.u32 %key, %e, %G;            // token
    rem.u32 %e, %e, %G;              // head within the group
    mad.lo.u32 %e, %kvh, %G, %e;     // query head
    mad.lo.u32 %e, %key, %nh, %e;
    mul.wide.u32 %off, %e, 1024;     // * hd * 4
    mul.wide.u32 %a, %t, 8;
    add.u64 %off, %off, %a;          // + 2t elements
#if CHUNK
    @%flat mov.u32 %key, 0;
    // the accumulators go to this row's record of this chunk
    ld.param.u32 %r, [p_ns];
    mad.lo.u32 %r, %e, %r, %cix;
#endif
#if i == 0
    add.u32 %posA, %key, %z;
    ld.param.u64 %qA, [p_q];
    add.u64 %qA, %qA, %off;
#if CHUNK
    mul.wide.u32 %off, %r, 1032;     // (256 + 2) * 4
    ld.param.u64 %hA, [p_part];
    add.u64 %hA, %hA, %off;
    add.u64 %oA, %hA, %a;
    add.u64 %oA, %oA, 8;
#else
    ld.param.u64 %oA, [p_out];
    add.u64 %oA, %oA, %off;
#endif
#else
    add.u32 %posB, %key, %z;
    ld.param.u64 %qB, [p_q];
    add.u64 %qB, %qB, %off;
#if CHUNK
    mul.wide.u32 %off, %r, 1032;
    ld.param.u64 %hB, [p_part];
    add.u64 %hB, %hB, %off;
    add.u64 %oB, %hB, %a;
    add.u64 %oB, %oB, 8;
#else
    ld.param.u64 %oB, [p_out];
    add.u64 %oB, %oB, %off;
#endif
#endif
#endrep

    // ---- the warp's 16 queries -> 16 A fragments (f16, times scale)
    shl.b32 %qs, %warp, 13;
    add.u32 %qs, %qs, %base;
    shl.b32 %x, %lane, 4;
    add.u32 %qs, %qs, %x;
#rep ks 0 16
#rep h 0 4
#if h % 2 == 0
    ld.global.f32 %f, [%qA + $(64 * ks + 32 * (h / 2))];
    ld.global.f32 %ft, [%qA + $(64 * ks + 32 * (h / 2) + 4)];
#else
    ld.global.f32 %f, [%qB + $(64 * ks + 32 * (h / 2))];
    ld.global.f32 %ft, [%qB + $(64 * ks + 32 * (h / 2) + 4)];
#endif
    mul.f32 %f, %f, %scale;
    mul.f32 %ft, %ft, %scale;
    cvt.rn.f16.f32 %hp0, %f;
    cvt.rn.f16.f32 %hp1, %ft;
    mov.b32 %qv$(h), {%hp0, %hp1};
#endrep
    st.shared.v4.u32 [%qs + $(512 * ks)], {%qv0, %qv1, %qv2, %qv3};
#endrep
    bar.sync 0;

#rep i 0 128
    mov.f32 %o$(i), 0f00000000;
#endrep
    mov.f32 %zf, 0f00000000;
    mov.f32 %MA, 0fFF800000;
    mov.f32 %MB, 0fFF800000;
    mov.f32 %lA, 0f00000000;
    mov.f32 %lB, 0f00000000;
    shl.b32 %rdkoff, %lane, 3;       // lane slot of a fragment
    add.u32 %rdvoff, %rdkoff, $(KBYTES);

#if CHUNK
    mov.u32 %kb, %kb0;
#else
    mov.u32 %kb, 0;
#endif
L_block:
    // Only lane 0 reads the counters: 32 lanes loading one address are
    // served one lane per cycle (a shared-memory pass moves at most one
    // lane per bank, same address or not), 128 cycles for this load.
L_wait:
    @%lead0 ld.volatile.shared.v4.u32 {%w0, %w1, %w2, %w3}, [%ready];
#rep ci 1 NCOP
    min.u32 %w0, %w0, %w$(ci);
#endrep
    setp.le.u32 %p, %w0, %kb;
    and.pred %p, %p, %lead0;
    vote.sync.any.pred %p, %p, 0xffffffff;
    @%p bra L_wait;
    rem.u32 %e, %kb, $(NRING);
    mad.lo.u32 %rd, %e, $(ENTRY), %base;
    add.u32 %rd, %rd, $(QBYTES);
    add.u32 %rdk, %rd, %rdkoff;
    add.u32 %rdv, %rd, %rdvoff;

    // ---- S = Q K^T for the block's 16 keys. The shared loads of four
    // steps are written ahead of their mma; ptxas -O1 and up sinks them
    // back next to their use (and -O0 does not launch), so today this only
    // documents the intent: a lone warp runs S at 34 cycles per mma, 16 is
    // the quadrant's rate.
#rep kg 0 4
#rep i 0 4
    ld.shared.v4.u32 {%qv$(4*i), %qv$(4*i+1), %qv$(4*i+2), %qv$(4*i+3)}, [%qs + $(512 * (4 * kg + i))];
#rep kf 0 2
    ld.shared.v2.u32 {%bv$(4*i+2*kf), %bv$(4*i+2*kf+1)}, [%rdk + $((kf * 16 + 4 * kg + i) * FRAG)];
#endrep
#endrep
#rep i 0 4
#rep kf 0 2
#if (kg == 0) && (i == 0)
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s$(4*kf), %s$(4*kf+1), %s$(4*kf+2), %s$(4*kf+3)}, {%qv$(4*i), %qv$(4*i+1), %qv$(4*i+2), %qv$(4*i+3)}, {%bv$(4*i+2*kf), %bv$(4*i+2*kf+1)}, {%zf, %zf, %zf, %zf};
#else
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s$(4*kf), %s$(4*kf+1), %s$(4*kf+2), %s$(4*kf+3)}, {%qv$(4*i), %qv$(4*i+1), %qv$(4*i+2), %qv$(4*i+3)}, {%bv$(4*i+2*kf), %bv$(4*i+2*kf+1)}, {%s$(4*kf), %s$(4*kf+1), %s$(4*kf+2), %s$(4*kf+3)};
#endif
#endrep
#endrep
#endrep

    // ---- causal mask, only where the block reaches the warp's positions
    shl.b32 %key, %kb, 4;
    add.u32 %x, %key, 15;
    setp.le.u32 %p, %x, %pmin;
    @%p bra L_nomask;
    shl.b32 %x, %t, 1;
    add.u32 %key, %key, %x;          // key of c0 in fragment 0
#rep kf 0 2
#rep c 0 2
    add.u32 %x, %key, $(8 * kf + c);
    setp.gt.u32 %p, %x, %posA;
    selp.f32 %s$(4*kf+c), 0fFF800000, %s$(4*kf+c), %p;
    setp.gt.u32 %p, %x, %posB;
    selp.f32 %s$(4*kf+2+c), 0fFF800000, %s$(4*kf+2+c), %p;
#endrep
#endrep
L_nomask:

    // ---- row maxima over the 4 lanes that hold a row
    max.f32 %mA, %s0, %s1;
    max.f32 %ft, %s4, %s5;
    max.f32 %mA, %mA, %ft;
    max.f32 %mB, %s2, %s3;
    max.f32 %ft, %s6, %s7;
    max.f32 %mB, %mB, %ft;
#rep st 0 2
    mov.b32 %r, %mA;
    shfl.sync.bfly.b32 %r, %r, $(1 << st), 31, 0xffffffff;
    mov.b32 %ft, %r;
    max.f32 %mA, %mA, %ft;
    mov.b32 %r, %mB;
    shfl.sync.bfly.b32 %r, %r, $(1 << st), 31, 0xffffffff;
    mov.b32 %ft, %r;
    max.f32 %mB, %mB, %ft;
#endrep
    max.f32 %MAn, %MA, %mA;
    max.f32 %MBn, %MB, %mB;
    setp.gt.f32 %p, %MAn, %MA;
    setp.gt.f32 %q, %MBn, %MB;
    or.pred %p, %p, %q;
    vote.sync.any.pred %p, %p, 0xffffffff;
    @!%p bra L_norescale;
    // some row's maximum moved: rescale what was accumulated under the old one
    setp.gt.f32 %p, %MAn, %MA;
    sub.f32 %fA, %MA, %MAn;
    #EXP %fA, %fA
    selp.f32 %fA, %fA, 0f3F800000, %p;
    setp.gt.f32 %q, %MBn, %MB;
    sub.f32 %fB, %MB, %MBn;
    #EXP %fB, %fB
    selp.f32 %fB, %fB, 0f3F800000, %q;
#rep nf 0 32
    mul.f32 %o$(4*nf), %o$(4*nf), %fA;
    mul.f32 %o$(4*nf+1), %o$(4*nf+1), %fA;
    mul.f32 %o$(4*nf+2), %o$(4*nf+2), %fB;
    mul.f32 %o$(4*nf+3), %o$(4*nf+3), %fB;
#endrep
    mul.f32 %lA, %lA, %fA;
    mul.f32 %lB, %lB, %fB;
    mov.f32 %MA, %MAn;
    mov.f32 %MB, %MBn;
L_norescale:

    // ---- P = exp(S - max): f16 pairs in A-fragment order, row sums
#rep kf 0 2
#rep c 0 4
#if c < 2
    sub.f32 %f, %s$(4*kf+c), %MA;
    #EXP %f, %f
    add.f32 %lA, %lA, %f;
#else
    sub.f32 %f, %s$(4*kf+c), %MB;
    #EXP %f, %f
    add.f32 %lB, %lB, %f;
#endif
    cvt.rn.f16.f32 %hp$(4*kf+c), %f;
#endrep
    mov.b32 %pa$(2*kf), {%hp$(4*kf), %hp$(4*kf+1)};
    mov.b32 %pa$(2*kf+1), {%hp$(4*kf+2), %hp$(4*kf+3)};
#endrep

    // ---- O += P V, loads issued eight fragments ahead
#rep ng 0 4
#rep i 0 8
    ld.shared.v2.u32 {%bv$(2*i), %bv$(2*i+1)}, [%rdv + $((8 * ng + i) * FRAG)];
#endrep
#rep i 0 8
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o$(4*(8*ng+i)), %o$(4*(8*ng+i)+1), %o$(4*(8*ng+i)+2), %o$(4*(8*ng+i)+3)}, {%pa0, %pa1, %pa2, %pa3}, {%bv$(2*i), %bv$(2*i+1)}, {%o$(4*(8*ng+i)), %o$(4*(8*ng+i)+1), %o$(4*(8*ng+i)+2), %o$(4*(8*ng+i)+3)};
#endrep
#endrep

    // ---- release the ring entry
    rem.u32 %e, %kb, $(NRING);
#rep ri 0 NRING
    setp.eq.u32 %p, %e, $(ri);
    @!%p bra L_arr$(ri);
    bar.arrive $(1 + ri), %T;
L_arr$(ri):
#endrep
    add.u32 %kb, %kb, 1;
    setp.lt.u32 %p, %kb, %nblk;
    @%p bra L_block;

    // ---- normalise and store
#rep st 0 2
    mov.b32 %r, %lA;
    shfl.sync.bfly.b32 %r, %r, $(1 << st), 31, 0xffffffff;
    mov.b32 %ft, %r;
    add.f32 %lA, %lA, %ft;
    mov.b32 %r, %lB;
    shfl.sync.bfly.b32 %r, %r, $(1 << st), 31, 0xffffffff;
    mov.b32 %ft, %r;
    add.f32 %lB, %lB, %ft;
#endrep
#if CHUNK
    // the record: header, then the accumulators as they are
    setp.eq.u32 %p, %t, 0;
    and.pred %q, %p, %okB;
    and.pred %p, %p, %okA;
    @%p st.global.f32 [%hA], %MA;
    @%p st.global.f32 [%hA + 4], %lA;
    @%q st.global.f32 [%hB], %MB;
    @%q st.global.f32 [%hB + 4], %lB;
#else
    rcp.rn.f32 %lA, %lA;
    rcp.rn.f32 %lB, %lB;
#endif
#rep nf 0 32
#if CHUNK == 0
    mul.f32 %o$(4*nf), %o$(4*nf), %lA;
    mul.f32 %o$(4*nf+1), %o$(4*nf+1), %lA;
    mul.f32 %o$(4*nf+2), %o$(4*nf+2), %lB;
    mul.f32 %o$(4*nf+3), %o$(4*nf+3), %lB;
#endif
    @%okA st.global.f32 [%oA + $(32 * nf)], %o$(4*nf);
    @%okA st.global.f32 [%oA + $(32 * nf + 4)], %o$(4*nf+1);
    @%okB st.global.f32 [%oB + $(32 * nf)], %o$(4*nf+2);
    @%okB st.global.f32 [%oB + $(32 * nf + 4)], %o$(4*nf+3);
#endrep
    ret;

    // ========================================================= copiers
L_copier:
    bar.sync 0;
    sub.u32 %g, %warp, %nw;          // copier index c
    shl.b32 %x, %g, 2;
    add.u32 %ready, %ready, %x;      // its counter
    mul.lo.u32 %stride, %nkvh, 512;  // bytes from one position's row to the next
    mul.wide.u32 %off, %kvh, 512;
    mul.wide.u32 %a, %lane, 16;
    add.u64 %off, %off, %a;
    ld.param.u64 %kcb, [p_kc];
    add.u64 %kcb, %kcb, %off;
    ld.param.u64 %vcb, [p_vc];
    add.u64 %vcb, %vcb, %off;
    add.u32 %u, %nkv, -1;
#if CHUNK
    mov.u32 %kb, %kb0;
L_cblock:
    rem.u32 %e, %kb, $(NRING);
    sub.u32 %x, %kb, %kb0;
    setp.lt.u32 %p, %x, $(NRING);
#else
    mov.u32 %kb, 0;
L_cblock:
    rem.u32 %e, %kb, $(NRING);
    setp.lt.u32 %p, %kb, $(NRING);
#endif
    @%p bra L_cfree;
#rep ri 0 NRING
    setp.eq.u32 %p, %e, $(ri);
    @!%p bra L_csync$(ri);
    bar.sync $(1 + ri), %T;
L_csync$(ri):
#endrep
L_cfree:
    mad.lo.u32 %rd, %e, $(ENTRY), %base;
    add.u32 %rd, %rd, $(QBYTES);
#if PAGED
    // the block's 16 keys (clamped to the last valid one) lie in one page
    shl.b32 %pg, %kb, 4;
    min.u32 %pg, %pg, %u;
    ld.param.u32 %pshift, [p_shift];
    shr.u32 %pg, %pg, %pshift;
    mul.wide.u32 %off, %pg, 8;
    ld.param.u64 %pb, [p_tbl];
    add.u64 %off, %off, %pb;
    ld.global.u64 %pb, [%off];
    add.u64 %kcp, %kcb, %pb;
    add.u64 %vcp, %vcb, %pb;
    mov.u32 %pmask, 1;
    shl.b32 %pmask, %pmask, %pshift;
    add.u32 %pmask, %pmask, -1;
#endif
    shl.b32 %key, %kb, 4;
    add.u32 %key, %key, %g;          // first key of this copier in the block
    // K rows i = c + NCOP*m, V pairs c + NCOP*m (keys 2*pair, 2*pair + 1)
#rep m 0 $(16 / NCOP)
    add.u32 %x, %key, $(NCOP * m);
    min.u32 %x, %x, %u;              // rows past n_kv: repeat the last (masked)
#if PAGED
    and.b32 %x, %x, %pmask;
    mul.wide.u32 %off, %x, %stride;
    add.u64 %a, %kcp, %off;
#else
    mul.wide.u32 %off, %x, %stride;
    add.u64 %a, %kcb, %off;
#endif
    ld.global.v4.u32 {%qv$(4*m), %qv$(4*m+1), %qv$(4*m+2), %qv$(4*m+3)}, [%a];
#endrep
#rep m 0 $(8 / NCOP)
#rep h 0 2
    shl.b32 %x, %kb, 4;
    mad.lo.u32 %z, %g, 2, %x;
    add.u32 %x, %z, $(2 * NCOP * m + h);
    min.u32 %x, %x, %u;
#if PAGED
    and.b32 %x, %x, %pmask;
    mul.wide.u32 %off, %x, %stride;
    add.u64 %a, %vcp, %off;
#else
    mul.wide.u32 %off, %x, %stride;
    add.u64 %a, %vcb, %off;
#endif
    ld.global.v4.u32 {%bv$(8*m+4*h), %bv$(8*m+4*h+1), %bv$(8*m+4*h+2), %bv$(8*m+4*h+3)}, [%a];
#endrep
#endrep
    // K: key i = c + NCOP*m is key g = i & 7 of fragment group kf = i >> 3;
    // this lane holds its words j = 4L..4L+3, i.e. step L >> 1, half L & 1,
    // lane t = 0..3 of the reader: -> fragment (kf*16 + (L >> 1)), slot
    // (g*4 + t), word L & 1
    shr.u32 %x, %lane, 1;
    mad.lo.u32 %x, %x, $(FRAG), %rd;
    and.b32 %z, %lane, 1;
    shl.b32 %z, %z, 2;
    add.u32 %x, %x, %z;
    shl.b32 %z, %g, 5;
    add.u32 %x, %x, %z;              // + c*32
#rep m 0 $(16 / NCOP)
#rep tt 0 4
    st.shared.u32 [%x + $((m / 2) * 16 * FRAG + (m % 2) * 128 + 8 * tt)], %qv$(4*m+tt);
#endrep
#endrep
    // V': pair c + NCOP*m is lane t = c, word m of the reader; this lane
    // holds dims n = 8L + i: fragment L, slot (i*4 + t)
    mad.lo.u32 %x, %lane, $(FRAG), %rd;
    shl.b32 %z, %g, 3;
    add.u32 %x, %x, %z;              // + c*8
#rep pr 0 $(8 / NCOP)
#rep m 0 4
    and.b32 %w$(2*m), %bv$(8*pr+m), 0xFFFF;
    shl.b32 %z, %bv$(8*pr+4+m), 16;
    or.b32 %w$(2*m), %w$(2*m), %z;
    shr.u32 %w$(2*m+1), %bv$(8*pr+m), 16;
    and.b32 %z, %bv$(8*pr+4+m), 0xFFFF0000;
    or.b32 %w$(2*m+1), %w$(2*m+1), %z;
#endrep
#rep i 0 8
    st.shared.u32 [%x + $(KBYTES + 32 * i + 4 * pr)], %w$(i);
#endrep
#endrep
    add.u32 %kb, %kb, 1;
    st.volatile.shared.u32 [%ready], %kb;
    setp.lt.u32 %p, %kb, %nblk;
    @%p bra L_cblock;
    ret;
}
