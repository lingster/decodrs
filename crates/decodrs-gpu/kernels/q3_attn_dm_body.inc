// The body of q3_attn_dm (kernels/q3_attn_dm.ptx, where the arithmetic is
// written down) and of its few-row variant q3_attn_dmf. The including file
// defines ENTRY and FEW.
//
// FEW = 1 changes loads only, never an instruction of the arithmetic: the
// chunk's page-table entries are read once, in one batch, into a table of
// key offsets in shared memory (instead of 8 dependent lookups per thread
// and block), and the K | V copies of block b + 1 are issued into a second
// buffer before block b is computed, so a block costs max(copy, compute)
// rather than their sum. 70,144 B of shared memory per CTA: for calls of few
// decode rows, where the serial walk of a chunk's blocks is the latency.
#def HD 128
// shared: K [64 keys][256 B] | V [64][256 B] (16-byte chunk c of key row r at
// c ^ (r & 7)), reused after a chunk as O [4 warps][16 vectors][128] f32;
// then m, l [4 warps][16 vectors][2]
#if FEW
// + a second K | V buffer at 33280 and the chunk's key offsets [512] u64 at 66048
.extern .shared .align 16 .b8 q3dm_sm[];
#else
.shared .align 128 .b8 q3dm_sm[33280];
#endif

.visible .entry $(ENTRY)(
    .param .u64 p_q, .param .u64 p_out, .param .u64 p_pos, .param .u64 p_seq,
    .param .u64 p_kbase, .param .u64 p_vbase, .param .u64 p_table, .param .u32 p_tstride,
    .param .u32 p_prows, .param .u64 p_bb, .param .u32 p_nh, .param .u32 p_nkv, .param .f32 p_scale,
    .param .u64 p_part, .param .u32 p_maxch, .param .u32 p_nd, .param .u32 p_nsc, .param .u32 p_ngroups,
    .param .u32 p_span, .param .u32 p_half)
{
    .reg .pred %p, %vlo, %vhi, %ok, %inf, %grp;
    .reg .b32 %me, %lane, %warp, %g, %t, %kvh, %x, %nd, %nsc, %ngr, %c, %r0, %nr, %s, %u, %e, %d;
    .reg .b32 %span, %ce;
#if LOOP
    .reg .pred %fo, %fq;
#endif
    .reg .pred %hf, %hb;
    .reg .b32 %slo, %shi, %plo, %phi, %rlo, %rhi, %hh, %head, %nh, %nkv, %prows, %rr, %nb, %b, %maxp;
    .reg .b32 %sm, %vsm, %rowoff, %rowoffv, %kl, %vl, %key, %j, %jl, %dc, %r, %nch, %v, %maxch;
    .reg .b64 %a, %off, %tbl, %bb, %kb, %vb, %src, %qa, %qb;
    .reg .f32 %scale, %fx, %fy, %mlo, %mhi, %llo, %lhi, %nlo, %nhi, %alo, %ahi, %rs0, %rs1, %hx, %hy, %f;
    .reg .b32 %qf<32>, %ql<32>, %kf<4>, %pa<4>, %pl<4>;
    .reg .b16 %h0, %h1;
    .reg .f32 %S<8>, %O<64>;
#if FEW
    .reg .b32 %bo, %bq, %bn, %pg<4>;
#endif

    mov.u32 %me, %tid.x;
    and.b32 %lane, %me, 31;
    shr.u32 %warp, %me, 5;
    shr.u32 %g, %lane, 2;
    and.b32 %t, %lane, 3;
    mov.u32 %kvh, %ctaid.y;
    ld.param.u32 %nh, [p_nh];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %prows, [p_prows];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %nd, [p_nd];
    ld.param.u32 %nsc, [p_nsc];
    ld.param.u32 %ngr, [p_ngroups];
    ld.param.u32 %maxch, [p_maxch];

    // the item: (first chunk, chunks, first row, rows). A CTA walks up to
    // p_span consecutive chunks (each its own record: loads only)
    ld.param.u32 %span, [p_span];
    mov.u32 %x, %ctaid.x;
    add.u32 %u, %nsc, %span;
    sub.u32 %u, %u, 1;
    div.u32 %u, %u, %span;           // CTA slots over the shared chunks
    mul.lo.u32 %u, %u, %ngr;
    setp.lt.u32 %grp, %x, %u;
    @!%grp bra L_single;
    div.u32 %c, %x, %ngr;
    mul.lo.u32 %c, %c, %span;
    add.u32 %ce, %c, %span;
    min.u32 %ce, %ce, %nsc;
    rem.u32 %r0, %x, %ngr;
    shl.b32 %r0, %r0, 3;
    sub.u32 %nr, %nd, %r0;
    min.u32 %nr, %nr, 8;
    bra L_item;
L_single:
    sub.u32 %x, %x, %u;
    div.u32 %c, %x, %nd;
    mul.lo.u32 %c, %c, %span;
    add.u32 %c, %c, %nsc;
    add.u32 %ce, %c, %span;
    rem.u32 %r0, %x, %nd;
    mov.u32 %nr, 1;
L_item:
    // the first row's position: a single row's last chunk and block, the clamp
    ld.param.u64 %a, [p_pos];
    mul.wide.u32 %off, %r0, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %maxp, [%a];
    ld.param.u64 %a, [p_seq];
    add.u64 %a, %a, %off;
    ld.global.u32 %s, [%a];          // the table row (the group's pages are the same)
    shr.u32 %nch, %maxp, $(CL);
    add.u32 %nch, %nch, 1;           // chunks of the first row
    setp.ge.u32 %p, %c, %nch;
    @%p bra L_exit;
    min.u32 %ce, %ce, %nch;          // this CTA's chunks: c .. ce - 1
    // this lane's two query vectors: v = g (lo) and g + 8 (hi); slot v / 2, head v % 2
    and.b32 %hh, %g, 1;
    shr.u32 %slo, %g, 1;
    add.u32 %shi, %slo, 4;
    setp.lt.u32 %vlo, %slo, %nr;
    setp.lt.u32 %vhi, %shi, %nr;
    add.u32 %rlo, %r0, %slo;
    add.u32 %rhi, %r0, %shi;
    mov.u32 %plo, 0xFFFFFFFF;        // no mask for unused vectors (q = 0)
    mov.u32 %phi, 0xFFFFFFFF;
    ld.param.u64 %a, [p_pos];
    mul.wide.u32 %off, %rlo, 4;
    add.u64 %src, %a, %off;
    @%vlo ld.global.u32 %plo, [%src];
    mul.wide.u32 %off, %rhi, 4;
    add.u64 %src, %a, %off;
    @%vhi ld.global.u32 %phi, [%src];
    shl.b32 %head, %kvh, 1;
    add.u32 %head, %head, %hh;
    // q fragments (two f16 parts)
    ld.param.u64 %a, [p_q];
    shl.b32 %u, %t, 1;
    mad.lo.u32 %e, %rlo, %nh, %head;
    shl.b32 %e, %e, 7;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    add.u64 %qa, %a, %off;
    mad.lo.u32 %e, %rhi, %nh, %head;
    shl.b32 %e, %e, 7;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    add.u64 %qb, %a, %off;
#rep ks 0 8
#rep part 0 4
    mov.f32 %fx, 0f00000000;
    mov.f32 %fy, 0f00000000;
#if part % 2 == 0
    @%vlo ld.global.v2.f32 {%fx, %fy}, [%qa + $(ks * 64 + 16 * part)];
#else
    @%vhi ld.global.v2.f32 {%fx, %fy}, [%qb + $(ks * 64 + 16 * (part - 1))];
#endif
    cvt.rn.f16x2.f32 %qf$(4 * ks + part), %fy, %fx;
    mov.b32 {%h0, %h1}, %qf$(4 * ks + part);
    cvt.f32.f16 %hx, %h0;
    cvt.f32.f16 %hy, %h1;
    sub.f32 %hx, %fx, %hx;
    sub.f32 %hy, %fy, %hy;
    cvt.rn.f16x2.f32 %ql$(4 * ks + part), %hy, %hx;
#endrep
#endrep
    // ldmatrix lane addresses
    mov.u32 %sm, q3dm_sm;
    add.u32 %vsm, %sm, 16384;
    and.b32 %r, %lane, 7;
    shl.b32 %rowoff, %r, 8;
    add.u32 %rowoff, %rowoff, %sm;
    shr.u32 %kl, %lane, 3;
    and.b32 %e, %kl, 1;
    shl.b32 %e, %e, 3;
    add.u32 %e, %e, %r;
    shl.b32 %rowoffv, %e, 8;
    add.u32 %rowoffv, %rowoffv, %vsm;
    shr.u32 %vl, %lane, 4;
    // the page table row, K / V of this KV head
    ld.param.u64 %tbl, [p_table];
    ld.param.u32 %u, [p_tstride];
    mul.lo.u32 %u, %u, %s;
    mul.wide.u32 %off, %u, 4;
    add.u64 %tbl, %tbl, %off;
    ld.param.u64 %bb, [p_bb];
    mul.lo.u32 %rr, %nkv, 256;
    shl.b32 %u, %kvh, 8;
    cvt.u64.u32 %off, %u;
    ld.param.u64 %kb, [p_kbase];
    add.u64 %kb, %kb, %off;
    ld.param.u64 %vb, [p_vbase];
    add.u64 %vb, %vb, %off;


// one copy of the chunk's code per chunk a CTA may walk (NCH; unrolled:
// around a loop ptxas keeps 208 and more registers live instead of 168)
#rep sp 0 NCH
L_chunk_$(sp):
    // blocks of this chunk: CBLK, or up to the block of the (single) row
    shl.b32 %u, %c, $(CL);
    sub.u32 %u, %maxp, %u;
    shr.u32 %nb, %u, 6;
    add.u32 %nb, %nb, 1;
    min.u32 %nb, %nb, $(CBLK);
#rep i 0 64
    mov.f32 %O$(i), 0f00000000;
#endrep
    mov.f32 %mlo, 0fFF800000;
    mov.f32 %mhi, 0fFF800000;
    mov.f32 %llo, 0f00000000;
    mov.f32 %lhi, 0f00000000;
#if FEW
    // the chunk's key offsets, once: this thread the keys me + 128 i of the
    // chunk (clamped to the row as below), all table entries in one batch
#rep i 0 KREP
    shl.b32 %j, %c, $(CL);
    add.u32 %j, %j, %me;
    add.u32 %j, %j, $(128 * i);
    min.u32 %jl, %j, %maxp;
    div.u32 %e, %jl, %prows;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %tbl, %off;
    ld.global.u32 %pg$(i), [%a];
#endrep
    // ptxas may not sink the loads past a fence: they stay one batch
    fence.cta;
#rep i 0 KREP
    shl.b32 %j, %c, $(CL);
    add.u32 %j, %j, %me;
    add.u32 %j, %j, $(128 * i);
    min.u32 %jl, %j, %maxp;
    rem.u32 %u, %jl, %prows;
    cvt.u64.u32 %off, %pg$(i);
    mul.lo.u64 %off, %off, %bb;
    mul.wide.u32 %src, %u, %rr;
    add.u64 %off, %off, %src;
    shl.b32 %u, %me, 3;
    add.u32 %u, %u, %sm;
    st.shared.u64 [%u + $(66048 + 1024 * i)], %off;
#endrep
    mov.u32 %b, 0;
    mov.u32 %bq, 0;
    mov.u32 %bn, 0;
    bar.sync 0;
    bra L_copy_$(sp);
L_block_$(sp):
    bar.sync 0;                      // every warp is done with the buffer of block b - 1
    add.u32 %bq, %b, 1;              // the next block's copies fly while this one computes
    setp.ge.u32 %p, %bq, %nb;
    @%p bra L_last_$(sp);
    and.b32 %bn, %bq, 1;
    mul.lo.u32 %bn, %bn, 33280;
L_copy_$(sp):
#rep i 0 8
    add.u32 %e, %me, $(128 * i);
    shr.u32 %key, %e, 4;
    and.b32 %dc, %e, 15;
    shl.b32 %j, %bq, 6;
    add.u32 %j, %j, %key;            // the key within the chunk
    shl.b32 %u, %j, 3;
    add.u32 %u, %u, %sm;
    ld.shared.u64 %off, [%u + 66048];
    shl.b32 %u, %dc, 4;
    cvt.u64.u32 %src, %u;
    add.u64 %off, %off, %src;
    and.b32 %u, %key, 7;
    xor.b32 %u, %u, %dc;
    shl.b32 %u, %u, 4;
    shl.b32 %e, %key, 8;
    add.u32 %u, %u, %e;
    add.u32 %u, %u, %sm;
    add.u32 %u, %u, %bn;
    add.u64 %a, %kb, %off;
    cp.async.cg.shared.global [%u], [%a], 16;
    add.u64 %a, %vb, %off;
    cp.async.cg.shared.global [%u + 16384], [%a], 16;
#endrep
    cp.async.commit_group;
    setp.eq.u32 %p, %bq, 0;
    @%p bra L_block_$(sp);                 // block 0 is under way: now its successor
    cp.async.wait_group 1;
    bra L_go_$(sp);
L_last_$(sp):
    cp.async.wait_group 0;
L_go_$(sp):
    bar.sync 0;
    shl.b32 %u, %c, $(CL - 6);
    add.u32 %d, %u, %b;              // the absolute block
    and.b32 %bo, %b, 1;
    mul.lo.u32 %bo, %bo, 33280;      // its buffer
#else
    mov.u32 %b, 0;
L_block_$(sp):
    bar.sync 0;
    shl.b32 %u, %c, $(CL - 6);
    add.u32 %d, %u, %b;              // the absolute block
#rep i 0 8
    add.u32 %e, %me, $(128 * i);
    shr.u32 %key, %e, 4;
    and.b32 %dc, %e, 15;
    shl.b32 %j, %d, 6;
    add.u32 %j, %j, %key;
    min.u32 %jl, %j, %maxp;          // keys past the (first) row: its last row (finite, P = 0)
    div.u32 %e, %jl, %prows;
    rem.u32 %u, %jl, %prows;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %tbl, %off;
    ld.global.u32 %e, [%a];
    cvt.u64.u32 %off, %e;
    mul.lo.u64 %off, %off, %bb;
    mul.wide.u32 %src, %u, %rr;
    add.u64 %off, %off, %src;
    shl.b32 %u, %dc, 4;
    cvt.u64.u32 %src, %u;
    add.u64 %off, %off, %src;
    and.b32 %u, %key, 7;
    xor.b32 %u, %u, %dc;
    shl.b32 %u, %u, 4;
    shl.b32 %e, %key, 8;
    add.u32 %u, %u, %e;
    add.u32 %u, %u, %sm;
    add.u64 %a, %kb, %off;
    cp.async.cg.shared.global [%u], [%a], 16;
    add.u64 %a, %vb, %off;
    cp.async.cg.shared.global [%u + 16384], [%a], 16;
#endrep
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;

#endif

    // S = q K^T for this warp's 16 keys (n-tiles 2 w, 2 w + 1 of the block)
#rep i 0 8
    mov.f32 %S$(i), 0f00000000;
#endrep
    shl.b32 %e, %warp, 12;           // 16 keys x 256 B
#rep nt 0 2
#rep k 0 4
    add.u32 %u, %kl, $(4 * k);
    xor.b32 %u, %u, %r;
    shl.b32 %u, %u, 4;
    add.u32 %u, %u, %rowoff;
    add.u32 %u, %u, %e;
#if FEW
    add.u32 %u, %u, %bo;
#endif
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kf0, %kf1, %kf2, %kf3}, [%u + $(nt * 2048)];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)}, {%qf$(8 * k), %qf$(8 * k + 1), %qf$(8 * k + 2), %qf$(8 * k + 3)}, {%kf0, %kf1}, {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)}, {%ql$(8 * k), %ql$(8 * k + 1), %ql$(8 * k + 2), %ql$(8 * k + 3)}, {%kf0, %kf1}, {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)}, {%qf$(8 * k + 4), %qf$(8 * k + 5), %qf$(8 * k + 6), %qf$(8 * k + 7)}, {%kf2, %kf3}, {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)}, {%ql$(8 * k + 4), %ql$(8 * k + 5), %ql$(8 * k + 6), %ql$(8 * k + 7)}, {%kf2, %kf3}, {%S$(4 * nt), %S$(4 * nt + 1), %S$(4 * nt + 2), %S$(4 * nt + 3)};
#endrep
#endrep
    // scale, mask, the warp's row maxima
    shl.b32 %j, %d, 6;
    shl.b32 %u, %warp, 4;
    add.u32 %j, %j, %u;
    shl.b32 %u, %t, 1;
    add.u32 %j, %j, %u;              // key of c0 in n-tile 0
    mov.f32 %nlo, 0fFF800000;
    mov.f32 %nhi, 0fFF800000;
#rep nt 0 2
#rep cc 0 2
    add.u32 %u, %j, $(8 * nt + cc);
    setp.le.u32 %ok, %u, %plo;
    mul.f32 %S$(4 * nt + cc), %S$(4 * nt + cc), %scale;
    selp.f32 %S$(4 * nt + cc), %S$(4 * nt + cc), 0fFF800000, %ok;
    max.f32 %nlo, %nlo, %S$(4 * nt + cc);
    setp.le.u32 %ok, %u, %phi;
    mul.f32 %S$(4 * nt + 2 + cc), %S$(4 * nt + 2 + cc), %scale;
    selp.f32 %S$(4 * nt + 2 + cc), %S$(4 * nt + 2 + cc), 0fFF800000, %ok;
    max.f32 %nhi, %nhi, %S$(4 * nt + 2 + cc);
#endrep
#endrep
#rep m 0 2
    mov.b32 %u, %nlo;
    shfl.sync.bfly.b32 %u, %u, $(1 << m), 31, 0xffffffff;
    mov.b32 %f, %u;
    max.f32 %nlo, %nlo, %f;
    mov.b32 %u, %nhi;
    shfl.sync.bfly.b32 %u, %u, $(1 << m), 31, 0xffffffff;
    mov.b32 %f, %u;
    max.f32 %nhi, %nhi, %f;
#endrep
    max.f32 %nlo, %nlo, %mlo;
    max.f32 %nhi, %nhi, %mhi;
    // a = exp(m - m'), P = exp(s - m'); m' = -inf: a = 1, P = 0
    setp.eq.f32 %inf, %nlo, 0fFF800000;
    sub.f32 %alo, %mlo, %nlo;
    #EXP %alo, %alo
    selp.f32 %alo, 0f3F800000, %alo, %inf;
    mov.f32 %rs0, 0f00000000;
#rep nt 0 2
#rep cc 0 2
    sub.f32 %S$(4 * nt + cc), %S$(4 * nt + cc), %nlo;
    #EXP %S$(4 * nt + cc), %S$(4 * nt + cc)
    selp.f32 %S$(4 * nt + cc), 0f00000000, %S$(4 * nt + cc), %inf;
    add.f32 %rs0, %rs0, %S$(4 * nt + cc);
#endrep
#endrep
    setp.eq.f32 %inf, %nhi, 0fFF800000;
    sub.f32 %ahi, %mhi, %nhi;
    #EXP %ahi, %ahi
    selp.f32 %ahi, 0f3F800000, %ahi, %inf;
    mov.f32 %rs1, 0f00000000;
#rep nt 0 2
#rep cc 0 2
    sub.f32 %S$(4 * nt + 2 + cc), %S$(4 * nt + 2 + cc), %nhi;
    #EXP %S$(4 * nt + 2 + cc), %S$(4 * nt + 2 + cc)
    selp.f32 %S$(4 * nt + 2 + cc), 0f00000000, %S$(4 * nt + 2 + cc), %inf;
    add.f32 %rs1, %rs1, %S$(4 * nt + 2 + cc);
#endrep
#endrep
    mov.f32 %mlo, %nlo;
    mov.f32 %mhi, %nhi;
#rep m 0 2
    mov.b32 %u, %rs0;
    shfl.sync.bfly.b32 %u, %u, $(1 << m), 31, 0xffffffff;
    mov.b32 %f, %u;
    add.f32 %rs0, %rs0, %f;
    mov.b32 %u, %rs1;
    shfl.sync.bfly.b32 %u, %u, $(1 << m), 31, 0xffffffff;
    mov.b32 %f, %u;
    add.f32 %rs1, %rs1, %f;
#endrep
    fma.rn.f32 %llo, %llo, %alo, %rs0;
    fma.rn.f32 %lhi, %lhi, %ahi, %rs1;
#rep nd 0 16
    mul.f32 %O$(4 * nd), %O$(4 * nd), %alo;
    mul.f32 %O$(4 * nd + 1), %O$(4 * nd + 1), %alo;
    mul.f32 %O$(4 * nd + 2), %O$(4 * nd + 2), %ahi;
    mul.f32 %O$(4 * nd + 3), %O$(4 * nd + 3), %ahi;
#endrep
    // P (two f16 parts) as the A fragment of the warp's 16 keys
#rep i 0 4
    cvt.rn.f16x2.f32 %pa$(i), %S$(2 * i + 1), %S$(2 * i);
    mov.b32 {%h0, %h1}, %pa$(i);
    cvt.f32.f16 %hx, %h0;
    cvt.f32.f16 %hy, %h1;
    sub.f32 %hx, %S$(2 * i), %hx;
    sub.f32 %hy, %S$(2 * i + 1), %hy;
    cvt.rn.f16x2.f32 %pl$(i), %hy, %hx;
#endrep
    // O += P V over the warp's 16 keys
    shl.b32 %e, %warp, 12;
#rep k 0 8
    add.u32 %u, %vl, $(2 * k);
    xor.b32 %u, %u, %r;
    shl.b32 %u, %u, 4;
    add.u32 %u, %u, %rowoffv;
    add.u32 %u, %u, %e;
#if FEW
    add.u32 %u, %u, %bo;
#endif
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%kf0, %kf1, %kf2, %kf3}, [%u];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%O$(8 * k), %O$(8 * k + 1), %O$(8 * k + 2), %O$(8 * k + 3)}, {%pa0, %pa1, %pa2, %pa3}, {%kf0, %kf1}, {%O$(8 * k), %O$(8 * k + 1), %O$(8 * k + 2), %O$(8 * k + 3)};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%O$(8 * k), %O$(8 * k + 1), %O$(8 * k + 2), %O$(8 * k + 3)}, {%pl0, %pl1, %pl2, %pl3}, {%kf0, %kf1}, {%O$(8 * k), %O$(8 * k + 1), %O$(8 * k + 2), %O$(8 * k + 3)};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%O$(8 * k + 4), %O$(8 * k + 5), %O$(8 * k + 6), %O$(8 * k + 7)}, {%pa0, %pa1, %pa2, %pa3}, {%kf2, %kf3}, {%O$(8 * k + 4), %O$(8 * k + 5), %O$(8 * k + 6), %O$(8 * k + 7)};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%O$(8 * k + 4), %O$(8 * k + 5), %O$(8 * k + 6), %O$(8 * k + 7)}, {%pl0, %pl1, %pl2, %pl3}, {%kf2, %kf3}, {%O$(8 * k + 4), %O$(8 * k + 5), %O$(8 * k + 6), %O$(8 * k + 7)};
#endrep
    add.u32 %b, %b, 1;
    setp.lt.u32 %p, %b, %nb;
    @%p bra L_block_$(sp);

    // the warps' states to shared: O [w][v][128], then m, l [w][v]
    bar.sync 0;
    shl.b32 %u, %warp, 13;           // w x 16 x 128 x 4
    shl.b32 %e, %g, 9;               // v x 128 x 4
    add.u32 %u, %u, %e;
    shl.b32 %e, %t, 3;               // 2 t x 4
    add.u32 %u, %u, %e;
    add.u32 %u, %u, %sm;
#rep nd 0 16
    st.shared.v2.f32 [%u + $(32 * nd)], {%O$(4 * nd), %O$(4 * nd + 1)};
    st.shared.v2.f32 [%u + $(32 * nd + 4096)], {%O$(4 * nd + 2), %O$(4 * nd + 3)};
#endrep
    setp.ne.u32 %p, %t, 0;
    shl.b32 %u, %warp, 7;            // w x 16 x 8
    shl.b32 %e, %g, 3;
    add.u32 %u, %u, %e;
    add.u32 %u, %u, %sm;
    @!%p st.shared.v2.f32 [%u + 32768], {%mlo, %llo};
    @!%p st.shared.v2.f32 [%u + 32768 + 64], {%mhi, %lhi};
    bar.sync 0;
    // (the accumulators below live in O's registers, dead since the stores
    // above: A = O0..15, M = O16, L = O17, e_w = O18)
    // thread me: vector v = me / 8, dims 16 (me % 8) .. + 15
    shr.u32 %v, %me, 3;
    shr.u32 %u, %v, 1;               // slot
    setp.ge.u32 %p, %u, %nr;
    @%p bra L_next_$(sp);
    add.u32 %rlo, %r0, %u;           // its row
    and.b32 %hh, %v, 1;
    shl.b32 %head, %kvh, 1;
    add.u32 %head, %head, %hh;
    shl.b32 %e, %v, 3;
    add.u32 %e, %e, %sm;
    mov.f32 %O16, 0fFF800000;
#rep w 0 4
    ld.shared.f32 %f, [%e + $(32768 + 128 * w)];
    max.f32 %O16, %O16, %f;
#endrep
    mov.f32 %O17, 0f00000000;
#rep i 0 16
    mov.f32 %O$(i), 0f00000000;
#endrep
    shl.b32 %u, %v, 9;
    and.b32 %d, %me, 7;
    shl.b32 %d, %d, 6;               // 16 dims x 4
    add.u32 %u, %u, %d;
    add.u32 %u, %u, %sm;
#rep w 0 4
    ld.shared.v2.f32 {%f, %hx}, [%e + $(32768 + 128 * w)];
    sub.f32 %O18, %f, %O16;
    #EXP %O18, %O18
    fma.rn.f32 %O17, %hx, %O18, %O17;
#rep i 0 4
    ld.shared.v4.f32 {%rs0, %rs1, %hy, %f}, [%u + $(8192 * w + 16 * i)];
    fma.rn.f32 %O$(4 * i), %rs0, %O18, %O$(4 * i);
    fma.rn.f32 %O$(4 * i + 1), %rs1, %O18, %O$(4 * i + 1);
    fma.rn.f32 %O$(4 * i + 2), %hy, %O18, %O$(4 * i + 2);
    fma.rn.f32 %O$(4 * i + 3), %f, %O18, %O$(4 * i + 3);
#endrep
#endrep
    // the row's chunk count: one chunk -> A / L, else the record
    ld.param.u64 %a, [p_pos];
    mul.wide.u32 %off, %rlo, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %u, [%a];
    shr.u32 %u, %u, $(CL);
    setp.ne.u32 %p, %u, 0;
#if LOOP
    // A row of exactly two chunks, both walked by this CTA (a single row
    // from its chunk 0; nothing shared): merged here, with q3_attn_dec_merge's
    // instructions, instead of the merge launch. Chunk 0's (M, L, A) are
    // read back from its record (written before the next chunk's barriers).
    setp.eq.u32 %fo, %u, 1;
    setp.eq.u32 %fq, %nsc, 0;
    and.pred %fo, %fo, %fq;
    not.pred %fq, %grp;
    and.pred %fo, %fo, %fq;
    @!%fo bra L_nofold_$(sp);
    setp.eq.u32 %fq, %c, 0;
    @%fq bra L_record_$(sp);               // chunk 0: its record, read back below
    // chunk 1: (M0, L0, A0) of this thread's vector and dims from the record
    mad.lo.u32 %u, %rlo, %nh, %head;
    mul.lo.u32 %u, %u, %maxch;
    mul.lo.u32 %u, %u, $(HD + 4);
    ld.param.u64 %a, [p_part];
    mul.wide.u32 %off, %u, 4;
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%rs0, %rs1}, [%a];
    mov.f32 %hx, 0fFF800000;
    max.f32 %hx, %hx, %rs0;
    max.f32 %hx, %hx, %O16;          // the maximum of the two records
    sub.f32 %hy, %rs0, %hx;
    #EXP %hy, %hy
    mov.f32 %f, 0f00000000;
    fma.rn.f32 %f, %rs1, %hy, %f;
    sub.f32 %rs0, %O16, %hx;
    #EXP %rs0, %rs0
    fma.rn.f32 %O17, %O17, %rs0, %f;
    cvt.u64.u32 %off, %d;
    add.u64 %a, %a, %off;
#rep i 0 4
    ld.global.v4.f32 {%S0, %S1, %S2, %S3}, [%a + $(16 + 16 * i)];
#rep j 0 4
    mov.f32 %f, 0f00000000;
    fma.rn.f32 %S$(j), %S$(j), %hy, %f;
    fma.rn.f32 %O$(4 * i + j), %O$(4 * i + j), %rs0, %S$(j);
#endrep
#endrep
    bra L_direct_$(sp);
L_nofold_$(sp):
#endif
    @%p bra L_record_$(sp);
L_direct_$(sp):
#rep i 0 16
    div.rn.f32 %O$(i), %O$(i), %O17;
#endrep
    mad.lo.u32 %u, %rlo, %nh, %head;
    shl.b32 %u, %u, 7;
    shr.u32 %d, %d, 2;               // first dim
    add.u32 %u, %u, %d;
    ld.param.u64 %a, [p_out];
    // p_half: 0 = f32 [R][n_head * 128]; 1 / 2 = the output rounded (rn) to
    // f16 / bf16 into p_out as 16-bit, for the linear that reads it
    ld.param.u32 %x, [p_half];        // (%x, %u, %e, %d, %v: free here)
    setp.ne.u32 %hf, %x, 0;
    @%hf bra L_out_half_$(sp);
    mul.wide.u32 %off, %u, 4;
    add.u64 %a, %a, %off;
#rep i 0 4
    st.global.v4.f32 [%a + $(16 * i)], {%O$(4 * i), %O$(4 * i + 1), %O$(4 * i + 2), %O$(4 * i + 3)};
#endrep
    bra L_next_$(sp);
L_out_half_$(sp):
    setp.eq.u32 %hb, %x, 2;
    mul.wide.u32 %off, %u, 2;
    add.u64 %a, %a, %off;
#rep i 0 2
    @%hb cvt.rn.bf16x2.f32 %u, %O$(8 * i + 1), %O$(8 * i);
    @!%hb cvt.rn.f16x2.f32 %u, %O$(8 * i + 1), %O$(8 * i);
    @%hb cvt.rn.bf16x2.f32 %e, %O$(8 * i + 3), %O$(8 * i + 2);
    @!%hb cvt.rn.f16x2.f32 %e, %O$(8 * i + 3), %O$(8 * i + 2);
    @%hb cvt.rn.bf16x2.f32 %d, %O$(8 * i + 5), %O$(8 * i + 4);
    @!%hb cvt.rn.f16x2.f32 %d, %O$(8 * i + 5), %O$(8 * i + 4);
    @%hb cvt.rn.bf16x2.f32 %v, %O$(8 * i + 7), %O$(8 * i + 6);
    @!%hb cvt.rn.f16x2.f32 %v, %O$(8 * i + 7), %O$(8 * i + 6);
    st.global.v4.b32 [%a + $(16 * i)], {%u, %e, %d, %v};
#endrep
    bra L_next_$(sp);
L_record_$(sp):
    mad.lo.u32 %u, %rlo, %nh, %head;
    mad.lo.u32 %u, %u, %maxch, %c;
    mul.lo.u32 %u, %u, $(HD + 4);
    ld.param.u64 %a, [p_part];
    mul.wide.u32 %off, %u, 4;
    add.u64 %a, %a, %off;
    and.b32 %e, %me, 7;
    setp.ne.u32 %p, %e, 0;
    @!%p st.global.v2.f32 [%a], {%O16, %O17};
    cvt.u64.u32 %off, %d;
    add.u64 %a, %a, %off;
#rep i 0 4
    st.global.v4.f32 [%a + $(16 + 16 * i)], {%O$(4 * i), %O$(4 * i + 1), %O$(4 * i + 2), %O$(4 * i + 3)};
#endrep
L_next_$(sp):
#if LOOP
    // the CTA's next chunk (every thread comes through here: the barriers
    // of the next chunk's loads need them all)
    add.u32 %c, %c, 1;
    setp.ge.u32 %p, %c, %ce;
    @%p bra L_exit;
#endif
#endrep
L_exit:
    ret;
}
