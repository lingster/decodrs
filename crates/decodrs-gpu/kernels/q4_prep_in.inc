// q4_prep (kernels/q4_prep.ptx), inline: the job of CTA y. Sets mode (0 query,
// 1 K, 2 indexer query, 3 pool), hh (the head), the thread's two input
// elements x0 x1 and gamma g0 g1, half / li (128-element vectors: li = me % 64)
// and, for a completing pool, rp (its first position) and %pool. The V row
// (mode 1) and the raw key (mode 3, threads 64..127) are stored here.
    setp.ne.u32 %half, %me, %me;     // false
    mov.u32 %li, %me;
    mov.u32 %hh, %y;
    setp.lt.u32 %p, %y, %nh;
    @!%p bra L_in_k;
    mov.u32 %mode, 0;
    mad.lo.u32 %e, %t, %nh, %y;
    shl.b32 %e, %e, 9;               // (query | gate) of 2 x 256
    shl.b32 %u, %me, 1;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_qg];
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%x0, %x1}, [%a];
    ld.param.u64 %a, [p_qn];
    bra L_in_g256;
L_in_k:
    sub.u32 %hh, %y, %nh;
    setp.lt.u32 %p, %hh, %nkv;
    @!%p bra L_in_i;
    mov.u32 %mode, 1;
    mad.lo.u32 %e, %t, %nkv, %hh;
    shl.b32 %e, %e, 8;
    shl.b32 %u, %me, 1;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_k];
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%x0, %x1}, [%a];
    ld.param.u64 %a, [p_v];
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%y0, %y1}, [%a];
    // the element pair's byte offset in the K and V rows of the pool
    shl.b32 %e, %nkv, 9;             // row bytes
    mul.wide.u32 %koff, %rowin, %e;
    add.u64 %koff, %koff, %blkoff;
    shl.b32 %e, %hh, 9;
    shl.b32 %u, %me, 2;
    add.u32 %e, %e, %u;
    cvt.u64.u32 %off, %e;
    add.u64 %koff, %koff, %off;
    cvt.rn.f16.f32 %h0, %y0;
    cvt.rn.f16.f32 %h1, %y1;
    mov.b32 %w, {%h0, %h1};
    ld.param.u64 %a, [p_vbase];
    add.u64 %a, %a, %koff;
    st.global.u32 [%a], %w;
    ld.param.u64 %a, [p_kn];
L_in_g256:
    mul.wide.u32 %off, %me, 8;
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%g0, %g1}, [%a];
    bra L_in_done;
L_in_i:
    setp.eq.u32 %half, %me, %me;     // true
    and.b32 %li, %me, 63;
    shr.u32 %u, %me, 6;              // which vector of the CTA
    sub.u32 %e, %hh, %nkv;           // c
    shr.u32 %w, %ih, 1;
    setp.lt.u32 %p, %e, %w;
    @!%p bra L_in_pool;
    mov.u32 %mode, 2;
    shl.b32 %hh, %e, 1;
    add.u32 %hh, %hh, %u;
    mad.lo.u32 %e, %t, %ih, %hh;
    shl.b32 %e, %e, 7;
    shl.b32 %u, %li, 1;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_qraw];
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%x0, %x1}, [%a];
    ld.param.u64 %a, [p_iqn];
    bra L_in_g128;
L_in_pool:
    mov.u32 %mode, 3;
    mov.f32 %x0, 0f00000000;
    mov.f32 %x1, 0f00000000;
    setp.ne.u32 %p, %u, 0;
    @%p bra L_in_rawapp;
    add.u32 %e, %pos, 1;
    rem.u32 %e, %e, %ratio;
    setp.eq.u32 %pool, %e, 0;
    @!%pool bra L_in_g128k;
    // mean of the pool's raw keys in position order, from 0
    add.u32 %rp, %pos, 1;
    sub.u32 %rp, %rp, %ratio;
    ld.param.u64 %a, [p_span];
    mul.wide.u32 %off, %s, 8;
    add.u64 %a, %a, %off;
    ld.global.u32 %f0, [%a];
    sub.u32 %f0, %t, %f0;            // rows of the sequence before t in the call
    mov.u32 %i, 0;
L_in_mean:
    add.u32 %pp, %rp, %i;
    sub.u32 %back, %pos, %pp;
    setp.le.u32 %p, %back, %f0;
    @!%p bra L_in_cache;
    sub.u32 %e, %t, %back;           // a row of this call: its input, as stored
    shl.b32 %e, %e, 7;
    shl.b32 %u, %li, 1;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_raw];
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%y0, %y1}, [%a];
    cvt.rn.f16.f32 %h0, %y0;
    cvt.rn.f16.f32 %h1, %y1;
    bra L_in_add;
L_in_cache:
    div.u32 %e, %pp, %prows;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %tbl, %off;
    ld.global.u32 %e, [%a];
    cvt.u64.u32 %b, %e;
    mul.lo.u64 %b, %b, %bb;
    rem.u32 %e, %pp, %prows;
    shl.b32 %e, %e, 8;
    shl.b32 %u, %li, 2;
    add.u32 %e, %e, %u;
    cvt.u64.u32 %off, %e;
    add.u64 %b, %b, %off;
    ld.param.u64 %a, [p_rbase];
    add.u64 %a, %a, %b;
    ld.global.u32 %w, [%a];
    mov.b32 {%h0, %h1}, %w;
L_in_add:
    cvt.f32.f16 %y0, %h0;
    cvt.f32.f16 %y1, %h1;
    add.rn.f32 %x0, %x0, %y0;
    add.rn.f32 %x1, %x1, %y1;
    add.u32 %i, %i, 1;
    setp.lt.u32 %p, %i, %ratio;
    @%p bra L_in_mean;
    cvt.rn.f32.u32 %f, %ratio;
    div.rn.f32 %x0, %x0, %f;
    div.rn.f32 %x1, %x1, %f;
L_in_g128k:
    ld.param.u64 %a, [p_ikn];
    bra L_in_g128;
L_in_rawapp:
    // threads 64..127: row t's raw key, f16 at its position
    shl.b32 %e, %t, 7;
    shl.b32 %u, %li, 1;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_raw];
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%y0, %y1}, [%a];
    cvt.rn.f16.f32 %h0, %y0;
    cvt.rn.f16.f32 %h1, %y1;
    mov.b32 %w, {%h0, %h1};
    shl.b32 %e, %rowin, 8;
    shl.b32 %u, %li, 2;
    add.u32 %e, %e, %u;
    cvt.u64.u32 %off, %e;
    add.u64 %off, %off, %blkoff;
    ld.param.u64 %a, [p_rbase];
    add.u64 %a, %a, %off;
    st.global.u32 [%a], %w;
    ld.param.u64 %a, [p_ikn];
L_in_g128:
    mul.wide.u32 %off, %li, 8;
    add.u64 %a, %a, %off;
    ld.global.v2.f32 {%g0, %g1}, [%a];
L_in_done:
