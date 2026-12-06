// The pair loop head and tail of the few-row kernels (q_mv.ptx): stage a
// group's activations of the chunk (cp.async of int8, or rounding f32 rows
// in place) and store a pair's group sum.

// group g's pair loop: %xs = the pair's staged activations of group g,
// the group sum goes to part[(g * nt + tk) * 32 + lane]
#macro TOK_HEAD
    #TOK_STAGE 0
    #TOK_LOOP
#endmacro

// stage group g's activations of the chunk (a kernel may issue its weight
// loads before and decode them after, so that the two round trips overlap)
// GLUIN: the f32 rows are a gate/up pair, x = silu_mul(g, u) with u at
// + np * cols floats (linear_q_glu_down), rounded as q8_act rounds x.
#macro TOK_STAGE GLUIN
    // every lane is done reading the previous group's staged activations
    // before any lane overwrites them (lanes need not run in step: WAR
    // hazard reported by compute-sanitizer racecheck without this)
    bar.warp.sync 0xffffffff;
    setp.eq.u64 %ps, %xq, 0;
    @!%ps bra L_stage;
    // p_xq == 0: p_xd is the f32 rows; round group g of each pair here, as
    // q8_act does (lane: columns 4 * lane .. + 3, block lane / 8)
    mov.u32 %tk, 0;
L_fq:
    setp.ge.u32 %ps, %tk, %L;
    @%ps bra L_fq_done;
    shl.b32 %t, %tk, 2;
    add.u32 %t, %t, %lsx;
    ld.shared.u32 %xr, [%t];
    shl.b32 %t, %ga, 7;
    add.u32 %t, %t, %xr;
    mad.lo.u32 %t, %lane, 4, %t;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %xd, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%a];
#if GLUIN
    mul.wide.u32 %off, %np, %cols;
    shl.b64 %off, %off, 2;
    add.u64 %a, %a, %off;
    ld.global.nc.v4.f32 {%gu0, %gu1, %gu2, %gu3}, [%a];
#rep k 0 4
    // silu_mul's instructions (elem.ptx)
    #EXPNEG %gue, %f$(k)
    add.f32 %gue, %gue, $(f32 1.0);
    div.rn.f32 %f$(k), %f$(k), %gue;
    mul.f32 %f$(k), %f$(k), %gu$(k);
#endrep
#endif
    abs.f32 %am, %f0;
    abs.f32 %fs, %f1;
    max.f32 %am, %am, %fs;
    abs.f32 %fs, %f2;
    max.f32 %am, %am, %fs;
    abs.f32 %fs, %f3;
    max.f32 %am, %am, %fs;
#rep k 0 3
    mov.b32 %t, %am;
    shfl.sync.bfly.b32 %t, %t, $(1 << k), 31, 0xffffffff;
    mov.b32 %fs, %t;
    max.f32 %am, %am, %fs;
#endrep
    div.rn.f32 %fd, %am, $(ACT_QMAX_F32);
    setp.gt.f32 %pq, %am, 0f00000000;
#rep k 0 4
    div.rn.f32 %fs, %f$(k), %fd;
    cvt.rni.s32.f32 %q$(k), %fs;
    selp.b32 %q$(k), %q$(k), 0, %pq;
#endrep
    prmt.b32 %q0, %q0, %q1, 0x0040;
    prmt.b32 %q2, %q2, %q3, 0x0040;
    prmt.b32 %q0, %q0, %q2, 0x5410;
    mad.lo.u32 %dst, %tk, 144, %stg;
    shl.b32 %t, %lane, 2;
    add.u32 %t, %t, %dst;
    st.shared.u32 [%t], %q0;
    and.b32 %t, %lane, 7;
    setp.ne.u32 %pq, %t, 0;
    shr.u32 %t, %lane, 1;
    add.u32 %t, %t, %dst;
    @!%pq st.shared.f32 [%t + 128], %fd;
    add.u32 %tk, %tk, 1;
    bra.uni L_fq;
L_fq_done:
    bar.warp.sync 0xffffffff;
    bra.uni L_staged;
L_stage:
    // stage group g's activations of the chunk's pairs (128 code bytes and
    // 4 scales = 9 x 16 bytes each) in this warp's area, all in flight at
    // once, then run the pairs from shared memory
#rep i 0 6
    add.u32 %tk, %lt, $(3 * i);
    setp.lt.u32 %ps, %tk, %L;
    setp.lt.and.u32 %ps, %lt, 3, %ps;
    @!%ps bra L_stg$(i);
    shl.b32 %t, %tk, 2;
    add.u32 %t, %t, %lsx;
    ld.shared.u32 %xr, [%t];
    mad.lo.u32 %dst, %tk, 144, %stg;
    shl.b32 %t, %lc, 4;
    add.u32 %dst, %dst, %t;
    setp.lt.u32 %ps, %lc, 8;
    cvt.u64.u32 %off, %xr;
    @%ps bra L_sq$(i);
    shr.u64 %off, %off, 3;
    shl.b32 %t, %ga, 4;
    add.u64 %a, %xd, %off;
    bra.uni L_sa$(i);
L_sq$(i):
    shl.b32 %t, %ga, 7;
    shl.b32 %v, %lc, 4;
    add.u32 %t, %t, %v;
    add.u64 %a, %xq, %off;
L_sa$(i):
    cvt.u64.u32 %off, %t;
    add.u64 %a, %a, %off;
    cp.async.ca.shared.global [%dst], [%a], 16;
L_stg$(i):
#endrep
    cp.async.wait_all;
    bar.warp.sync 0xffffffff;
L_staged:
#endmacro

// the head of the pair loop over the staged activations
#macro TOK_LOOP
    mov.u32 %tk, 0;
L_tok:
    mad.lo.u32 %xs, %tk, 144, %stg;
#endmacro

#macro TOK_TAIL
#if SPLITK
    mov.u32 %t, %ctaid.x;
    mad.lo.u32 %t, %t, %nt, %tk;
    mad.lo.u32 %t, %t, %ngl, %g;
    mad.lo.u32 %t, %t, 32, %lane;
    mul.wide.u32 %off, %t, 4;
    ld.param.u64 %sk_a, [p_sk_part];
    add.u64 %sk_a, %sk_a, %off;
    st.global.cg.f32 [%sk_a], %acc;
#else
    mad.lo.u32 %t, %g, %nt, %tk;
    mad.lo.u32 %t, %t, 32, %lane;
    shl.b32 %t, %t, 2;
    add.u32 %t, %t, %part;
    st.shared.f32 [%t], %acc;
#endif
    add.u32 %tk, %tk, 1;
    setp.lt.u32 %p, %tk, %L;
    @%p bra L_tok;
#endmacro

