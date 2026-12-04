// q4_prep (kernels/q4_prep.ptx), inline: the job's result. Mode 0: query f32
// [t][nh][256]; 1: K f16 into the cache; 2: indexer query f32 [t][ih][128];
// 3: the completed pool's key, f16 (threads 0..63, when %pool).
    setp.eq.u32 %p, %mode, 0;
    @!%p bra L_out_k;
    mad.lo.u32 %e, %t, %nh, %hh;
    shl.b32 %e, %e, 8;
    shl.b32 %u, %me, 1;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_q];
    add.u64 %a, %a, %off;
    st.global.v2.f32 [%a], {%y0, %y1};
    bra L_exit;
L_out_k:
    cvt.rn.f16.f32 %h0, %y0;
    cvt.rn.f16.f32 %h1, %y1;
    mov.b32 %w, {%h0, %h1};
    setp.eq.u32 %p, %mode, 1;
    @!%p bra L_out_i;
    ld.param.u64 %a, [p_kbase];
    add.u64 %a, %a, %koff;
    st.global.u32 [%a], %w;
    bra L_exit;
L_out_i:
    setp.eq.u32 %p, %mode, 2;
    @!%p bra L_out_pool;
    mad.lo.u32 %e, %t, %ih, %hh;
    shl.b32 %e, %e, 7;
    shl.b32 %u, %li, 1;
    add.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    ld.param.u64 %a, [p_iq];
    add.u64 %a, %a, %off;
    st.global.v2.f32 [%a], {%y0, %y1};
    bra L_exit;
L_out_pool:
    @!%pool bra L_exit;
    div.u32 %e, %rowin, %ratio;
    shl.b32 %e, %e, 8;
    shl.b32 %u, %li, 2;
    add.u32 %e, %e, %u;
    cvt.u64.u32 %off, %e;
    add.u64 %off, %off, %blkoff;
    ld.param.u64 %a, [p_obase];
    add.u64 %a, %a, %off;
    st.global.u32 [%a], %w;
