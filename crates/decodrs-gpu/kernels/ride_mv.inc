// The pieces of ride_mv.ptx: entry parameters, the split of the grid between
// the routed experts and the shared expert's products, and the bodies of the
// shared products (one per format, each in its own scope).

// MV_PARAMS (the routed experts' call) + the shared products' cols / np / nt
// (p_s*), five products (p_o .. p_y, as MV_MANY_PARAMS) and their formats
// (byte j of p_fmt: 0 Q2_0, 1 Q3_K, 2 Q4_K, 3 Q5_K, 4 Q6_K, 5 IQ4_XS,
// 6 Q4_0, 7 Q5_0, 8 IQ4_NL, 9 Q8_0)
#macro RIDE_PARAMS name
.visible .entry $(name)(
    .param .u64 p_w, .param .u64 p_ms, .param .u64 p_ids, .param .u32 p_nmat,
    .param .u64 p_xq, .param .u64 p_xd, .param .u32 p_xdiv, .param .u64 p_sc,
    .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_np,
    .param .u32 p_nt, .param .u32 p_scols, .param .u32 p_snp, .param .u32 p_snt,
    .param .u64 p_o0, .param .u64 p_w0, .param .u64 p_q0, .param .u64 p_d0, .param .u64 p_y0,
    .param .u64 p_o1, .param .u64 p_w1, .param .u64 p_q1, .param .u64 p_d1, .param .u64 p_y1,
    .param .u64 p_o2, .param .u64 p_w2, .param .u64 p_q2, .param .u64 p_d2, .param .u64 p_y2,
    .param .u64 p_o3, .param .u64 p_w3, .param .u64 p_q3, .param .u64 p_d3, .param .u64 p_y3,
    .param .u64 p_o4, .param .u64 p_w4, .param .u64 p_q4, .param .u64 p_d4, .param .u64 p_y4,
    .param .u64 p_fmt)
#endmacro

// Rows ctaid.y < p_np of the grid are the routed call's CTAs: fall through
// to its body. The rows after hold the shared products' tiles, tile =
// (ctaid.y - p_np) * nctaid.x + ctaid.x (past the last: exit); branch to
// the body of the product's format.
#macro RIDE_HEAD
    .reg .pred %xp;
    .reg .b32 %xt, %xe, %xc, %xf;
    .reg .b64 %xa, %xfm;
    ld.param.u32 %xe, [p_np];
    mov.u32 %xt, %ctaid.y;
    setp.lt.u32 %xp, %xt, %xe;
    @%xp bra L_ride_routed;
    sub.u32 %xt, %xt, %xe;
    mov.u32 %xc, %nctaid.x;
    mov.u32 %xe, %ctaid.x;
    mad.lo.u32 %xt, %xt, %xc, %xe;
    ld.param.u64 %xa, [p_o4];
    cvt.u32.u64 %xe, %xa;
    setp.ge.u32 %xp, %xt, %xe;
    @%xp ret;
    // the product of this tile, then its format code
    ld.param.u64 %xfm, [p_fmt];
    mov.u32 %xc, 4;
#rep j 0 5
    ld.param.u64 %xa, [p_o$(4 - j)];
    cvt.u32.u64 %xe, %xa;
    setp.lt.u32 %xp, %xt, %xe;
    @%xp mov.u32 %xc, $(4 - j);
#endrep
    shl.b32 %xc, %xc, 3;
    shr.b64 %xfm, %xfm, %xc;
    cvt.u32.u64 %xf, %xfm;
    and.b32 %xf, %xf, 255;
#rep f 0 10
    setp.eq.u32 %xp, %xf, $(f);
    @%xp bra L_ride_f$(f);
#endrep
    ret;
L_ride_routed:
#endmacro

// The shared products' bodies (several products, MANY = 1: the bits of
// their *_mv_many / qmix_mv_many_d / *_mv_gin kernels). GLUIN: the input is
// a gate/up pair (the shared expert's down product).
#macro RIDE_SHARED GLUIN
#def MVP p_s
L_ride_f0:
    {
    #Q2_MV_BODY 1, 0, $(GLUIN)
    }
L_ride_f1:
    {
    #KQ_MV_BODY 1, 2, 1, 16, 0, 4, 0, 1, 0, $(GLUIN)
    }
L_ride_f2:
    {
    #KQ_MV_BODY 1, 4, 0, 32, 1, 0, 0, 1, 0, $(GLUIN)
    }
L_ride_f3:
    {
    #KQ_MV_BODY 1, 4, 1, 32, 1, 0, 0, 1, 0, $(GLUIN)
    }
L_ride_f4:
    {
    #KQ_MV_BODY 1, 4, 2, 16, 0, 32, 0, 1, 0, $(GLUIN)
    }
L_ride_f5:
    {
    #KQ_MV_BODY 1, 4, 0, 32, 0, 0, 1, 1, 0, $(GLUIN)
    }
L_ride_f6:
    {
    #KQ_MV_BODY 1, 4, 0, 32, 0, 8, 0, 0, 0, $(GLUIN)
    }
L_ride_f7:
    {
    #KQ_MV_BODY 1, 4, 1, 32, 0, 16, 0, 0, 0, $(GLUIN)
    }
L_ride_f8:
    {
    #KQ_MV_BODY 1, 4, 0, 32, 0, 0, 1, 0, 0, $(GLUIN)
    }
L_ride_f9:
    {
    #Q8_MV_BODY 1, 0, $(GLUIN)
    }
#def MVP p_
#endmacro
