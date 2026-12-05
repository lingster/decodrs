// The epilogues of the quantized hyper-connection mixer's products
// (qhc_mv.ptx, Qwen4-35B-A3B): q_mv.inc expands them under MANY == 4 and
// HCLO. Expects inkg_math.inc (SIGMOID) and q4g_common.inc (SILU).

// HC post (MANY 4): the four stream sums g_s (stream 0 in %tot; each summed
// as the product alone sums it), then q4g_hc_post's gate and mean:
// cur[pair][j] = (((0 + xn_0 sig(g_0)) + xn_1 sig(g_1)) + ...) * p_inv,
// j = tile * 32 + lane < n = rows / 4, xn[pair][s][j]
#macro MV_HCPOST
    .reg .f32 %hg<4>, %hx, %he, %hcur, %hinv;
    .reg .b32 %hn, %hj, %hk;
    .reg .b64 %hxa, %hnb;
    mov.f32 %hg0, %tot;
#rep s 1 4
    mov.f32 %hg$(s), 0f00000000;
    mov.u32 %hk, 0;
L_hp$(UID)_$(s):
    ld.shared.f32 %fi, [%v];
    add.rn.f32 %hg$(s), %hg$(s), %fi;
    add.u32 %v, %v, %u;
    add.u32 %hk, %hk, 1;
    setp.lt.u32 %p, %hk, %ng;
    @%p bra L_hp$(UID)_$(s);
#endrep
    shr.u32 %hn, %rows, 2;
    mad.lo.u32 %hj, %tile, 32, %lane;
    setp.ge.u32 %p, %hj, %hn;
    @%p bra L_sum_next;
    shl.b32 %u, %tk, 2;
    add.u32 %u, %u, %lst;
    ld.shared.u32 %pair, [%u];
    shl.b32 %t, %pair, 2;
    mad.lo.u32 %t, %t, %hn, %hj;
    mul.wide.u32 %off, %t, 4;
    ld.param.u64 %hxa, [p_xn];
    add.u64 %hxa, %hxa, %off;
    mul.wide.u32 %hnb, %hn, 4;
    mov.f32 %hcur, 0f00000000;
#rep s 0 4
    ld.global.f32 %hx, [%hxa];
    #SIGMOID %hg$(s), %hg$(s), %he
    mul.rn.f32 %hx, %hx, %hg$(s);
    add.rn.f32 %hcur, %hcur, %hx;
    add.u64 %hxa, %hxa, %hnb;
#endrep
    ld.param.f32 %hinv, [p_inv];
    mul.rn.f32 %hcur, %hcur, %hinv;
    mad.lo.u32 %t, %pair, %hn, %hj;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %ysel, %off;
    st.global.f32 [%a], %hcur;
#endmacro

// HCLO: product %hcj's epilogue mode from p_hcm, q4g_hc_lo's instructions
// on %tot (1: silu(tot * inv), 2: tot * inv)
#macro MV_HCLO
    .reg .b64 %hm;
    .reg .b32 %hmd;
    .reg .f32 %hiv, %he2, %hr;
    .reg .pred %hq;
    ld.param.u64 %hm, [p_hcm];
    shl.b32 %hmd, %hcj, 3;
    shr.b64 %hm, %hm, %hmd;
    cvt.u32.u64 %hmd, %hm;
    and.b32 %hmd, %hmd, 255;
    setp.eq.u32 %hq, %hmd, 0;
    @%hq bra L_hl$(UID);
    ld.param.f32 %hiv, [p_inv];
    mul.rn.f32 %tot, %tot, %hiv;
    setp.eq.u32 %hq, %hmd, 2;
    @%hq bra L_hl$(UID);
    #SILU %hr, %tot, %he2
    mov.f32 %tot, %hr;
L_hl$(UID):
#endmacro
