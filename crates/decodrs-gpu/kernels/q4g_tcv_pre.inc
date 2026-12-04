// q4g_tcv_downp phase P: the pre kernel (q4g_mix.ptx q4g_mix_pre) for
// stream s = this CTA's group (n = 2560: a 2560-column group is one
// stream) of rows 0 .. R - 1 (R <= 2), bit for bit: thread tx takes the
// quads j = tx and tx + 320 (the pre kernel's warps warp and warp + 10),
// the combine (slots in order, then the shared expert; res + o * 2
// sigmoid(inj)), the squares per quad (fma), the butterfly per 32 quads,
// the 20 warp sums added in order from 0, the scale, xn = (r scale) gamma.
// Leaves xn of the rows in PX [2][2560] and the combined res in PR.
#macro TCV_PRE PX, PR, PW
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pwts, [p_wts];
    setp.ne.u64 %hadd, %pout, 0;
    setp.ne.u64 %hmoe, %pwts, 0;
    and.pred %hmoe, %hmoe, %hadd;
    ld.param.u32 %kslots, [p_kslot];
    ld.param.f32 %eps, [p_eps];
    mov.u32 %c, %tid.x;
    mov.u32 %pq, 0;
L_pre_row:
    setp.ge.u32 %p, %pq, %nr;
    @%p bra L_pre_done;
    // the gate 2 sigmoid(inj[t][s])
    @!%hadd bra L_pre_g;
    ld.param.u64 %a, [p_injin];
    shl.b32 %u, %pq, 2;
    add.u32 %u, %u, %gi;
    mul.wide.u32 %wst, %u, 4;
    add.u64 %a, %a, %wst;
    ld.global.f32 %pg, [%a];
    #SIGMOID %pg, %pg, %e
    add.f32 %pg, %pg, %pg;
L_pre_g:
#rep qq 0 2
    // quad j = tx + 320 qq: channels 4 j .. of stream gi
    mov.u32 %u, %tid.x;
    add.u32 %u, %u, $(320 * qq);
    shl.b32 %pi4, %u, 2;
    // res[t][s][i4]
    shl.b32 %u, %pq, 2;
    add.u32 %u, %u, %gi;
    mad.lo.u32 %u, %u, 2560, %pi4;
    mul.wide.u32 %wst, %u, 4;
    ld.param.u64 %a, [p_res];
    add.u64 %a, %a, %wst;
    ld.global.v4.f32 {%pr$(4*qq), %pr$(4*qq+1), %pr$(4*qq+2), %pr$(4*qq+3)}, [%a];
    @!%hadd bra L_pre_sq$(qq);
    // o: plain out[t][i4] or the MoE sum
    mad.lo.u32 %u, %pq, 2560, %pi4;
    mul.wide.u32 %wst, %u, 4;
    @%hmoe bra L_pre_moe$(qq);
    add.u64 %a, %pout, %wst;
    ld.global.v4.f32 {%po0, %po1, %po2, %po3}, [%a];
    bra L_pre_add$(qq);
L_pre_moe$(qq):
    ld.param.u64 %a, [p_sh];
    add.u64 %a, %a, %wst;
    ld.global.v4.f32 {%pv0, %pv1, %pv2, %pv3}, [%a];
    ld.param.u64 %a, [p_sg];
    mul.wide.u32 %wst, %pq, 4;
    add.u64 %a, %a, %wst;
    ld.global.f32 %pwt, [%a];
#rep h 0 4
    mov.f32 %po$(h), 0f00000000;
#endrep
    // slots in groups of 10, a group's loads in flight together
    mov.u32 %pj, 0;
L_pre_slot$(qq):
    setp.ge.u32 %p, %pj, %kslots;
    @%p bra L_pre_slots$(qq);
#rep z 0 10
    add.u32 %u, %pj, $(z);
    setp.lt.u32 %pk$(z), %u, %kslots;
    mad.lo.u32 %u, %pq, %kslots, %u;
    mul.wide.u32 %wst, %u, 4;
    add.u64 %a, %pwts, %wst;
    @%pk$(z) ld.global.f32 %pkw$(z), [%a];
    mad.lo.u32 %u, %u, 2560, %pi4;
    mul.wide.u32 %wst, %u, 4;
    add.u64 %a, %pout, %wst;
    @%pk$(z) ld.global.v4.f32 {%pkv$(4*z), %pkv$(4*z+1), %pkv$(4*z+2), %pkv$(4*z+3)}, [%a];
#endrep
#rep z 0 10
    @!%pk$(z) bra L_pre_slots$(qq);
#rep h 0 4
    mul.rn.f32 %f, %pkv$(4*z+h), %pkw$(z);
    add.rn.f32 %po$(h), %po$(h), %f;
#endrep
#endrep
    add.u32 %pj, %pj, 10;
    bra L_pre_slot$(qq);
L_pre_slots$(qq):
#rep h 0 4
    mul.rn.f32 %pv$(h), %pv$(h), %pwt;
    add.rn.f32 %po$(h), %po$(h), %pv$(h);
#endrep
L_pre_add$(qq):
#rep h 0 4
    mul.rn.f32 %f, %po$(h), %pg;
    add.rn.f32 %pr$(4*qq+h), %pr$(4*qq+h), %f;
#endrep
L_pre_sq$(qq):
    mov.f32 %pss$(qq), 0f00000000;
#rep h 0 4
    fma.rn.f32 %pss$(qq), %pr$(4*qq+h), %pr$(4*qq+h), %pss$(qq);
#endrep
    #BFLY_SUM %pss$(qq), %u, %f
#endrep
    // warp sums: PW[warp], PW[warp + 10]
    setp.ne.u32 %p, %lane, 0;
    mov.u32 %u, $(PW);
    shl.b32 %c, %warp, 2;
    add.u32 %u, %u, %c;
    @!%p st.shared.f32 [%u], %pss0;
    @!%p st.shared.f32 [%u + 40], %pss1;
    bar.sync 0;
    mov.f32 %pss0, 0f00000000;
    mov.u32 %u, $(PW);
#rep w 0 20
    ld.shared.f32 %f, [%u + $(4 * w)];
    add.rn.f32 %pss0, %pss0, %f;
#endrep
    mov.f32 %f, 0f45200000;
    #RMS_SCALE %pss0, %f, %eps
    // xn = (r scale) gamma -> PX[row][i4], combined res -> PR[row][i4]
    ld.param.u64 %a, [p_norm];
#rep qq 0 2
    mov.u32 %u, %tid.x;
    add.u32 %u, %u, $(320 * qq);
    shl.b32 %pi4, %u, 2;
    mad.lo.u32 %u, %gi, 2560, %pi4;
    mul.wide.u32 %wst, %u, 4;
    add.u64 %wst, %a, %wst;
    ld.global.nc.v4.f32 {%pv0, %pv1, %pv2, %pv3}, [%wst];
    mad.lo.u32 %u, %pq, 2560, %pi4;
    shl.b32 %u, %u, 2;
    mov.u32 %c, $(PR);
    add.u32 %c, %c, %u;
    st.shared.v4.f32 [%c], {%pr$(4*qq), %pr$(4*qq+1), %pr$(4*qq+2), %pr$(4*qq+3)};
#rep h 0 4
    mul.rn.f32 %pr$(4*qq+h), %pr$(4*qq+h), %pss0;
    mul.rn.f32 %pr$(4*qq+h), %pr$(4*qq+h), %pv$(h);
#endrep
    mov.u32 %c, $(PX);
    add.u32 %c, %c, %u;
    st.shared.v4.f32 [%c], {%pr$(4*qq), %pr$(4*qq+1), %pr$(4*qq+2), %pr$(4*qq+3)};
#endrep
    bar.sync 0;
    add.u32 %pq, %pq, 1;
    bra L_pre_row;
L_pre_done:
    // the last CTA of the stream to get here writes res (if combined) and xn
    membar.gl;
    bar.sync 0;
    mov.u32 %c, %tid.x;
    setp.ne.u32 %p, %c, 0;
    @%p bra L_pre_w;
    ld.param.u64 %a, [p_cntp];
    mul.wide.u32 %wst, %gi, 4;
    add.u64 %a, %a, %wst;
    atom.global.add.u32 %c, [%a], 1;
    mov.u32 %u, %nctaid.x;
    sub.u32 %u, %u, 1;
    setp.eq.u32 %p, %c, %u;
    selp.u32 %c, 1, 0, %p;
    st.shared.u32 [$(PW) + 80], %c;
    @%p st.global.u32 [%a], 0;
L_pre_w:
    bar.sync 0;
    ld.shared.u32 %c, [$(PW) + 80];
    setp.eq.u32 %p, %c, 0;
    @%p bra L_pre_end;
    mov.u32 %pq, 0;
L_pre_wrow:
    setp.ge.u32 %p, %pq, %nr;
    @%p bra L_pre_end;
#rep qq 0 2
    mov.u32 %u, %tid.x;
    add.u32 %u, %u, $(320 * qq);
    shl.b32 %pi4, %u, 2;
    mad.lo.u32 %u, %pq, 2560, %pi4;
    shl.b32 %u, %u, 2;
    mov.u32 %c, $(PX);
    add.u32 %c, %c, %u;
    ld.shared.v4.f32 {%pv0, %pv1, %pv2, %pv3}, [%c];
    mov.u32 %c, $(PR);
    add.u32 %c, %c, %u;
    ld.shared.v4.f32 {%pv4, %pv5, %pv6, %pv7}, [%c];
    shl.b32 %u, %pq, 2;
    add.u32 %u, %u, %gi;
    mad.lo.u32 %u, %u, 2560, %pi4;
    mul.wide.u32 %wst, %u, 4;
    ld.param.u64 %a, [p_xn];
    add.u64 %a, %a, %wst;
    st.global.v4.f32 [%a], {%pv0, %pv1, %pv2, %pv3};
    ld.param.u64 %a, [p_res];
    add.u64 %a, %a, %wst;
    @%hadd st.global.v4.f32 [%a], {%pv4, %pv5, %pv6, %pv7};
#endrep
    add.u32 %pq, %pq, 1;
    bra L_pre_wrow;
L_pre_end:
#endmacro
