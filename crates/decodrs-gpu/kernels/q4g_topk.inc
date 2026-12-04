// The router's selection of one row, a warp (q4g_router.ptx, q4g_router1.ptx):
// softmax over ne <= 512 logits (lane l: experts l + 32 m), k <= 32 picks by
// warp arg-max (ties to the lower id), weights p / max(sum, 2^-14) in pick
// order, the shared gate sigmoid(sl[t]). In: %t (the row). Uses the
// kernel parameters named by the macro arguments (ne, k, logits, shared
// logits, ids, weights, gate) and the registers declared by TOPK_REGS. Branches to $(L)_end when done.
// Logits are read with ld.global.cg (they may come from the same launch).

#def NM 16

#macro TOPK_REGS
    .reg .pred %Ktp, %Ktq, %Ktake;
    .reg .b32 %Ktc, %Kne, %Kk, %Kkk, %Ke, %Ktaken, %Kbi, %Koi, %Kmyid, %Ktu;
    .reg .b64 %Kta, %Ktoff;
    .reg .f32 %Kl<$(NM)>, %Kmx, %Ksum, %Kinv, %Kbs, %Kos, %Kssel, %Kmyp, %Ktft, %Ktf;
#endmacro

#macro TOPK_ROW L, PNE, PK, PLG, PSL, PIDS, PWTS, PSG
    ld.param.u32 %Kne, [$(PNE)];
    ld.param.u32 %Kk, [$(PK)];
    ld.param.u64 %Kta, [$(PLG)];
    mul.lo.u32 %Ktc, %t, %Kne;
    add.u32 %Ktc, %Ktc, %lane;
    mul.wide.u32 %Ktoff, %Ktc, 4;
    add.u64 %Kta, %Kta, %Ktoff;
    // ---- logits; experts past ne are taken from the start
    mov.u32 %Ktaken, 0;
    mov.f32 %Kmx, 0fFF800000;
#rep m 0 NM
    add.u32 %Ke, %lane, $(32 * m);
    setp.lt.u32 %Ktq, %Ke, %Kne;
    mov.f32 %Kl$(m), 0fFF800000;
    @%Ktq ld.global.cg.f32 %Kl$(m), [%Kta + $(128 * m)];
    @!%Ktq or.b32 %Ktaken, %Ktaken, $(1 << m);
    max.f32 %Kmx, %Kmx, %Kl$(m);
#endrep
    #WARPMAX %Kmx, %Ktc, %Ktft
    // ---- e = exp(l - mx), the sum, p = e / sum
    mov.f32 %Ksum, 0f00000000;
#rep m 0 NM
    sub.rn.f32 %Ktf, %Kl$(m), %Kmx;
    mul.f32 %Ktf, %Ktf, $(f32 1.4426950408889634);
    ex2.approx.f32 %Kl$(m), %Ktf;
    add.rn.f32 %Ksum, %Ksum, %Kl$(m);
#endrep
    #BFLY_SUM %Ksum, %Ktc, %Ktft
    rcp.rn.f32 %Kinv, %Ksum;
#rep m 0 NM
    mul.rn.f32 %Kl$(m), %Kl$(m), %Kinv;
#endrep
    // ---- k picks
    mov.f32 %Kssel, 0f80000000;
    mov.u32 %Kkk, 0;
    mov.u32 %Kmyid, 0;
    mov.f32 %Kmyp, 0f00000000;
$(L)_pick:
    mov.u32 %Kbi, 0xffffffff;
    mov.f32 %Kbs, 0f00000000;
#rep m 0 NM
    and.b32 %Ktc, %Ktaken, $(1 << m);
    setp.eq.u32 %Ktake, %Ktc, 0;
    setp.gt.f32 %Ktq, %Kl$(m), %Kbs;
    setp.eq.or.u32 %Ktq, %Kbi, 0xffffffff, %Ktq;
    and.pred %Ktake, %Ktake, %Ktq;
    @%Ktake mov.f32 %Kbs, %Kl$(m);
    @%Ktake add.u32 %Kbi, %lane, $(32 * m);
#endrep
    // warp arg-max: higher p, then lower id; none loses
#rep st 0 5
    mov.b32 %Ktc, %Kbs;
    shfl.sync.bfly.b32 %Ktc, %Ktc, $(16 >> st), 31, 0xffffffff;
    mov.b32 %Kos, %Ktc;
    shfl.sync.bfly.b32 %Koi, %Kbi, $(16 >> st), 31, 0xffffffff;
    setp.gt.f32 %Ktq, %Kos, %Kbs;
    setp.eq.f32 %Ktake, %Kos, %Kbs;
    setp.lt.and.u32 %Ktake, %Koi, %Kbi, %Ktake;
    or.pred %Ktq, %Ktq, %Ktake;
    setp.eq.or.u32 %Ktq, %Kbi, 0xffffffff, %Ktq;
    setp.ne.and.u32 %Ktq, %Koi, 0xffffffff, %Ktq;
    @%Ktq mov.f32 %Kbs, %Kos;
    @%Ktq mov.u32 %Kbi, %Koi;
#endrep
    // the winner's lane marks it taken; bs is its p on every lane
    and.b32 %Ktu, %Kbi, 31;
    setp.eq.u32 %Ktq, %Ktu, %lane;
    shr.u32 %Ktc, %Kbi, 5;
    shl.b32 %Ktc, 1, %Ktc;
    @%Ktq or.b32 %Ktaken, %Ktaken, %Ktc;
    add.rn.f32 %Kssel, %Kssel, %Kbs;
    setp.eq.u32 %Ktq, %Kkk, %lane;
    @%Ktq mov.u32 %Kmyid, %Kbi;
    @%Ktq mov.f32 %Kmyp, %Kbs;
    add.u32 %Kkk, %Kkk, 1;
    setp.lt.u32 %Ktq, %Kkk, %Kk;
    @%Ktq bra $(L)_pick;
    max.f32 %Kssel, %Kssel, $(f32 6.103515625e-5);
    setp.ge.u32 %Ktp, %lane, %Kk;
    @%Ktp bra $(L)_sg;
    div.rn.f32 %Kmyp, %Kmyp, %Kssel;
    mad.lo.u32 %Ktc, %t, %Kk, %lane;
    mul.wide.u32 %Ktoff, %Ktc, 4;
    ld.param.u64 %Kta, [$(PIDS)];
    add.u64 %Kta, %Kta, %Ktoff;
    st.global.u32 [%Kta], %Kmyid;
    ld.param.u64 %Kta, [$(PWTS)];
    add.u64 %Kta, %Kta, %Ktoff;
    st.global.f32 [%Kta], %Kmyp;
$(L)_sg:
    setp.ne.u32 %Ktp, %lane, 0;
    @%Ktp bra $(L)_end;
    mul.wide.u32 %Ktoff, %t, 4;
    ld.param.u64 %Kta, [$(PSL)];
    add.u64 %Kta, %Kta, %Ktoff;
    ld.global.cg.f32 %Ktf, [%Kta];
    #SIGMOID %Ktf, %Ktf, %Ktft
    ld.param.u64 %Kta, [$(PSG)];
    add.u64 %Kta, %Kta, %Ktoff;
    st.global.f32 [%Kta], %Ktf;
$(L)_end:
#endmacro
