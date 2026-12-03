// ink_prep (kernels/ink_prep.ptx): ROWLOAD issues the loads of row %tr's
// raw K and V of channel c, its dynamic taps, its raw q (G heads) and r, so
// that they can be in flight with other loads (kept together by fence.cta).
#macro ROWLOAD
    mul.lo.u32 %e, %tr, %kvw;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %kx, %off;
    ld.global.f32 %xk, [%a];
    add.u64 %a, %vx, %off;
    ld.global.f32 %xv, [%a];
    mad.lo.u32 %e, %tr, %nkv, %g;
    mul.wide.u32 %off, %e, 16;
    ld.param.u64 %a, [p_kdyn];
    add.u64 %a, %a, %off;
#rep k 0 4
    @%kd ld.global.f32 %dk$(k), [%a + $(4 * k)];
#endrep
    ld.param.u64 %a, [p_vdyn];
    add.u64 %a, %a, %off;
#rep k 0 4
    @%vd ld.global.f32 %dv$(k), [%a + $(4 * k)];
#endrep
    mad.lo.u32 %e, %tr, %nh, %h0;
    mul.lo.u32 %u, %e, $(HD);
    add.u32 %u, %u, %me;
    mul.wide.u32 %off, %u, 4;
    ld.param.u64 %qa, [p_q];
    add.u64 %qa, %qa, %off;          // q[tr][h0][me]
#rep i 0 G
    ld.global.f32 %qv$(i), [%qa + $(i * HD * 4)];
#endrep
    mul.lo.u32 %u, %e, $(NREL);
    add.u32 %u, %u, %me;
    mul.wide.u32 %off, %u, 4;
    ld.param.u64 %rp, [p_r];
    add.u64 %rp, %rp, %off;          // r[tr][h0 * 16 + me]
    mov.f32 %rv, 0f00000000;
    @%rl ld.global.f32 %rv, [%rp];
#endmacro

// TBLOAD: the block id (%blk) and row in the block (%idx) of position %pos
#macro TBLOAD
    ld.param.u32 %u, [p_prows];
    div.u32 %e, %pos, %u;
    rem.u32 %idx, %pos, %u;
    ld.param.u32 %u, [p_wrap];
    setp.ne.u32 %p, %u, 0;
    @%p rem.u32 %e, %e, %u;
    mul.wide.u32 %off, %e, 4;
    add.u64 %off, %tbl, %off;
    ld.global.u32 %blk, [%off];
#endmacro
