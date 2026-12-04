// Shared pieces of the tensor-core kernels (q_mma.ptx): entry parameters,
// tile and pair setup, the cp.async staging of a group, the store.
// Expects common.inc and qmat.inc, and qmma_sm declared.

#macro MMA_PARAMS name
.visible .entry $(name)(
    .param .u64 p_w, .param .u64 p_ms, .param .u32 p_nmat,
    .param .u64 p_xq, .param .u64 p_xd, .param .u32 p_xdiv, .param .u64 p_sc,
    .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_np,
    .param .u64 p_list, .param .u64 p_tiles)
#endmacro

#macro MMA_PROLOGUE CELL, NPASS, TN
    // activation copies per thread: 3 (TN <= 32), more for wider tiles
    #def NACT $(3 + ((TN * 9 + 127) / 128 > 3) * ((TN * 9 + 127) / 128 - 3))
    .reg .pred %p, %pv<$(NACT)>, %pt1;
    .reg .b32 %t, %u, %v, %th, %warp, %lane, %bx, %by, %ng, %cols, %rows, %np, %xdiv, %e, %nm1;
    .reg .b32 %start, %ntok, %g, %buf, %wsm, %asm, %tok, %xo, %ntile, %q4, %r4, %row0;
    .reg .b32 %ad<$(NACT)>, %ainc<$(NACT)>, %wrow, %bsm;
    .reg .b64 %a, %off, %wt0, %wt1, %list, %tiles, %xq, %xd, %as<$(NACT)>;
    .reg .f32 %fi, %pr, %fs;

    mov.u32 %th, %tid.x;
    shr.u32 %warp, %th, 5;
    and.b32 %lane, %th, 31;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    ld.param.u32 %cols, [p_cols];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %np, [p_np];
    ld.param.u32 %xdiv, [p_xdiv];
    shr.u32 %ng, %cols, 7;
    ld.param.u64 %list, [p_list];
    ld.param.u64 %tiles, [p_tiles];
    ld.param.u64 %xq, [p_xq];
    ld.param.u64 %xd, [p_xd];
    // this CTA's matrix and pairs
    mov.u32 %e, 0;
    setp.eq.u64 %p, %tiles, 0;
    @%p bra L_dense;
    ld.global.u32 %t, [%tiles];
    setp.ge.u32 %p, %by, %t;
    @%p bra L_exit;
    mad.lo.u32 %t, %by, 3, 1;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %tiles, %off;
    ld.global.u32 %e, [%a];
    ld.global.u32 %start, [%a + 4];
    ld.global.u32 %ntok, [%a + 8];
    bra.uni L_tiled;
L_dense:
    mul.lo.u32 %start, %by, $(TN);
    sub.u32 %ntok, %np, %start;
    min.u32 %ntok, %ntok, $(TN);
L_tiled:
    // shared areas
    mov.u32 %wsm, qmma_sm;
    mov.u32 %t, $(2 * (2 * CELL + TN * 144));
    add.u32 %tok, %wsm, %t;
    add.u32 %xo, %tok, $(128 + (TN > 32) * (4 * TN - 128));
    // pair ids and x offsets of the tile
    setp.ge.u32 %p, %th, $(TN);
    @%p bra L_listed;
    setp.lt.u32 %p, %th, %ntok;
    @!%p bra L_listed;
    add.u32 %t, %start, %th;
    setp.eq.u64 %pt1, %list, 0;
    @%pt1 bra L_l1;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %list, %off;
    ld.global.u32 %t, [%a];
L_l1:
    shl.b32 %u, %th, 2;
    add.u32 %v, %u, %tok;
    st.shared.u32 [%v], %t;
    div.u32 %t, %t, %xdiv;
    mul.lo.u32 %t, %t, %cols;
    add.u32 %v, %u, %xo;
    st.shared.u32 [%v], %t;
L_listed:
    bar.sync 0;
    // weight tiles: matrix e, device tiles 2bx, 2bx+1 (the second may not exist)
    ld.param.u32 %t, [p_rows];
    add.u32 %ntile, %t, 31;
    shr.u32 %ntile, %ntile, 5;
    ld.param.u64 %wt0, [p_w];
    ld.param.u64 %off, [p_ms];
    cvt.u64.u32 %a, %e;
    mul.lo.u64 %off, %off, %a;
    add.u64 %wt0, %wt0, %off;
    shl.b32 %t, %bx, 1;
    mul.lo.u32 %t, %t, %ng;
    mul.wide.u32 %off, %t, $(CELL);
    add.u64 %wt0, %wt0, %off;
    mul.wide.u32 %off, %ng, $(CELL);
    add.u64 %wt1, %wt0, %off;
    shl.b32 %t, %bx, 1;
    add.u32 %t, %t, 1;
    setp.lt.u32 %pt1, %t, %ntile;
    // activation copies of this thread: chunk c = tid + 128k (k < 3) of
    // the 32 x 9 sixteen-byte pieces: pair c / 9, piece c % 9
#rep k 0 NACT
    add.u32 %t, %th, $(128 * k);
    div.u32 %u, %t, 9;
    rem.u32 %v, %t, 9;
    setp.lt.u32 %pv$(k), %u, %ntok;
    mad.lo.u32 %ad$(k), %u, 144, $(2 * CELL);
    shl.b32 %t, %v, 4;
    add.u32 %ad$(k), %ad$(k), %t;
    mov.u64 %as$(k), 0;
    @!%pv$(k) bra L_ak$(k);
    shl.b32 %t, %u, 2;
    add.u32 %t, %t, %xo;
    ld.shared.u32 %t, [%t];
    cvt.u64.u32 %off, %t;
    setp.lt.u32 %p, %v, 8;
    @%p bra L_akq$(k);
    shr.u64 %off, %off, 3;
    add.u64 %as$(k), %xd, %off;
    mov.u32 %ainc$(k), 16;
    bra.uni L_ak$(k);
L_akq$(k):
    add.u64 %as$(k), %xq, %off;
    shl.b32 %t, %v, 4;
    cvt.u64.u32 %off, %t;
    add.u64 %as$(k), %as$(k), %off;
    mov.u32 %ainc$(k), 128;
L_ak$(k):
#endrep
    // fragment coordinates: q4 = lane % 4, r4 = lane / 4
    and.b32 %q4, %lane, 3;
    shr.u32 %r4, %lane, 2;
    // the warp's rows: tile w / 2, rows (w % 2) * 16 .. + 15 of it
    and.b32 %t, %warp, 1;
    shl.b32 %row0, %t, 4;
    shr.u32 %t, %warp, 1;
    mul.lo.u32 %wrow, %t, $(CELL);
    // stage group 0
    mov.u32 %g, 0;
    mov.u32 %buf, 0;
    #MMA_STAGE $(CELL), $(NPASS), $(TN)
    cp.async.commit_group;
L_group:
    add.u32 %t, %g, 1;
    setp.lt.u32 %p, %t, %ng;
    @!%p bra L_last;
    // stage group g + 1 into the other buffer
    add.u32 %g, %g, 1;
    xor.b32 %buf, %buf, 1;
    #MMA_STAGE $(CELL), $(NPASS), $(TN)
    cp.async.commit_group;
    sub.u32 %g, %g, 1;
    xor.b32 %buf, %buf, 1;
    cp.async.wait_group 1;
    bra.uni L_staged;
L_last:
    cp.async.wait_group 0;
L_staged:
    bar.sync 0;
    // buffers of group g
    mul.lo.u32 %t, %buf, $(2 * CELL + TN * 144);
    add.u32 %bsm, %wsm, %t;
    add.u32 %asm, %bsm, $(2 * CELL);
    add.u32 %bsm, %bsm, %wrow;
#endmacro

// issue the cp.async copies of group %g into buffer %buf
#macro MMA_STAGE CELL, NPASS, TN
    #def NACT $(3 + ((TN * 9 + 127) / 128 > 3) * ((TN * 9 + 127) / 128 - 3))
    mul.lo.u32 %v, %buf, $(2 * CELL + TN * 144);
    add.u32 %v, %v, %wsm;
    mul.wide.u32 %off, %g, $(CELL);
#rep k 0 NPASS
    add.u32 %t, %th, $(128 * k);
    setp.lt.u32 %p, %t, $(2 * CELL / 16);
    @!%p bra L_ws$(UID)_$(k);
    setp.lt.u32 %p, %t, $(CELL / 16);
    @%p bra L_w0$(UID)_$(k);
    @!%pt1 bra L_ws$(UID)_$(k);
    sub.u32 %t, %t, $(CELL / 16);
    mul.wide.u32 %a, %t, 16;
    add.u64 %a, %a, %wt1;
    add.u32 %t, %t, $(CELL / 16);
    bra.uni L_wc$(UID)_$(k);
L_w0$(UID)_$(k):
    mul.wide.u32 %a, %t, 16;
    add.u64 %a, %a, %wt0;
L_wc$(UID)_$(k):
    add.u64 %a, %a, %off;
    shl.b32 %u, %t, 4;
    add.u32 %u, %u, %v;
    cp.async.cg.shared.global [%u], [%a], 16;
L_ws$(UID)_$(k):
#endrep
#rep k 0 NACT
    @!%pv$(k) bra L_as$(UID)_$(k);
    mul.lo.u32 %t, %g, %ainc$(k);
    cvt.u64.u32 %a, %t;
    add.u64 %a, %a, %as$(k);
    add.u32 %u, %v, %ad$(k);
    cp.async.ca.shared.global [%u], [%a], 16;
L_as$(UID)_$(k):
#endrep
#endmacro

// next group, then the store of tot (rows row0 + r4 (+8), pairs 8j + 2 q4
// (+1)) times the matrix scale
#macro MMA_EPILOGUE NJ
    bar.sync 0;
    add.u32 %g, %g, 1;
    xor.b32 %buf, %buf, 1;
    setp.lt.u32 %p, %g, %ng;
    @%p bra L_group;
    mov.f32 %fs, 0f3F800000;
    ld.param.u64 %a, [p_sc];
    setp.eq.u64 %p, %a, 0;
    @%p bra L_ns;
    mul.wide.u32 %off, %e, 4;
    add.u64 %a, %a, %off;
    ld.global.nc.f32 %fs, [%a];
L_ns:
    ld.param.u64 %wt0, [p_y];
    // matrix row of c0: 64 bx + 16 w + r4
    shl.b32 %u, %bx, 6;
    shl.b32 %t, %warp, 4;
    add.u32 %u, %u, %t;
    add.u32 %u, %u, %r4;
#rep j 0 NJ
#rep i 0 4
    shl.b32 %t, %q4, 1;
    add.u32 %t, %t, $(8 * j + (i % 2));
    setp.lt.u32 %p, %t, %ntok;
    add.u32 %v, %u, $(8 * (i / 2));
    setp.lt.and.u32 %p, %v, %rows, %p;
    @!%p bra L_st$(j * 4 + i);
    shl.b32 %t, %t, 2;
    add.u32 %t, %t, %tok;
    ld.shared.u32 %t, [%t];
    mad.lo.u32 %t, %t, %rows, %v;
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %wt0, %off;
    ld.param.u64 %off, [p_sc];
    setp.ne.u64 %p, %off, 0;
    mov.f32 %fi, %tot$(j * 4 + i);
    @%p mul.rn.f32 %fi, %fi, %fs;
    st.global.f32 [%a], %fi;
L_st$(j * 4 + i):
#endrep
#endrep
L_exit:
    ret;
#endmacro

