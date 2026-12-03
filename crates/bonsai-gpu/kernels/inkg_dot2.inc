// Register-blocked "wide" variant of inkg_dot.inc's dots, for many rows
// (F32 weights): a warp owns OW consecutive outputs x a tile of RT rows, so
// one load of a weight float4 serves RT rows and one load of an activation
// float4 serves OW outputs. Every (output, row) pair is summed in exactly
// inkg_dot.inc's order (lane l, columns 4l + 128 i, slice chains, slices
// in order from 0, butterfly), so it gives the same bits as the other
// variants. Requires inkg_dot.inc (SLICE_GEOM, SLICE_RANGE, NSL) and the
// including file's RT, OW and U (steps whose loads are in flight together).

#macro DOT2_REGS
    .reg .pred %p, %q, %pr<$(RT)>, %po<$(OW)>, %pu<$(U)>;
    .reg .b32 %lane, %warp, %l4, %c, %cu, %cols, %t0, %nr, %o, %ns, %sl, %i, %iend, %s;
    .reg .b64 %wp, %xp, %rowb, %wrow, %wa, %xa, %x;
    .reg .f32 %acc<$(OW * RT)>, %tot<$(OW * RT)>, %xv<$(4 * RT * U)>, %w<$(4 * OW * U)>, %ft;
#endmacro

// tot_{o,r} (index o RT + r) = <W[o0 + o], x[t0 + r]> on every lane, and if
// SQ sst_r = sum x^2 (same order). In: %wp (W row o0), %wrow (bytes per W
// row), %xp, %rowb, %cols, %l4, %pr_r, %po_o (output o valid).
#macro DOT_BIG2 L, SQ
#rep e 0 OW * RT
    mov.f32 %tot$(e), 0f00000000;
#endrep
#if SQ
#rep r 0 RT
    mov.f32 %sst$(r), 0f00000000;
#endrep
#endif
    mov.u32 %s, 0;
$(L)_sl:
#rep e 0 OW * RT
    mov.f32 %acc$(e), 0f00000000;
#endrep
#if SQ
#rep r 0 RT
    mov.f32 %ss$(r), 0f00000000;
#endrep
#endif
    #SLICE_RANGE
$(L)_loop:
    setp.ge.u32 %p, %i, %iend;
    @%p bra $(L)_end;
#rep u 0 U
    add.u32 %cu, %i, $(u);
    setp.lt.u32 %pu$(u), %cu, %iend;
    shl.b32 %cu, %cu, 7;
    add.u32 %cu, %cu, %l4;
    setp.lt.and.u32 %pu$(u), %cu, %cols, %pu$(u);
    mul.wide.u32 %wa, %cu, 4;
    add.u64 %xa, %xp, %wa;
    add.u64 %wa, %wp, %wa;
#rep o 0 OW
    and.pred %q, %pu$(u), %po$(o);
    @%q ld.global.nc.v4.f32 {%w$(4*(o*U+u)), %w$(4*(o*U+u)+1), %w$(4*(o*U+u)+2), %w$(4*(o*U+u)+3)}, [%wa];
    add.u64 %wa, %wa, %wrow;
#endrep
#rep r 0 RT
    and.pred %q, %pu$(u), %pr$(r);
    @%q ld.global.nc.v4.f32 {%xv$(4*(r*U+u)), %xv$(4*(r*U+u)+1), %xv$(4*(r*U+u)+2), %xv$(4*(r*U+u)+3)}, [%xa];
    add.u64 %xa, %xa, %rowb;
#endrep
#endrep
#rep u 0 U
#rep o 0 OW
#rep r 0 RT
#rep j 0 4
    @%pu$(u) fma.rn.f32 %acc$(o * RT + r), %w$(4*(o*U+u)+j), %xv$(4*(r*U+u)+j), %acc$(o * RT + r);
#endrep
#endrep
#endrep
#if SQ
#rep r 0 RT
#rep j 0 4
    @%pu$(u) fma.rn.f32 %ss$(r), %xv$(4*(r*U+u)+j), %xv$(4*(r*U+u)+j), %ss$(r);
#endrep
#endrep
#endif
#endrep
    add.u32 %i, %i, $(U);
    bra $(L)_loop;
$(L)_end:
#rep e 0 OW * RT
    add.rn.f32 %tot$(e), %tot$(e), %acc$(e);
#endrep
#if SQ
#rep r 0 RT
    add.rn.f32 %sst$(r), %sst$(r), %ss$(r);
#endrep
#endif
    add.u32 %s, %s, 1;
    setp.lt.u32 %p, %s, $(NSL);
    @%p bra $(L)_sl;
#rep e 0 OW * RT
    #BFLY_SUM %tot$(e), %cu, %ft
#endrep
#if SQ
#rep r 0 RT
    #BFLY_SUM %sst$(r), %cu, %ft
#endrep
#endif
#endmacro
