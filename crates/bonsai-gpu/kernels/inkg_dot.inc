// Row-tiled dot products of the Inkling-2 dense kernels (inkg_dense.ptx,
// inkg_router.ptx, inkg_ctrl.ptx).
//
// THE SUMMATION ORDER of <W[o], x[t]> over `cols` (every variant, every row
// count): step i covers columns 128 i .. 128 i + 127, lane l its columns
// 4l .. 4l+3 of the step. The ns = ceil(cols / 128) steps form NSL = 8
// contiguous slices of sl = ceil(ns / 8) steps (the last ones may be empty).
// Lane l: a_s = fma chain over its columns of slice s (steps ascending, 4
// columns per step in order, from 0); c = (((0 + a_0) + a_1) + ...) + a_7;
// then a butterfly 16, 8, 4, 2, 1 over the lanes. It depends on cols only,
// so a row's result is the same bits whatever rows share the call and
// whichever variant ran it:
//
//   big   (SMALL 0): a warp owns one output for a tile of RT rows and walks
//                    the slices itself; WPC warps per CTA (outputs share the
//                    rows' activations through L1)
//   small (SMALL 1): a CTA of NSL warps owns one output, warp s slice s, all
//                    of a slice's loads in flight together (U steps per
//                    round); the lanes' a_s meet in shared memory
//
// The including file sets RT, U and SMALL before each kernel.

#def WPC 4
#def NSL 8

#macro DOT_REGS
    .reg .pred %p, %q, %isbf, %pr<$(RT)>, %pu<$(U)>;
    .reg .b32 %lane, %warp, %l4, %c, %cu, %cols, %t0, %nr, %o, %ns, %sl, %i, %iend, %s, %bb<$(2 * U)>;
    .reg .b64 %wp, %xp, %rowb, %wa, %xa, %x;
    .reg .f32 %acc<$(RT)>, %tot<$(RT)>, %xv<$(4 * RT * U)>, %w<$(4 * U)>, %ft;
#endmacro

// %ns, %sl from %cols; %l4 = 4 lane
#macro SLICE_GEOM
    add.u32 %ns, %cols, 127;
    shr.u32 %ns, %ns, 7;
    add.u32 %sl, %ns, $(NSL - 1);
    shr.u32 %sl, %sl, 3;
    shl.b32 %l4, %lane, 2;
#endmacro

// %i, %iend = the steps of slice %s
#macro SLICE_RANGE
    mul.lo.u32 %i, %s, %sl;
    add.u32 %iend, %i, %sl;
    min.u32 %iend, %iend, %ns;
#endmacro

// acc_r (and ss_r if SQ) += the chain over steps [%i, %iend), U per round.
// In: %wp (W row), %xp (x row t0), %rowb (bytes per x row), %cols, %l4,
// %isbf, %pr_r (row r valid).
#macro SLICE_STEPS L, SQ
$(L)_loop:
    setp.ge.u32 %p, %i, %iend;
    @%p bra $(L)_end;
#rep u 0 U
    add.u32 %cu, %i, $(u);
    setp.lt.u32 %pu$(u), %cu, %iend;
    shl.b32 %cu, %cu, 7;
    add.u32 %cu, %cu, %l4;
    setp.lt.and.u32 %pu$(u), %cu, %cols, %pu$(u);
    @%isbf bra $(L)_bf$(u);
    mul.wide.u32 %wa, %cu, 4;
    add.u64 %wa, %wp, %wa;
    @%pu$(u) ld.global.nc.v4.f32 {%w$(4*u), %w$(4*u+1), %w$(4*u+2), %w$(4*u+3)}, [%wa];
    bra $(L)_x$(u);
$(L)_bf$(u):
    mul.wide.u32 %wa, %cu, 2;
    add.u64 %wa, %wp, %wa;
    @%pu$(u) ld.global.nc.v2.u32 {%bb$(2*u), %bb$(2*u+1)}, [%wa];
$(L)_x$(u):
    mul.wide.u32 %xa, %cu, 4;
    add.u64 %xa, %xp, %xa;
#rep r 0 RT
    and.pred %q, %pu$(u), %pr$(r);
    @%q ld.global.nc.v4.f32 {%xv$(4*(r*U+u)), %xv$(4*(r*U+u)+1), %xv$(4*(r*U+u)+2), %xv$(4*(r*U+u)+3)}, [%xa];
    add.u64 %xa, %xa, %rowb;
#endrep
#endrep
    @!%isbf bra $(L)_fma;
#rep u 0 U
    shl.b32 %cu, %bb$(2*u), 16;
    mov.b32 %w$(4*u), %cu;
    and.b32 %cu, %bb$(2*u), 0xffff0000;
    mov.b32 %w$(4*u+1), %cu;
    shl.b32 %cu, %bb$(2*u+1), 16;
    mov.b32 %w$(4*u+2), %cu;
    and.b32 %cu, %bb$(2*u+1), 0xffff0000;
    mov.b32 %w$(4*u+3), %cu;
#endrep
$(L)_fma:
#rep u 0 U
#rep r 0 RT
#rep j 0 4
    @%pu$(u) fma.rn.f32 %acc$(r), %w$(4*u+j), %xv$(4*(r*U+u)+j), %acc$(r);
#if SQ
    @%pu$(u) fma.rn.f32 %ss$(r), %xv$(4*(r*U+u)+j), %xv$(4*(r*U+u)+j), %ss$(r);
#endif
#endrep
#endrep
#endrep
    add.u32 %i, %i, $(U);
    bra $(L)_loop;
$(L)_end:
#endmacro

// big: tot_r = <W[o], x[t0 + r]> on every lane (and sst_r = sum x^2 if SQ).
#macro DOT_BIG L, SQ
#rep r 0 RT
    mov.f32 %tot$(r), 0f00000000;
#if SQ
    mov.f32 %sst$(r), 0f00000000;
#endif
#endrep
    mov.u32 %s, 0;
$(L)_sl:
#rep r 0 RT
    mov.f32 %acc$(r), 0f00000000;
#if SQ
    mov.f32 %ss$(r), 0f00000000;
#endif
#endrep
    #SLICE_RANGE
    #SLICE_STEPS $(L)_st, $(SQ)
#rep r 0 RT
    add.rn.f32 %tot$(r), %tot$(r), %acc$(r);
#if SQ
    add.rn.f32 %sst$(r), %sst$(r), %ss$(r);
#endif
#endrep
    add.u32 %s, %s, 1;
    setp.lt.u32 %p, %s, $(NSL);
    @%p bra $(L)_sl;
#rep r 0 RT
    #BFLY_SUM %tot$(r), %cu, %ft
#if SQ
    #BFLY_SUM %sst$(r), %cu, %ft
#endif
#endrep
#endmacro

// small, part 1: warp %s's slice; lane values to RED[(r NSL + s) 32 + lane]
// (RED: a .u32 register with a shared address).
#macro DOT_SMALL_SLICE L, SQ, RED
#rep r 0 RT
    mov.f32 %acc$(r), 0f00000000;
#if SQ
    mov.f32 %ss$(r), 0f00000000;
#endif
#endrep
    #SLICE_RANGE
    #SLICE_STEPS $(L), $(SQ)
    shl.b32 %cu, %s, 7;
    add.u32 %cu, %cu, %l4;
    add.u32 %cu, %cu, $(RED);
#rep r 0 RT
    st.shared.f32 [%cu + $(r * NSL * 128)], %acc$(r);
#if SQ
    st.shared.f32 [%cu + $((RT + r) * NSL * 128)], %ss$(r);
#endif
#endrep
#endmacro

// small, part 2 (after a barrier), warp r < RT: dst = row r's dot on every
// lane (VAR 0) or its sum of squares (VAR 1).
#macro DOT_SMALL_ROW dst, RED, VAR
    mov.f32 $(dst), 0f00000000;
    mul.lo.u32 %cu, %warp, $(NSL * 128);
    add.u32 %cu, %cu, %l4;
    add.u32 %cu, %cu, $(RED);
#rep s 0 NSL
    ld.shared.f32 %ft, [%cu + $((VAR * RT * NSL + s) * 128)];
    add.rn.f32 $(dst), $(dst), %ft;
#endrep
    #BFLY_SUM $(dst), %c, %ft
#endmacro

// %pr_r = t0 + r < nrows; %xp = x + t0 * rowb, rowb = STRIDE * 4 bytes.
// In: %t0, %nr, %x.
#macro ROW_PREDS STRIDE
#rep r 0 RT
    add.u32 %c, %t0, $(r);
    setp.lt.u32 %pr$(r), %c, %nr;
#endrep
    cvt.u64.u32 %rowb, $(STRIDE);
    shl.b64 %rowb, %rowb, 2;
    cvt.u64.u32 %wa, %t0;
    mul.lo.u64 %wa, %wa, %rowb;
    add.u64 %xp, %x, %wa;
#endmacro
