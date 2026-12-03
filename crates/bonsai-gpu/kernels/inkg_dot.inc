// Row-tiled dot products of the Inkling-2 dense kernels (inkg_dense.ptx,
// inkg_router.ptx). A CTA is WPC warps x a tile of RT rows; a warp owns one
// output; lane l takes columns 4l + 128 i in ascending order (fma chain),
// then a butterfly over the lanes: the order depends on cols only.

#def RT 8
#def WPC 4

// acc_r = <W row at %wp, x row t0 + r at %xp + r * %rowb>, r < RT, all lanes.
// In: %wp, %xp, %rowb, %cols, %lane, %isbf, %pr0.. (row r valid).
#macro DOT_ROWS L
#rep r 0 RT
    mov.f32 %acc$(r), 0f00000000;
#endrep
    shl.b32 %c, %lane, 2;
    setp.ge.u32 %p, %c, %cols;
    @%p bra $(L)_end;
$(L)_loop:
    @%isbf bra $(L)_bf;
    mul.wide.u32 %wa, %c, 4;
    add.u64 %wa, %wp, %wa;
    ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%wa];
    bra $(L)_x;
$(L)_bf:
    mul.wide.u32 %wa, %c, 2;
    add.u64 %wa, %wp, %wa;
    ld.global.nc.v2.u32 {%bb0, %bb1}, [%wa];
    shl.b32 %bb2, %bb0, 16;
    mov.b32 %w0, %bb2;
    and.b32 %bb2, %bb0, 0xffff0000;
    mov.b32 %w1, %bb2;
    shl.b32 %bb2, %bb1, 16;
    mov.b32 %w2, %bb2;
    and.b32 %bb2, %bb1, 0xffff0000;
    mov.b32 %w3, %bb2;
$(L)_x:
    mul.wide.u32 %xa, %c, 4;
    add.u64 %xa, %xp, %xa;
#rep r 0 RT
    @%pr$(r) ld.global.nc.v4.f32 {%xv$(4*r), %xv$(4*r+1), %xv$(4*r+2), %xv$(4*r+3)}, [%xa];
    add.u64 %xa, %xa, %rowb;
#endrep
#rep r 0 RT
    fma.rn.f32 %acc$(r), %w0, %xv$(4*r), %acc$(r);
    fma.rn.f32 %acc$(r), %w1, %xv$(4*r+1), %acc$(r);
    fma.rn.f32 %acc$(r), %w2, %xv$(4*r+2), %acc$(r);
    fma.rn.f32 %acc$(r), %w3, %xv$(4*r+3), %acc$(r);
#endrep
    add.u32 %c, %c, 128;
    setp.lt.u32 %p, %c, %cols;
    @%p bra $(L)_loop;
$(L)_end:
#rep r 0 RT
    #BFLY_SUM %acc$(r), %bb0, %ft
#endrep
#endmacro

// %pr_r = t0 + r < nrows; %xp = x + t0 * rowb.  In: %t0, %nr (rows), %x.
#macro ROW_PREDS
#rep r 0 RT
    add.u32 %c, %t0, $(r);
    setp.lt.u32 %pr$(r), %c, %nr;
#endrep
    cvt.u64.u32 %rowb, %cols;
    shl.b64 %rowb, %rowb, 2;
    cvt.u64.u32 %wa, %t0;
    mul.lo.u64 %wa, %wa, %rowb;
    add.u64 %xp, %x, %wa;
#endmacro

#macro DOT_REGS
    .reg .pred %p, %isbf, %pr<$(RT)>;
    .reg .b32 %lane, %warp, %c, %cols, %t0, %nr, %o, %bb0, %bb1, %bb2;
    .reg .b64 %wp, %xp, %rowb, %wa, %xa, %x;
    .reg .f32 %acc<$(RT)>, %xv<$(4 * RT)>, %w0, %w1, %w2, %w3, %ft;
#endmacro

