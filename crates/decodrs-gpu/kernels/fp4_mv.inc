// The NVFP4 few-row body (q_mv.ptx and ride_mv.ptx's routed experts):
// cell = 2304 bytes (2048 nibbles + 256 ue4m3 sub-block scales), 128 cols x 32 rows.
#macro FP4_MV_BODY MANY, DENSE
    .reg .pred %pz, %pe;
    .reg .b32 %w<16>, %sc<2>, %x<8>, %I, %sb;
    .reg .b32 %dl<16>, %dh<16>, %tb<4>, %sel, %hs, %ta, %tbb, %tc;
    .reg .f32 %ws<8>, %dx<4>;
    #FP4_TABLE
    #MV_PROLOGUE 2304, $(MANY), $(DENSE)
    #GROUP_BASE 2304
#rep pl 0 4
    ld.global.nc.v4.u32 {%w$(pl * 4), %w$(pl * 4 + 1), %w$(pl * 4 + 2), %w$(pl * 4 + 3)}, [%wp + $(pl * 512)];
#endrep
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%sc0, %sc1}, [%a + 2048];
    // decode once per group: codes to int8, scales to f32
#rep i 0 16
    #FP4_DEC %dl$(i), %dh$(i), %w$(i), %sel, %hs, %ta, %tbb, %tc
#endrep
#rep s 0 8
    shr.u32 %sb, %sc$(s / 4), $((s % 4) * 8);
    #UE4M3 %ws$(s), %sb, %t, %fs, %pz, %pe
#endrep
    #TOK_HEAD
    ld.shared.v4.f32 {%dx0, %dx1, %dx2, %dx3}, [%xs + 128];
    mov.f32 %acc, 0f00000000;
#rep pl 0 4
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xs + $(pl * 32)];
    ld.shared.v4.u32 {%x4, %x5, %x6, %x7}, [%xs + $(pl * 32 + 16)];
#rep h 0 2
    mov.u32 %I, 0;
    dp4a.s32.s32 %I, %dl$(pl * 4 + 2 * h), %x$(4 * h), %I;
    dp4a.s32.s32 %I, %dh$(pl * 4 + 2 * h), %x$(4 * h + 2), %I;
    dp4a.s32.s32 %I, %dl$(pl * 4 + 2 * h + 1), %x$(4 * h + 1), %I;
    dp4a.s32.s32 %I, %dh$(pl * 4 + 2 * h + 1), %x$(4 * h + 3), %I;
    mul.rn.f32 %pr, %ws$(2 * pl + h), %dx$(pl);
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
#endrep
#endrep
    #TOK_TAIL
    #MV_EPILOGUE $(MANY)
#if DENSE
    #MV_DENSE
#endif
#endmacro

// Low-register batch-1 streaming NVFP4 body: loops over the 4 32-col planes
// (1 plane = 4 regs live at a time) so ptxas stays <= 64 regs/thread
// (32+ warps/SM on sm_86), bit-identical to FP4_MV_BODY.
#macro FP4_MV_R1_BODY MANY
    .reg .pred %pz, %pe;
    .reg .b32 %w<4>, %sc<2>, %x<4>, %I, %sb, %pli, %xsp, %s0, %s1;
    .reg .b64 %wpp;
    .reg .b32 %dl, %dh, %tb<4>, %sel, %hs, %ta, %tbb, %tc;
    .reg .f32 %ws, %dx;
    #FP4_TABLE
    #MV_PROLOGUE 2304, $(MANY), 0
    #GROUP_BASE 2304
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%sc0, %sc1}, [%a + 2048];
    #TOK_HEAD
    mov.f32 %acc, 0f00000000;
    mov.u64 %wpp, %wp;
    mov.u32 %xsp, %xs;
    mov.u32 %s0, %sc0;
    mov.u32 %s1, %sc1;
    mov.u32 %pli, 0;
L_fp4r1_p$(UID):
    ld.global.nc.v4.u32 {%w0, %w1, %w2, %w3}, [%wpp];
    shl.b32 %t, %pli, 2;
    add.u32 %t, %t, %xs;
    ld.shared.f32 %dx, [%t + 128];
#rep h 0 2
    ld.shared.v4.u32 {%x0, %x1, %x2, %x3}, [%xsp + $(h * 16)];
    mov.u32 %I, 0;
    #FP4_DOT %I, %w$(2 * h), %w$(2 * h + 1), %x0, %x1, %x2, %x3, %dl, %dh, %sel, %hs, %ta, %tbb, %tc
    #UE4M3 %ws, %s0, %t, %fs, %pz, %pe
    mul.rn.f32 %pr, %ws, %dx;
    cvt.rn.f32.s32 %fi, %I;
    fma.rn.f32 %acc, %fi, %pr, %acc;
    shr.u32 %s0, %s0, 8;
    shl.b32 %t, %s1, 24;
    or.b32 %s0, %s0, %t;
    shr.u32 %s1, %s1, 8;
#endrep
    add.u64 %wpp, %wpp, 512;
    add.u32 %xsp, %xsp, 32;
    add.u32 %pli, %pli, 1;
    setp.lt.u32 %p, %pli, 4;
    @%p bra L_fp4r1_p$(UID);
    #TOK_TAIL
    #MV_EPILOGUE $(MANY)
#endmacro
