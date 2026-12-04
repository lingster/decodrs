// The grid-format decode (IQ3_XXS, IQ2_S, IQ3_S; cell layout in
// src/qmat/iqgrid.rs). Each 4-column word is a grid lookup (a table in
// shared memory at %tbl) with 4 sign bits applied without carries:
// x = (bits * 0x204081) & 0x01010101, w = (g ^ (x * 255)) + x (the grid
// bytes are positive).

// $(dst) = grid word $(g) with sign bits $(bits) (4, low bits). Scratch $(x).
#macro KG_SIGN dst, g, bits, x
    mul.lo.u32 $(x), $(bits), 0x204081;
    and.b32 $(x), $(x), 0x01010101;
    mul.lo.u32 $(dst), $(x), 255;
    xor.b32 $(dst), $(dst), $(g);
    add.u32 $(dst), $(dst), $(x);
#endmacro

// copy the format's grid (WORDS u32 at the .global table NAME) into shared
// memory at %tbl, all threads, then a barrier. Scratch %ki, %kv, %ka.
#macro KG_FILL NAME, WORDS
    mov.u32 %ki, %tid.x;
L_kgf$(UID):
    setp.ge.u32 %p, %ki, $(WORDS);
    @%p bra L_kgd$(UID);
    mov.u64 %ka, $(NAME);
    mul.wide.u32 %off, %ki, 4;
    add.u64 %ka, %ka, %off;
    ld.global.nc.u32 %kv, [%ka];
    shl.b32 %t, %ki, 2;
    add.u32 %t, %t, %tbl;
    st.shared.u32 [%t], %kv;
    mov.u32 %u, %ntid.x;
    add.u32 %ki, %ki, %u;
    bra.uni L_kgf$(UID);
L_kgd$(UID):
    bar.sync 0;
#endmacro

// 32 words %w and unit scales %ws of a lane's group: raw planes %c<12>,
// meta %m0 / %m1, d word %dd. FMT 0 IQ3_XXS, 1 IQ2_S, 2 IQ3_S. Scratch
// %t, %u, %v, %g<2>, %sb, %kx, %kd, %h<2>.
#macro KG_DECODE FMT
    mov.b32 {%h0, %h1}, %dd;
    cvt.f32.f16 %kd, %h0;
#if FMT == 0
#rep k 0 16
    // words 2k, 2k+1: sign index l = k % 4 of unit k / 4 (aux = plane 2)
    bfe.u32 %sb, %c$(8 + k / 4), $(7 * (k % 4)), 7;
    popc.b32 %v, %sb;
    and.b32 %v, %v, 1;
    shl.b32 %v, %v, 7;
    or.b32 %sb, %sb, %v;
#rep h 0 2
    bfe.u32 %t, %c$((2 * k + h) / 4), $(8 * ((2 * k + h) % 4)), 8;
    shl.b32 %t, %t, 2;
    add.u32 %t, %t, %tbl;
    ld.shared.u32 %g0, [%t];
    bfe.u32 %u, %sb, $(4 * h), 4;
    #KG_SIGN %w$(2 * k + h), %g0, %u, %kx
#endrep
#endrep
#rep u 0 4
    shr.u32 %t, %c$(8 + u), 28;
    cvt.rn.f32.u32 %ws$(u), %t;
    add.rn.f32 %ws$(u), %ws$(u), 0f3F000000;
    mul.rn.f32 %ws$(u), %kd, %ws$(u);
    mul.rn.f32 %ws$(u), %ws$(u), 0f3F000000;
#endrep
#endif
#if FMT == 1
#rep k 0 16
    // 8 columns: index = qs byte k | 2 qh bits << 8; signs byte k
    bfe.u32 %t, %c$(k / 4), $(8 * (k % 4)), 8;
    bfe.u32 %u, %m0, $(8 * (k / 4) + 2 * (k % 4)), 2;
    shl.b32 %u, %u, 8;
    or.b32 %t, %t, %u;
    shl.b32 %t, %t, 3;
    add.u32 %t, %t, %tbl;
    ld.shared.v2.u32 {%g0, %g1}, [%t];
    bfe.u32 %sb, %c$(4 + k / 4), $(8 * (k % 4)), 8;
    and.b32 %u, %sb, 15;
    #KG_SIGN %w$(2 * k), %g0, %u, %kx
    shr.u32 %u, %sb, 4;
    #KG_SIGN %w$(2 * k + 1), %g1, %u, %kx
#endrep
#rep v 0 8
    bfe.u32 %t, %m1, $(4 * v), 4;
    cvt.rn.f32.u32 %ws$(v), %t;
    add.rn.f32 %ws$(v), %ws$(v), 0f3F000000;
    mul.rn.f32 %ws$(v), %kd, %ws$(v);
    mul.rn.f32 %ws$(v), %ws$(v), 0f3E800000;
#endrep
#endif
#if FMT == 2
#rep n 0 32
    // index = qs byte n | qh bit n << 8; signs: nibble n % 2 of byte n / 2
    bfe.u32 %t, %c$(n / 4), $(8 * (n % 4)), 8;
    bfe.u32 %u, %m0, $(n), 1;
    shl.b32 %u, %u, 8;
    or.b32 %t, %t, %u;
    shl.b32 %t, %t, 2;
    add.u32 %t, %t, %tbl;
    ld.shared.u32 %g0, [%t];
    bfe.u32 %u, %c$(8 + n / 8), $(8 * ((n / 2) % 4) + 4 * (n % 2)), 4;
    #KG_SIGN %w$(n), %g0, %u, %kx
#endrep
#rep u 0 4
    bfe.u32 %t, %m1, $(4 * u), 4;
    shl.b32 %t, %t, 1;
    add.u32 %t, %t, 1;
    cvt.rn.f32.u32 %ws$(u), %t;
    mul.rn.f32 %ws$(u), %kd, %ws$(u);
#endrep
#endif
#endmacro
