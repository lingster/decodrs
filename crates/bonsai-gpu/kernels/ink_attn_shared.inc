// ink_attn (kernels/ink_attn.ptx), inline: a shared tile. Tiles from p_ntn on
// are groups of RT consecutive rows of the call, of any sequences, for the
// chunks c < p_sc (full slots): their keys lie in pages every sequence shares
// (InkAttn::shared_keys), read once for the group. Rows keep their own
// positions; keys past a row's position get probability 0 as in any tile.
    sub.u32 %tile, %tile, %u;
    mul.lo.u32 %t0, %tile, $(RT);
    ld.param.u32 %n, [p_nrows];
    setp.ge.u32 %p, %t0, %n;
    @%p bra L_exit;
    sub.u32 %nrow, %n, %t0;
    min.u32 %nrow, %nrow, $(RT);
    ld.param.u64 %a, [p_seq];
    mul.wide.u32 %off, %t0, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %s, [%a];          // its block table (the shared pages)
    ld.param.u64 %a, [p_pos];
    add.u64 %a, %a, %off;
    ld.global.u32 %p0, [%a];
    mov.u32 %plast, 0;
#rep i 0 RT
    setp.gt.u32 %rv$(i), %nrow, $(i);
    mov.u32 %pos$(i), 0;
    @%rv$(i) ld.global.u32 %pos$(i), [%a + $(4 * i)];
    max.u32 %plast, %plast, %pos$(i);
    add.u32 %u, %pos$(i), 1;
    sub.u32 %e, %u, %win;
    setp.gt.u32 %p, %u, %win;
    and.pred %p, %p, %q;
    selp.b32 %lo$(i), %e, 0, %p;
#endrep
    mov.u32 %c, %ctaid.x;
    ld.param.u32 %u, [p_sc];
    setp.ge.u32 %p, %c, %u;
    @%p bra L_exit;
    mul.lo.u32 %cs, %c, %ck;
    mov.u32 %ja, %cs;
    add.u32 %jb, %cs, %ck;
    add.u32 %jb, %jb, -1;
    min.u32 %jb, %jb, %plast;
    setp.gt.u32 %p, %ja, %jb;
    @%p bra L_exit;
    bra L_tile_ready;
