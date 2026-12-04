// The tensor-core block loop of q4g_tc_*.ptx (see q4g_tc_down.ptx for the
// definition): blocks kb0 .. kb1 of 64 columns; per block the CTA stages
// A rows (%wrow: bf16 weight row of this thread's staging row, valid %pa)
// and B rows (%xrow: f32 activation row, valid %pb) as f16 into shared
// SA / SB (row stride SS halves), then each warp runs 4 chunks x 8 column
// tiles of mma on its 16 A rows (16 warp ..) into acc; at each segment end
// (every 4 blocks of K, or K's last block) grp += acc, acc = 0.
#macro TC_BLOCKS SA, SB
    mov.u32 %kb, %kb0;
L_blk:
    setp.ge.u32 %p, %kb, %kb1;
    @%p bra L_blk_end;
    // ---- stage block kb (64 columns), zeros past K / nout / R
    shl.b32 %col, %kb, 6;
    add.u32 %col, %col, %scol;
    setp.lt.u32 %q, %col, %kk;
#rep z 0 16
    mov.b32 %aw$(z), 0;
    mov.b32 %bw$(z), 0;
#endrep
    and.pred %p, %q, %pa;
    mul.wide.u32 %a, %col, 2;
    add.u64 %a, %wrow, %a;
#rep h 0 4
    @%p ld.global.nc.v4.f32 {%xv$(4*h), %xv$(4*h+1), %xv$(4*h+2), %xv$(4*h+3)}, [%a + $(16 * h)];
#endrep
    @!%p bra L_noa;
    // 16 bf16 pairs -> 16 f16 pairs (xv holds the raw words here)
#rep z 0 16
    mov.b32 %u, %xv$(z);
    shl.b32 %c, %u, 16;
    mov.b32 %f, %c;
    and.b32 %c, %u, 0xffff0000;
    mov.b32 %e, %c;
    cvt.rn.f16x2.f32 %aw$(z), %e, %f;
#endrep
L_noa:
    and.pred %p, %q, %pb;
    mul.wide.u32 %a, %col, 4;
    add.u64 %a, %xrow, %a;
#rep h 0 8
    @%p ld.global.nc.v4.f32 {%xv$(4*h), %xv$(4*h+1), %xv$(4*h+2), %xv$(4*h+3)}, [%a + $(16 * h)];
#endrep
    @!%p bra L_nob;
#rep z 0 16
    cvt.rn.f16x2.f32 %bw$(z), %xv$(2*z+1), %xv$(2*z);
#endrep
L_nob:
    bar.sync 0;
#rep h 0 4
    st.shared.v4.b32 [%as + $(16 * h)], {%aw$(4*h), %aw$(4*h+1), %aw$(4*h+2), %aw$(4*h+3)};
    st.shared.v4.b32 [%bs + $(16 * h)], {%bw$(4*h), %bw$(4*h+1), %bw$(4*h+2), %bw$(4*h+3)};
#endrep
    bar.sync 0;
    // ---- 4 chunks x 8 column tiles of mma; warp rows 16 warp + g8 (+8)
#rep ch 0 4
    mov.u32 %u, $(SA);
    mad.lo.u32 %c, %warp, 16, %g8;
    mul.lo.u32 %c, %c, $(SS * 2);
    add.u32 %u, %u, %c;
    shl.b32 %c, %tig, 2;
    add.u32 %u, %u, %c;
    ld.shared.b32 %fa0, [%u + $(32 * ch)];
    ld.shared.b32 %fa1, [%u + $(32 * ch + 8 * SS * 2)];
    ld.shared.b32 %fa2, [%u + $(32 * ch + 16)];
    ld.shared.b32 %fa3, [%u + $(32 * ch + 8 * SS * 2 + 16)];
    mov.u32 %u, $(SB);
    mul.lo.u32 %c, %g8, $(SS * 2);
    add.u32 %u, %u, %c;
    shl.b32 %c, %tig, 2;
    add.u32 %u, %u, %c;
#rep j 0 8
    ld.shared.b32 %fb0, [%u + $(32 * ch + 8 * j * SS * 2)];
    ld.shared.b32 %fb1, [%u + $(32 * ch + 8 * j * SS * 2 + 16)];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%acc$(4*j), %acc$(4*j+1), %acc$(4*j+2), %acc$(4*j+3)}, {%fa0, %fa1, %fa2, %fa3}, {%fb0, %fb1}, {%acc$(4*j), %acc$(4*j+1), %acc$(4*j+2), %acc$(4*j+3)};
#endrep
#endrep
    // segment end (every 4 blocks, or K's last block): grp += acc, acc = 0
    add.u32 %kb, %kb, 1;
    and.b32 %c, %kb, 3;
    setp.eq.u32 %p, %c, 0;
    setp.eq.or.u32 %p, %kb, %nkb, %p;
    @!%p bra L_blk;
#rep z 0 32
    add.rn.f32 %grp$(z), %grp$(z), %acc$(z);
    mov.f32 %acc$(z), 0f00000000;
#endrep
    bra L_blk;
L_blk_end:
#endmacro
