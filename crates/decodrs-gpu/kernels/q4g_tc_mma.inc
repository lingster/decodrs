// The tensor-core block loop of q4g_tc_*.ptx (see q4g_tc_down.ptx for the
// definition): blocks kb0 .. kb1 of 64 columns; per block the CTA stages
// A rows (%wrow: bf16 weight row of this thread's staging row, valid %pa)
// and B rows (%xrow: f32 activation row, valid %pb) as f16 into shared
// SA / SB (two buffers of 64 rows, row stride SS halves), then each warp
// runs 4 chunks x 8 column tiles of mma on its 16 A rows (16 warp ..) into
// acc; at each segment end (every 4 blocks of K, or K's last block)
// grp += acc, acc = 0. Block kb + 1's global loads are in flight (raw, in
// registers) while block kb is computed; one barrier per block.
// k slots: in a 16-column chunk, thread tig's mma slots 2 tig, 2 tig + 1,
// 2 tig + 8, 2 tig + 9 hold columns 4 tig .. 4 tig + 3 (both operands).
// P1 (with CPA = 0; BH: the low parts come from global, %xlo bytes after
// the high parts): B also as its low parts f16(x - f16(x)) in a
// third pair of buffers 2 * 64 * SS halves after B's, each B fragment's
// mma followed by its low part's (dynamic shared memory: 60 KiB).
// CPA (with BH): B goes global -> shared by cp.async (register %nbuf).
// The including file sets CPA, BH (1: the B rows are f16 already, %xrow
// points at halves; 0: f32, rounded here), SPT (halves of A and of B a thread stages per
// block: 32 for 128 threads, 16 for 256) and NTW (8-row column tiles per
// warp), and sets %wo (byte offset of the warp's 16 A rows: 16 * row * SS
// * 2) and %wr (of its first B row) before TC_BLOCKS.
// raw loads of block KB into %xv (A: SPT / 2 bf16-pair words in xv0.. as
// f32 bits; B: SPT floats after them), zero when out of range
#macro TC_LD KB, DBUF
    shl.b32 %col, $(KB), 6;
    add.u32 %col, %col, %scol;
    setp.lt.u32 %q, %col, %kk;
    setp.lt.u32 %p, $(KB), %kb1;
    and.pred %q, %q, %p;
#rep z 0 3 * SPT / 2
    mov.f32 %xv$(z), 0f00000000;
#endrep
    and.pred %p, %q, %pa;
    mul.wide.u32 %a, %col, 2;
    add.u64 %a, %wrow, %a;
#rep h 0 SPT / 8
    @%p ld.global.nc.v4.f32 {%xv$(4*h), %xv$(4*h+1), %xv$(4*h+2), %xv$(4*h+3)}, [%a + $(16 * h)];
#endrep
    and.pred %p, %q, %pb;
#if CPA
    // CPA (needs BH): B's f16 halves straight into buffer DBUF by cp.async
    // (zero-filled when out of range); waited for before the barrier
    mad.lo.u32 %u, $(DBUF), $(64 * SS * 2), %bs;
    selp.u32 %c, 16, 0, %p;
    mul.wide.u32 %a, %col, 2;
    add.u64 %a, %xrow, %a;
#rep h 0 SPT / 8
    cp.async.cg.shared.global [%u + $(16 * h)], [%a + $(16 * h)], 16, %c;
#endrep
    cp.async.commit_group;
#else
#if BH
    // B already f16 (BH): SPT / 2 words after A's
    mul.wide.u32 %a, %col, 2;
    add.u64 %a, %xrow, %a;
#rep h 0 SPT / 8
    @%p ld.global.nc.v4.f32 {%xv$(SPT/2+4*h), %xv$(SPT/2+4*h+1), %xv$(SPT/2+4*h+2), %xv$(SPT/2+4*h+3)}, [%a + $(16 * h)];
#endrep
#if P1
    // and its low parts (%xlo bytes further: R K halves), SPT / 2 more words
    add.u64 %a, %a, %xlo;
#rep h 0 SPT / 8
    @%p ld.global.nc.v4.f32 {%xv$(SPT+4*h), %xv$(SPT+4*h+1), %xv$(SPT+4*h+2), %xv$(SPT+4*h+3)}, [%a + $(16 * h)];
#endrep
#endif
#else
    mul.wide.u32 %a, %col, 4;
    add.u64 %a, %xrow, %a;
#rep h 0 SPT / 4
    @%p ld.global.nc.v4.f32 {%xv$(SPT/2+4*h), %xv$(SPT/2+4*h+1), %xv$(SPT/2+4*h+2), %xv$(SPT/2+4*h+3)}, [%a + $(16 * h)];
#endrep
#endif
#endif
#endmacro

// convert the raw block to f16 and store it in buffer BUF (0 / 1, a reg)
#macro TC_ST BUF
#rep z 0 SPT / 2
    mov.b32 %u, %xv$(z);
    shl.b32 %c, %u, 16;
    mov.b32 %f, %c;
    and.b32 %c, %u, 0xffff0000;
    mov.b32 %e, %c;
    cvt.rn.f16x2.f32 %aw$(z), %e, %f;
#if CPA
#else
#if BH
    mov.b32 %bw$(z), %xv$(SPT/2+z);
#else
    cvt.rn.f16x2.f32 %bw$(z), %xv$(SPT/2+2*z+1), %xv$(SPT/2+2*z);
#endif
#endif
#endrep
    mad.lo.u32 %u, $(BUF), $(64 * SS * 2), %as;
    mad.lo.u32 %c, $(BUF), $(64 * SS * 2), %bs;
#rep h 0 SPT / 8
    st.shared.v4.b32 [%u + $(16 * h)], {%aw$(4*h), %aw$(4*h+1), %aw$(4*h+2), %aw$(4*h+3)};
#if CPA
#else
    st.shared.v4.b32 [%c + $(16 * h)], {%bw$(4*h), %bw$(4*h+1), %bw$(4*h+2), %bw$(4*h+3)};
#endif
#endrep
#if P1
    // P1: the low parts into the B-low buffers (2 * 64 * SS halves after B)
#rep z 0 SPT / 2
#if BH
    mov.b32 %bw$(z), %xv$(SPT+z);
#else
    #LO2 %bw$(z), %xv$(SPT/2+2*z), %xv$(SPT/2+2*z+1)
#endif
#endrep
#rep h 0 SPT / 8
    st.shared.v4.b32 [%c + $(2 * 64 * SS * 2 + 16 * h)], {%bw$(4*h), %bw$(4*h+1), %bw$(4*h+2), %bw$(4*h+3)};
#endrep
#endif
#endmacro

#macro TC_BLOCKS SA, SB
    mov.u32 %kb, %kb0;
    mov.u32 %buf, 0;
    #TC_LD %kb, %buf
    #TC_ST %buf
#if CPA
    cp.async.wait_all;
#endif
    bar.sync 0;
L_blk:
    setp.ge.u32 %p, %kb, %kb1;
    @%p bra L_blk_end;
    add.u32 %c, %kb, 1;
#if CPA
    xor.b32 %nbuf, %buf, 1;
#endif
    #TC_LD %c, %nbuf
    // ---- block kb: 4 chunks x 8 column tiles of mma from buffer buf
    mov.u32 %u, $(SA);
    mad.lo.u32 %u, %buf, $(64 * SS * 2), %u;
    add.u32 %u, %u, %wo;
    mad.lo.u32 %u, %g8, $(SS * 2), %u;
    shl.b32 %c, %tig, 3;
    add.u32 %u, %u, %c;
    mov.u32 %row, $(SB);
    mad.lo.u32 %row, %buf, $(64 * SS * 2), %row;
    add.u32 %row, %row, %wr;
    mad.lo.u32 %row, %g8, $(SS * 2), %row;
    add.u32 %row, %row, %c;
#rep ch 0 4
    ld.shared.v2.b32 {%fa0, %fa2}, [%u + $(32 * ch)];
    ld.shared.v2.b32 {%fa1, %fa3}, [%u + $(32 * ch + 8 * SS * 2)];
#rep j 0 NTW
    ld.shared.v2.b32 {%fb0, %fb1}, [%row + $(32 * ch + 8 * j * SS * 2)];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%acc$(4*j), %acc$(4*j+1), %acc$(4*j+2), %acc$(4*j+3)}, {%fa0, %fa1, %fa2, %fa3}, {%fb0, %fb1}, {%acc$(4*j), %acc$(4*j+1), %acc$(4*j+2), %acc$(4*j+3)};
#if P1
    ld.shared.v2.b32 {%fb0, %fb1}, [%row + $(2 * 64 * SS * 2 + 32 * ch + 8 * j * SS * 2)];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%acc$(4*j), %acc$(4*j+1), %acc$(4*j+2), %acc$(4*j+3)}, {%fa0, %fa1, %fa2, %fa3}, {%fb0, %fb1}, {%acc$(4*j), %acc$(4*j+1), %acc$(4*j+2), %acc$(4*j+3)};
#endif
#endrep
#endrep
    // block kb + 1 into the other buffer (its readers finished at the last barrier)
    xor.b32 %buf, %buf, 1;
    #TC_ST %buf
#if CPA
    cp.async.wait_all;
#endif
    bar.sync 0;
    // segment end (every 4 blocks, or K's last block): grp += acc, acc = 0
    add.u32 %kb, %kb, 1;
    and.b32 %c, %kb, 3;
    setp.eq.u32 %p, %c, 0;
    setp.eq.or.u32 %p, %kb, %nkb, %p;
    @!%p bra L_blk;
#rep z 0 4 * NTW
    add.rn.f32 %grp$(z), %grp$(z), %acc$(z);
    mov.f32 %acc$(z), 0f00000000;
#endrep
    bra L_blk;
L_blk_end:
#endmacro
