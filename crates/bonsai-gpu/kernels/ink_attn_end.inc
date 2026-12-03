// ink_attn (kernels/ink_attn.ptx), inline: the end of a chunk. The warps'
// partial sums meet in shared memory as ((w3 + w2) + w1) + w0; warp 0 writes
// each row's record ((row * n_head + head) * maxch + chunk - first chunk of
// the row) * REC floats: m, l, pad, acc[128]. Then the tile's counter; the last
// CTA of the tile merges (kernels/ink_attn_merge.inc).
    shl.b32 %w, %lane, 4;
    add.u32 %w, %w, %base;
#rep st 0 4
    setp.ne.u32 %p, %warp, $(3 - st);
    @%p bra L_red_$(st);
#rep i 0 RT
    @!%rv$(i) bra L_redr_$(st)_$(i);
#rep hh 0 G
#if st > 0
    ld.shared.v4.f32 {%qf0, %qf1, %qf2, %qf3}, [%w + $(RED_OFF + (i * G + hh) * HD * 4)];
#rep x 0 4
    add.f32 %acc$((i * G + hh) * 4 + x), %qf$(x), %acc$((i * G + hh) * 4 + x);
#endrep
#endif
#if st < 3
    st.shared.v4.f32 [%w + $(RED_OFF + (i * G + hh) * HD * 4)], {%acc$((i * G + hh) * 4), %acc$((i * G + hh) * 4 + 1), %acc$((i * G + hh) * 4 + 2), %acc$((i * G + hh) * 4 + 3)};
#endif
#endrep
L_redr_$(st)_$(i):
#endrep
L_red_$(st):
#if st < 3
    bar.sync 0;
#endif
#endrep
    setp.ne.u32 %p, %warp, 0;
    @%p bra L_rec_done;
    ld.param.u64 %b, [p_part];
#rep i 0 RT
    @!%rv$(i) bra L_rec_$(i);
    div.u32 %e, %lo$(i), %ck;        // the row's first chunk
    div.u32 %u, %pos$(i), %ck;       // and last
    setp.lt.u32 %p, %c, %e;
    setp.gt.u32 %q, %c, %u;
    or.pred %p, %p, %q;
    @%p bra L_rec_$(i);
    sub.u32 %slot, %c, %e;
#rep hh 0 G
    mad.lo.u32 %e, %nh, $(i), %rh0;
    add.u32 %e, %e, $(hh);
    ld.param.u32 %u, [p_maxch];
    mad.lo.u32 %e, %e, %u, %slot;
    mul.wide.u32 %off, %e, $(REC * 4);
    add.u64 %a, %b, %off;
    setp.eq.u32 %q, %lane, 0;
    ld.shared.f32 %f, [%base + $(STM_OFF + (i * G + hh) * 4)];
    @%q st.global.f32 [%a], %f;
    ld.shared.f32 %f, [%base + $(STL_OFF + (i * G + hh) * 4)];
    @%q st.global.f32 [%a + 4], %f;
    mul.wide.u32 %off, %lane, 16;
    add.u64 %a, %a, %off;
    st.global.v4.f32 [%a + 16], {%acc$((i * G + hh) * 4), %acc$((i * G + hh) * 4 + 1), %acc$((i * G + hh) * 4 + 2), %acc$((i * G + hh) * 4 + 3)};
#endrep
L_rec_$(i):
#endrep
L_rec_done:
    membar.gl;
    bar.sync 0;
#if RT == 1
    // one row: its chunks are the tile's, [cf, cl] (no shared tiles with RT 1)
    setp.ne.u32 %p, %me, 0;
    @%p bra L_cnt_done;
    ld.param.u64 %a, [p_cnt];
    mad.lo.u32 %d, %t0, %nkv, %g;
    mul.wide.u32 %off, %d, 4;
    add.u64 %a, %a, %off;
    atom.global.add.u32 %d, [%a], 1;
    sub.u32 %u, %cl, %cf;
    setp.eq.u32 %p, %d, %u;
    selp.u32 %e, 1, 0, %p;
    @%p st.global.u32 [%a], 0;       // the last: reset for the next call
    st.shared.u32 [%base + $(FL_OFF)], %e;
#else
    // thread i < nrow: row t0 + i's counter (per row and KV head), if this
    // chunk is one of the row's; the CTA that completes a row merges it
    setp.ge.u32 %p, %me, %nrow;
    @%p bra L_cnt_done;
    mov.u32 %e, 0;
    add.u32 %d, %t0, %me;
    // the row's position from the registers every thread holds
    mov.u32 %j, %pos0;
#rep i 1 RT
    setp.eq.u32 %p, %me, $(i);
    selp.b32 %j, %pos$(i), %j, %p;
#endrep
    add.u32 %u, %j, 1;
    sub.u32 %jc, %u, %win;
    setp.gt.u32 %p, %u, %win;
    setp.ne.u32 %inr, %win, 0;
    and.pred %p, %p, %inr;
    selp.b32 %jc, %jc, 0, %p;
    div.u32 %jc, %jc, %ck;           // the row's first chunk
    div.u32 %u, %j, %ck;             // and last
    setp.lt.u32 %p, %c, %jc;
    setp.gt.u32 %inr, %c, %u;
    or.pred %p, %p, %inr;
    @%p bra L_cnt_put;
    sub.u32 %u, %u, %jc;             // chunks - 1
    ld.param.u64 %a, [p_cnt];
    mad.lo.u32 %d, %d, %nkv, %g;
    mul.wide.u32 %off, %d, 4;
    add.u64 %a, %a, %off;
    atom.global.add.u32 %d, [%a], 1;
    setp.eq.u32 %p, %d, %u;
    selp.u32 %e, 1, 0, %p;
    @%p st.global.u32 [%a], 0;       // the last: reset for the next call
L_cnt_put:
    shl.b32 %d, %me, 2;
    add.u32 %d, %d, %base;
    st.shared.u32 [%d + $(FL_OFF)], %e;
#endif
L_cnt_done:
    bar.sync 0;
    mov.u32 %e, 0;
#rep i 0 RT
    ld.shared.u32 %u, [%base + $(FL_OFF + 4 * i)];
    @%rv$(i) or.b32 %e, %e, %u;
#endrep
    setp.eq.u32 %p, %e, 0;
    @%p bra L_exit;
    membar.gl;
#include "ink_attn_merge.inc"
