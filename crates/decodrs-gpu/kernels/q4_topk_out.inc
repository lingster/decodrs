// q4_topk (kernels/q4_topk.ptx), inline: T = prefix is the n_top-th largest
// key and `need` keys equal to T are taken. One ascending pass over the pools
// in chunks of NT: a pool is taken if its key > T, or == T with fewer than
// `need` equal keys before it; its output slot is the number of pools taken
// before it (ballots, per-warp counts in shared memory, running bases).
    mov.u32 %ebase, 0;
    mov.u32 %obase, 0;
    mov.u32 %j0, 0;
    mov.u32 %lt, %lanemask_lt;
    shl.b32 %off32, %warp, 2;
    add.u32 %off32, %off32, %base;
    ld.param.u64 %a, [p_sel];
    mul.lo.u32 %e, %t, %ntop;
    mul.wide.u32 %off, %e, 4;
    add.u64 %row2, %a, %off;
L_o:
    setp.ge.u32 %p, %j0, %nvis;
    @%p bra L_exit;
    add.u32 %j, %j0, %me;
    setp.lt.u32 %q, %j, %nvis;
    mov.u32 %key, 0;
    mul.wide.u32 %off, %j, 4;
    add.u64 %a, %row, %off;
    @%q ld.global.u32 %key, [%a];
    setp.eq.u32 %eq, %key, %prefix;
    and.pred %eq, %eq, %q;
    setp.gt.u32 %gt, %key, %prefix;
    and.pred %gt, %gt, %q;
    // rank among the keys == T
    vote.sync.ballot.b32 %bal, %eq, 0xffffffff;
    and.b32 %pre, %bal, %lt;
    popc.b32 %pre, %pre;
    popc.b32 %c, %bal;
    setp.eq.u32 %p, %lane, 0;
    @%p st.shared.u32 [%off32 + $(WE_OFF)], %c;
    bar.sync 0;
    mov.u32 %x, 0;
    mov.u32 %tot, 0;
#rep z 0 NW
    ld.shared.u32 %v, [%base + $(WE_OFF + 4 * z)];
    setp.gt.u32 %p, %warp, $(z);
    @%p add.u32 %x, %x, %v;
    add.u32 %tot, %tot, %v;
#endrep
    add.u32 %x, %x, %pre;
    add.u32 %x, %x, %ebase;
    add.u32 %ebase, %ebase, %tot;
    setp.lt.u32 %take, %x, %need;
    and.pred %take, %take, %eq;
    or.pred %take, %take, %gt;
    // output slot among the taken
    vote.sync.ballot.b32 %bal, %take, 0xffffffff;
    and.b32 %pre, %bal, %lt;
    popc.b32 %pre, %pre;
    popc.b32 %c, %bal;
    setp.eq.u32 %p, %lane, 0;
    @%p st.shared.u32 [%off32 + $(WS_OFF)], %c;
    bar.sync 0;
    mov.u32 %x, 0;
    mov.u32 %tot, 0;
#rep z 0 NW
    ld.shared.u32 %v, [%base + $(WS_OFF + 4 * z)];
    setp.gt.u32 %p, %warp, $(z);
    @%p add.u32 %x, %x, %v;
    add.u32 %tot, %tot, %v;
#endrep
    add.u32 %x, %x, %pre;
    add.u32 %x, %x, %obase;
    add.u32 %obase, %obase, %tot;
    mul.wide.u32 %off, %x, 4;
    add.u64 %a, %row2, %off;
    @%take st.global.u32 [%a], %j;
    add.u32 %j0, %j0, $(NT);
    bra L_o;
