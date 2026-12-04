// q4_attn (kernels/q4_attn.ptx), inline: row t's key list. pos = p, nvis = (p + 1) /
// ratio, gath = a selection exists and nvis > ntop; nkeys entries: p + 1
// (dense) or ntr = ntop * ratio selected positions + the tail tail0 ..= p
// (tail0 = nvis * ratio); selrow = &sel[t][0].
    ld.param.u64 %a, [p_pos];
    mul.wide.u32 %off, %t, 4;
    add.u64 %a, %a, %off;
    ld.global.u32 %pos, [%a];
    ld.param.u32 %ratio, [p_ratio];
    ld.param.u32 %ntop, [p_ntop];
    ld.param.u64 %selrow, [p_sel];
    add.u32 %nkeys, %pos, 1;
    mov.u32 %nvis, 0;
    setp.ne.u32 %gath, %ratio, 0;
    @%gath div.u32 %nvis, %nkeys, %ratio;
    setp.gt.u32 %p, %nvis, %ntop;
    and.pred %gath, %gath, %p;
    setp.ne.u64 %p, %selrow, 0;
    and.pred %gath, %gath, %p;
    mul.lo.u32 %ntr, %ntop, %ratio;
    mul.lo.u32 %tail0, %nvis, %ratio;
    sub.u32 %e, %nkeys, %tail0;
    add.u32 %e, %e, %ntr;
    @%gath mov.u32 %nkeys, %e;
    mul.wide.u32 %off, %t, %ntop;
    shl.b64 %off, %off, 2;
    add.u64 %selrow, %selrow, %off;
