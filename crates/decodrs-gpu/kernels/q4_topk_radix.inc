// q4_topk (kernels/q4_topk.ptx), inline: the radix select. Each pass counts
// the keys that match the bits chosen so far (prefix under mask) by their
// next bits (keys from registers, thread i owning pools KPT i .. KPT i +
// KPT - 1, or from global memory); warp 0 finds the bin holding the need-th
// largest of them and the keys still needed in it: lane L sums bins 64L ..
// 64L + 63, a suffix scan over lanes finds the lane L* where the count
// crosses `need`, then the warp splits L*'s bins two per lane, scans again.
#macro RADIX sh, bm
    shl.b32 %e, %me, 2;
    add.u32 %e, %e, %base;
#rep z 0 NB / NT
    st.shared.u32 [%e + $(z * NT * 4)], 0;
#endrep
    bar.sync 0;
    @!%inreg bra L_hg$(UID);
    @%wempty bra L_hd$(UID);
#rep k 0 KPT
    mad.lo.u32 %j, %me, $(KPT), $(k);
    setp.lt.u32 %p, %j, %nvis;
    and.b32 %e, %kr$(k), %mask;
    setp.eq.and.u32 %p, %e, %prefix, %p;
    shr.u32 %e, %kr$(k), $(sh);
    and.b32 %e, %e, $(bm);
    shl.b32 %e, %e, 2;
    add.u32 %e, %e, %base;
    @%p red.shared.add.u32 [%e], 1;
#endrep
    bra L_hd$(UID);
L_hg$(UID):
    mov.u32 %j, %me;
L_h$(UID):
    setp.ge.u32 %p, %j, %nvis;
    @%p bra L_hd$(UID);
    mul.wide.u32 %off, %j, 4;
    add.u64 %a, %row, %off;
    ld.global.u32 %key, [%a];
    and.b32 %e, %key, %mask;
    setp.eq.u32 %q, %e, %prefix;
    @!%q bra L_hn$(UID);
    shr.u32 %e, %key, $(sh);
    and.b32 %e, %e, $(bm);
    shl.b32 %e, %e, 2;
    add.u32 %e, %e, %base;
    red.shared.add.u32 [%e], 1;
L_hn$(UID):
    add.u32 %j, %j, $(NT);
    bra L_h$(UID);
L_hd$(UID):
    bar.sync 0;
    setp.ne.u32 %p, %warp, 0;
    @%p bra L_fd$(UID);
    shl.b32 %e, %lane, 8;
    add.u32 %e, %e, %base;
    mov.u32 %c, 0;
#rep z 0 16
    ld.shared.v4.u32 {%x, %v, %w, %b}, [%e + $(16 * z)];
    add.u32 %c, %c, %x;
    add.u32 %c, %c, %v;
    add.u32 %c, %c, %w;
    add.u32 %c, %c, %b;
#endrep
    mov.u32 %run, %c;
#rep k 0 5
    shfl.sync.down.b32 %x, %run, $(1 << k), 31, 0xffffffff;
    add.u32 %v, %lane, $(1 << k);
    setp.lt.u32 %p, %v, 32;
    @%p add.u32 %run, %run, %x;
#endrep
    sub.u32 %run, %run, %c;          // matching keys in the bins above this lane's
    // the lane L* whose bins hold the need-th key: run < need <= run + c
    setp.lt.u32 %p, %run, %need;
    add.u32 %v, %run, %c;
    setp.ge.and.u32 %p, %v, %need, %p;
    vote.sync.ballot.b32 %bal, %p, 0xffffffff;
    bfind.u32 %x, %bal;
    shfl.sync.idx.b32 %run, %run, %x, 31, 0xffffffff;
    // the warp splits L*'s 64 bins: lane l bins 64 L* + 2l (+1); suffix sums
    shl.b32 %e, %x, 8;
    shl.b32 %v, %lane, 3;
    add.u32 %e, %e, %v;
    add.u32 %e, %e, %base;
    ld.shared.v2.u32 {%w, %b}, [%e];  // bins 2l, 2l + 1
    add.u32 %c, %w, %b;
    mov.u32 %pre, %c;
#rep k 0 5
    shfl.sync.down.b32 %v, %pre, $(1 << k), 31, 0xffffffff;
    add.u32 %u, %lane, $(1 << k);
    setp.lt.u32 %p, %u, 32;
    @%p add.u32 %pre, %pre, %v;
#endrep
    sub.u32 %pre, %pre, %c;
    add.u32 %pre, %pre, %run;        // keys in the bins above 2l + 1
    setp.lt.u32 %p, %pre, %need;
    add.u32 %v, %pre, %c;
    setp.ge.and.u32 %p, %v, %need, %p;
    @!%p bra L_fd$(UID);
    shl.b32 %u, %x, 6;
    shl.b32 %v, %lane, 1;
    add.u32 %u, %u, %v;              // bin 2l
    add.u32 %v, %pre, %b;
    setp.ge.u32 %p, %v, %need;       // in bin 2l + 1
    @%p add.u32 %u, %u, 1;
    @!%p mov.u32 %pre, %v;
    sub.u32 %v, %need, %pre;
    st.shared.v2.u32 [%base + $(FD_OFF)], {%u, %v};
L_fd$(UID):
    bar.sync 0;
    ld.shared.v2.u32 {%b, %need}, [%base + $(FD_OFF)];
    shl.b32 %b, %b, $(sh);
    or.b32 %prefix, %prefix, %b;
    or.b32 %mask, %mask, $(bm << sh);
#endmacro

#RADIX 21, 2047
#RADIX 10, 2047
#RADIX 0, 1023
