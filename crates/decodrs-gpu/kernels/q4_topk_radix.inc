// q4_topk (kernels/q4_topk.ptx), inline: the radix select. Each pass counts
// the keys that match the bits chosen so far (prefix under mask) by their
// next bits; warp 0 finds the bin holding the need-th largest of them (lane
// L sums bins 64L..64L+63, a suffix scan over lanes, the one lane where the
// count crosses `need` walks its bins down) and the keys still needed in it.
#macro RADIX sh, bm
    shl.b32 %e, %me, 2;
    add.u32 %e, %e, %base;
#rep z 0 NB / NT
    st.shared.u32 [%e + $(z * NT * 4)], 0;
#endrep
    bar.sync 0;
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
    setp.ge.u32 %p, %run, %need;
    add.u32 %v, %run, %c;
    setp.lt.u32 %q, %v, %need;
    or.pred %p, %p, %q;
    @%p bra L_fd$(UID);
    mov.u32 %b, 63;
L_sc$(UID):
    shl.b32 %v, %b, 2;
    add.u32 %v, %v, %e;
    ld.shared.u32 %x, [%v];
    add.u32 %v, %run, %x;
    setp.ge.u32 %p, %v, %need;
    @%p bra L_sf$(UID);
    mov.u32 %run, %v;
    sub.u32 %b, %b, 1;
    bra L_sc$(UID);
L_sf$(UID):
    shl.b32 %v, %lane, 6;
    add.u32 %b, %b, %v;
    sub.u32 %v, %need, %run;
    st.shared.v2.u32 [%base + $(FD_OFF)], {%b, %v};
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
