// ink_attn_part (kernels/ink_attn.ptx), inline: the softmax of the chunk per head.
    // softmax of the chunk per head: m = max, s <- exp(s - m), l = sum
#rep i 0 G
    mov.f32 %m$(i), 0fFF800000;
    mov.f32 %l$(i), 0f00000000;
#endrep
#rep it 0 2
    add.u32 %jj, %me, $(it * 128);
    setp.lt.u32 %p, %jj, %n;
    shl.b32 %w, %jj, 2;
    add.u32 %w, %w, %base;
#rep i 0 G
    @%p ld.shared.f32 %f, [%w + $(SC_OFF + i * CK * 4)];
    @%p max.f32 %m$(i), %m$(i), %f;
#endrep
#endrep
    mul.lo.u32 %w, %warp, $(G * 4);
    add.u32 %w, %w, %base;
#rep i 0 G
    #WARPMAX %m$(i), %e, %f
    @%q st.shared.f32 [%w + $(RD_OFF + 4 * i)], %m$(i);
#endrep
    bar.sync 0;
#rep i 0 G
    ld.shared.f32 %m$(i), [%base + $(RD_OFF + 4 * i)];
#rep v 1 4
    ld.shared.f32 %f, [%base + $(RD_OFF + v * G * 4 + 4 * i)];
    max.f32 %m$(i), %m$(i), %f;
#endrep
#endrep
#rep it 0 2
    add.u32 %jj, %me, $(it * 128);
    setp.lt.u32 %p, %jj, %n;
    shl.b32 %w, %jj, 2;
    add.u32 %w, %w, %base;
#rep i 0 G
    @%p ld.shared.f32 %f, [%w + $(SC_OFF + i * CK * 4)];
    sub.f32 %f, %f, %m$(i);
    #EXP %f, %f
    @%p st.shared.f32 [%w + $(SC_OFF + i * CK * 4)], %f;
    @%p add.f32 %l$(i), %l$(i), %f;
#endrep
#endrep
    mul.lo.u32 %w, %warp, $(G * 4);
    add.u32 %w, %w, %base;
#rep i 0 G
    #WARPSUM %l$(i), %e, %f
    @%q st.shared.f32 [%w + $(RD2_OFF + 4 * i)], %l$(i);
#endrep
    bar.sync 0;
#rep i 0 G
    ld.shared.f32 %l$(i), [%base + $(RD2_OFF + 4 * i)];
#rep v 1 4
    ld.shared.f32 %f, [%base + $(RD2_OFF + v * G * 4 + 4 * i)];
    add.f32 %l$(i), %l$(i), %f;
#endrep
#endrep

