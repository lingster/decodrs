// The code-plane few-row body (kq_mv.ptx, qmix_mv.ptx); see kq_mv.ptx.

#macro KQ_MV_BODY MANY, LO, HI, UNIT, MIN, BIAS, TABLE, DSEC, DENSE, GLUIN
    .reg .b32 %w<32>, %c<16>, %hw<8>, %m<2>, %dd, %x<4>, %I, %SQ, %one;
    .reg .b32 %tb<4>, %sel, %hs, %ta, %tbb, %tc;
    .reg .f32 %ws<8>, %wo<4>, %dx<4>, %kd, %kdm;
    .reg .b16 %h<2>;
#if TABLE
    #IQ4_TABLE
#endif
    mov.b32 %one, 0x01010101;
    #MV_PROLOGUE $(32 * (16 * (LO + HI) + 8 + 4 * DSEC)), $(MANY), $(DENSE)
    #GROUP_BASE $(32 * (16 * (LO + HI) + 8 + 4 * DSEC))
#rep p 0 LO
    ld.global.nc.v4.u32 {%c$(4 * p), %c$(4 * p + 1), %c$(4 * p + 2), %c$(4 * p + 3)}, [%wp + $(p * 512)];
#endrep
#rep p 0 HI
    ld.global.nc.v4.u32 {%hw$(4 * p), %hw$(4 * p + 1), %hw$(4 * p + 2), %hw$(4 * p + 3)}, [%wp + $((LO + p) * 512)];
#endrep
    // meta at META + lane * 8 = %wp - lane * 8 + META; d at D + lane * 4
    mul.wide.u32 %off, %lane, 8;
    sub.u64 %a, %wp, %off;
    ld.global.nc.v2.u32 {%m0, %m1}, [%a + $(512 * (LO + HI))];
#if DSEC
    mul.wide.u32 %off, %lane, 12;
    sub.u64 %a, %wp, %off;
    ld.global.nc.u32 %dd, [%a + $(512 * (LO + HI) + 256)];
#endif
    // the activations' round trip overlaps the weights'
#if GLUIN
    .reg .f32 %gu<4>, %gue;
#endif
    #TOK_STAGE $(GLUIN)
    #KQ_SCALES $(UNIT), $(MIN), $(DSEC)
#if TABLE
#rep k 0 16
    #FP4_DEC %w$(2 * k), %w$(2 * k + 1), %c$(k), %sel, %hs, %ta, %tbb, %tc
#endrep
#else
#rep n 0 32
    #KQ_WORD $(n), $(LO), $(HI), $(BIAS)
#endrep
#endif
    #KQ_PAIR_LOOP $(UNIT), $(MIN)
    #MV_EPILOGUE $(MANY)
#endmacro
