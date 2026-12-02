//! CPU dequantisers and scalar float conversions.
//!
//! # PTQ1_0 (ggml type 143) — "Prism ternary, group 128"
//!
//! A tensor row is a sequence of 28-byte blocks, each encoding 128 weights:
//!
//! ```text
//! offset  size  field
//!      0    24  qs   5 trits per byte  -> 120 weights
//!     24     2  qh   4 trits per byte  ->   8 weights
//!     26     2  d    IEEE half, little endian: the block scale
//! ```
//!
//! A byte `b` holds its trits as a base-3 fixed-point fraction. Trit `n`
//! (`n = 0` is the most significant) is recovered with wrapping u8 arithmetic:
//!
//! ```text
//! q    = (b * 3^n) mod 256
//! trit = (q * 3) >> 8          // 0, 1, 2
//! w    = (trit - 1) * d        // -d, 0, +d
//! ```
//!
//! The trits are *striped*, not stored in element order. With `e` the element
//! index inside the block (0..128):
//!
//! ```text
//! e in   0..80   : byte qs[      e % 16], trit e / 16          (16 bytes x 5 trits)
//! e in  80..120  : byte qs[16 + (e-80) % 8], trit (e-80) / 8   ( 8 bytes x 5 trits)
//! e in 120..128  : byte qh[(e-120) % 2],  trit (e-120) / 2     ( 2 bytes x 4 trits)
//! ```
//!
//! (This is ggml's TQ1_0 staging `{32, 16, 8}` applied to a 24-byte `qs`.)
//!
//! # PQ2_0 (ggml type 142)
//!
//! 34-byte blocks of 128 weights: `d` (half) first, then 32 bytes of 2-bit
//! codes, element `j` at bits `2*(j%4)` of byte `j/4`; `w = (code - 1) * d`.

/// Weights per PTQ1_0 block.
pub const PTQ1_0_BLOCK: usize = 128;
/// Bytes per PTQ1_0 block.
pub const PTQ1_0_BLOCK_BYTES: usize = 28;
/// Weights per PQ2_0 block.
pub const PQ2_0_BLOCK: usize = 128;
/// Bytes per PQ2_0 block.
pub const PQ2_0_BLOCK_BYTES: usize = 34;

/// IEEE 754 half -> f32 (exact).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: normalise
            let shift = man.leading_zeros() - 21; // man has 10 significant bits
            let man = (man << shift) & 0x3ff;
            let exp = 1 + 127 - 15 - shift;
            sign | (exp << 23) | (man << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> IEEE 754 half, round-to-nearest-even (what `_cvtss_sh` / ggml do).
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x007f_ffff;
    if exp == 0xff {
        // inf / nan
        return sign | 0x7c00 | if man != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00; // overflow -> inf
    }
    if e <= 0 {
        if e < -10 {
            return sign; // underflow -> signed zero
        }
        // subnormal half
        let man = man | 0x0080_0000;
        let shift = (14 - e) as u32; // 14..=24
        let half = man >> shift;
        let rem = man & ((1 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round = (rem > halfway || (rem == halfway && (half & 1) == 1)) as u32;
        return sign | (half + round) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let round = (rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1)) as u32;
    // a carry out of the mantissa correctly bumps the exponent (and overflows to inf)
    sign | (half + round) as u16
}

/// bfloat16 -> f32 (exact: bf16 is the top 16 bits of an f32).
#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// f32 -> bfloat16, round-to-nearest-even; bit-identical to ggml's
/// `ggml_compute_fp32_to_bf16`.
#[inline]
pub fn f32_to_bf16(f: f32) -> u16 {
    let i = f.to_bits();
    if (i & 0x7fff_ffff) > 0x7f80_0000 {
        return ((i >> 16) | 64) as u16; // quiet nan
    }
    (i.wrapping_add(0x7fff + ((i >> 16) & 1)) >> 16) as u16
}

/// Decode trit `n` (0 = most significant) of a packed byte to 0/1/2.
#[inline]
pub const fn trit(byte: u8, n: usize) -> u8 {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let q = byte.wrapping_mul(POW3[n]);
    ((q as u16 * 3) >> 8) as u8
}

/// `TRITS[b][n]` = signed trit `n` (-1, 0, +1) of byte `b`.
pub static TRITS: [[i8; 5]; 256] = {
    let mut t = [[0i8; 5]; 256];
    let mut b = 0;
    while b < 256 {
        let mut n = 0;
        while n < 5 {
            t[b][n] = trit(b as u8, n) as i8 - 1;
            n += 1;
        }
        b += 1;
    }
    t
};

/// Decode one 28-byte PTQ1_0 block into its 128 trits (element order) and
/// return the block scale.
#[inline]
pub fn ptq1_0_decode_block(block: &[u8], out: &mut [i8; PTQ1_0_BLOCK]) -> f32 {
    debug_assert_eq!(block.len(), PTQ1_0_BLOCK_BYTES);
    // 16 bytes x 5 trits -> elements 0..80
    for m in 0..16 {
        let t = &TRITS[block[m] as usize];
        for n in 0..5 {
            out[n * 16 + m] = t[n];
        }
    }
    // 8 bytes x 5 trits -> elements 80..120
    for m in 0..8 {
        let t = &TRITS[block[16 + m] as usize];
        for n in 0..5 {
            out[80 + n * 8 + m] = t[n];
        }
    }
    // 2 bytes x 4 trits -> elements 120..128
    for h in 0..2 {
        let t = &TRITS[block[24 + h] as usize];
        for n in 0..4 {
            out[120 + n * 2 + h] = t[n];
        }
    }
    f16_to_f32(u16::from_le_bytes([block[26], block[27]]))
}

/// Dequantise a run of PTQ1_0 blocks. `out.len()` must be `128 * n_blocks`.
pub fn dequantize_ptq1_0(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % PTQ1_0_BLOCK_BYTES, 0);
    assert_eq!(out.len(), data.len() / PTQ1_0_BLOCK_BYTES * PTQ1_0_BLOCK);
    let mut q = [0i8; PTQ1_0_BLOCK];
    for (blk, o) in data
        .chunks_exact(PTQ1_0_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(PTQ1_0_BLOCK))
    {
        let d = ptq1_0_decode_block(blk, &mut q);
        for (o, &t) in o.iter_mut().zip(q.iter()) {
            *o = t as f32 * d;
        }
    }
}

/// Dequantise a run of PQ2_0 blocks. `out.len()` must be `128 * n_blocks`.
pub fn dequantize_pq2_0(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % PQ2_0_BLOCK_BYTES, 0);
    assert_eq!(out.len(), data.len() / PQ2_0_BLOCK_BYTES * PQ2_0_BLOCK);
    for (blk, o) in data
        .chunks_exact(PQ2_0_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(PQ2_0_BLOCK))
    {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for (j, o) in o.iter_mut().enumerate() {
            let code = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3;
            *o = (code as i32 - 1) as f32 * d;
        }
    }
}

/// Dequantise Q8_0 (type 8): 34-byte blocks of 32: half scale + 32 x i8.
pub fn dequantize_q8_0(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % 34, 0);
    assert_eq!(out.len(), data.len() / 34 * 32);
    for (blk, o) in data.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for (o, &q) in o.iter_mut().zip(&blk[2..]) {
            *o = q as i8 as f32 * d;
        }
    }
}

/// Dequantise Q4_K (type 12): 144-byte super-blocks of 256 weights.
///
/// Layout: `d` (half), `dmin` (half), 12 bytes of 6-bit scales/mins for the 8
/// sub-blocks of 32, then 128 bytes of 4-bit codes. `w = d*sc*q - dmin*m`.
pub fn dequantize_q4_k(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % 144, 0);
    assert_eq!(out.len(), data.len() / 144 * 256);
    for (blk, o) in data.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        // 6-bit (scale, min) of sub-block j
        let scale_min = |j: usize| -> (u8, u8) {
            if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                (
                    (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                )
            }
        };
        for pair in 0..4 {
            let (sc1, m1) = scale_min(2 * pair);
            let (sc2, m2) = scale_min(2 * pair + 1);
            let (d1, min1) = (d * sc1 as f32, dmin * m1 as f32);
            let (d2, min2) = (d * sc2 as f32, dmin * m2 as f32);
            let q = &qs[pair * 32..pair * 32 + 32];
            let o = &mut o[pair * 64..pair * 64 + 64];
            for l in 0..32 {
                o[l] = d1 * (q[l] & 0xF) as f32 - min1;
                o[l + 32] = d2 * (q[l] >> 4) as f32 - min2;
            }
        }
    }
}

/// Dequantise Q5_K (type 13): 176-byte super-blocks of 256 weights.
///
/// Layout: `d` (half), `dmin` (half), 12 bytes of 6-bit scales/mins (as
/// Q4_K), 32 bytes of high bits (`qh[l]` bit `2*pair` / `2*pair+1` belongs to
/// weight `l` of the pair's first / second sub-block), then 128 bytes of low
/// 4-bit codes laid out as in Q4_K. `w = d*sc*q - dmin*m` with `q` in 0..32.
pub fn dequantize_q5_k(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % 176, 0);
    assert_eq!(out.len(), data.len() / 176 * 256);
    for (blk, o) in data.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let scale_min = |j: usize| -> (u8, u8) {
            if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                (
                    (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                )
            }
        };
        for pair in 0..4 {
            let (sc1, m1) = scale_min(2 * pair);
            let (sc2, m2) = scale_min(2 * pair + 1);
            let (d1, min1) = (d * sc1 as f32, dmin * m1 as f32);
            let (d2, min2) = (d * sc2 as f32, dmin * m2 as f32);
            let q = &qs[pair * 32..pair * 32 + 32];
            let o = &mut o[pair * 64..pair * 64 + 64];
            for l in 0..32 {
                let h1 = ((qh[l] >> (2 * pair)) & 1) << 4;
                let h2 = ((qh[l] >> (2 * pair + 1)) & 1) << 4;
                o[l] = d1 * ((q[l] & 0xF) | h1) as f32 - min1;
                o[l + 32] = d2 * ((q[l] >> 4) | h2) as f32 - min2;
            }
        }
    }
}

/// Dequantise Q6_K (type 14): 210-byte super-blocks of 256 weights.
///
/// Layout: 128 bytes `ql` (low 4 bits), 64 bytes `qh` (high 2 bits), 16 `i8`
/// scales (one per 16 weights), `d` (half). `w = d * scale * (q - 32)`.
pub fn dequantize_q6_k(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % 210, 0);
    assert_eq!(out.len(), data.len() / 210 * 256);
    for (blk, o) in data.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for half in 0..2 {
            let ql = &blk[half * 64..half * 64 + 64];
            let qh = &blk[128 + half * 32..128 + half * 32 + 32];
            let sc = &blk[192 + half * 8..192 + half * 8 + 8];
            let o = &mut o[half * 128..half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack 5 trits (values 0..=2, most significant first) the way
    /// `quantize_row_ptq1_0_ref` does: base-3 number, ceil(q * 256 / 243).
    fn pack5(t: [u8; 5]) -> u8 {
        let q = t.iter().fold(0u16, |a, &x| a * 3 + x as u16);
        (q * 256).div_ceil(243) as u8
    }
    /// 4 trits: shifted up by one trit so the first is the most significant.
    fn pack4(t: [u8; 4]) -> u8 {
        pack5([t[0], t[1], t[2], t[3], 0])
    }

    #[test]
    fn half_roundtrip() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "h={h:#06x} f={f}");
        }
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_f16(65520.0), 0x7c00); // rounds up to inf
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00); // tie -> even
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02); // tie -> even
    }

    #[test]
    fn bf16_roundtrip() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-0.5), 0xbf00);
        // 1 + 2^-8 is exactly half way between two bf16 values -> even
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), 0x3f80);
        assert_eq!(f32_to_bf16(1.0 + 3.0 * 2f32.powi(-8)), 0x3f82);
    }

    #[test]
    fn trit_table_matches_packing() {
        for a in 0..3u8 {
            for b in 0..3u8 {
                for c in 0..3u8 {
                    for d in 0..3u8 {
                        for e in 0..3u8 {
                            let byte = pack5([a, b, c, d, e]);
                            let want = [a, b, c, d, e].map(|x| x as i8 - 1);
                            assert_eq!(TRITS[byte as usize], want);
                        }
                    }
                }
            }
        }
    }

    /// A block computed by hand, byte by byte.
    ///
    /// * `qs[0] = 0xAB` (171): 171*3 = 513 -> trit 2, rem 1; 1*3=3 -> 0, rem 3;
    ///   9 -> 0; 27 -> 0; 81 -> 0. So trits (2,0,0,0,0) -> weights
    ///   (+1,-1,-1,-1,-1) at elements 0, 16, 32, 48, 64.
    /// * every other `qs` byte = 0x80 (128 = ceil(121*256/243), the code of
    ///   (1,1,1,1,1)) -> all zero weights.
    /// * `qs[16] = 0x00` -> (0,0,0,0,0) -> weights -1 at elements 80, 88, 96, 104, 112.
    /// * `qh[0] = 0xFF`: 255 = ceil(242*256/243) -> (2,2,2,2,[2]) -> +1 at 120, 122, 124, 126.
    /// * `qh[1] = 0x56` (86): 86*3=258 -> 1 rem 2; 6 -> 0 rem 6; 18 -> 0 rem 18;
    ///   54 -> 0 -> (1,0,0,0) -> weights (0,-1,-1,-1) at 121, 123, 125, 127.
    /// * `d = 0x3800` = 0.5.
    #[test]
    fn ptq1_0_hand_computed_block() {
        let mut blk = [0x80u8; PTQ1_0_BLOCK_BYTES];
        blk[0] = 0xAB;
        blk[16] = 0x00;
        blk[24] = 0xFF;
        blk[25] = 0x56;
        blk[26] = 0x00;
        blk[27] = 0x38;

        let mut want = [0.0f32; 128];
        want[0] = 0.5;
        for e in [16, 32, 48, 64] {
            want[e] = -0.5;
        }
        for e in [80, 88, 96, 104, 112] {
            want[e] = -0.5;
        }
        for e in [120, 122, 124, 126] {
            want[e] = 0.5;
        }
        for e in [123, 125, 127] {
            want[e] = -0.5;
        }

        let mut got = [9.0f32; 128];
        dequantize_ptq1_0(&blk, &mut got);
        assert_eq!(got, want);
    }

    /// Encode with a straight port of `quantize_row_ptq1_0_ref`'s traversal and
    /// check decode inverts it for a pseudo-random block.
    #[test]
    fn ptq1_0_roundtrip_reference_layout() {
        let mut state = 0x1234_5678u32;
        let mut trits = [0u8; 128];
        for t in trits.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *t = ((state >> 24) % 3) as u8;
        }
        let mut blk = [0u8; PTQ1_0_BLOCK_BYTES];
        // stage c=16 over qs[0..16], then c=8 over qs[16..24]
        let mut x = 0usize; // element cursor
        let mut j = 0usize;
        for c in [32usize, 16, 8] {
            while j + c <= 24 {
                for m in 0..c {
                    let t: [u8; 5] = std::array::from_fn(|n| trits[x + m + n * c]);
                    blk[j + m] = pack5(t);
                }
                x += 5 * c;
                j += c;
            }
        }
        for h in 0..2 {
            let t: [u8; 4] = std::array::from_fn(|m| trits[x + h + m * 2]);
            blk[24 + h] = pack4(t);
        }
        blk[26..28].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());

        let mut got = [0.0f32; 128];
        dequantize_ptq1_0(&blk, &mut got);
        for e in 0..128 {
            assert_eq!(got[e], (trits[e] as f32 - 1.0) * 0.25, "element {e}");
        }
    }

    #[test]
    fn pq2_0_block() {
        let mut blk = [0u8; PQ2_0_BLOCK_BYTES];
        blk[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        blk[2] = 0b11_10_01_00; // elements 0..4 = codes 0,1,2,3
        let mut got = [0.0f32; 128];
        dequantize_pq2_0(&blk, &mut got);
        assert_eq!(&got[..4], &[-2.0, 0.0, 2.0, 4.0]);
        assert!(got[4..].iter().all(|&v| v == -2.0));
    }

    #[test]
    fn q4_k_block() {
        let mut blk = [0u8; 144];
        blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes()); // d
        blk[2..4].copy_from_slice(&f32_to_f16(0.25).to_le_bytes()); // dmin
                                                                    // sub-block 0: scale 3, min 2 (low 6 bits of scales[0], scales[4])
        blk[4] = 3;
        blk[8] = 2;
        // sub-block 5: scale = (scales[9] & 0xF) | (scales[1] >> 6) << 4 = 5 | 1<<4 = 21
        //              min   = (scales[9] >> 4)  | (scales[5] >> 6) << 4 = 7 | 2<<4 = 39
        blk[4 + 9] = 0x75;
        blk[4 + 1] = 0x40;
        blk[4 + 5] = 0x80;
        // codes: element 0 of sub-block 0 = low nibble of qs[0]
        blk[16] = 0x0A;
        // sub-block 5 is the high nibbles of qs[64..96]; element 3 -> qs[67]
        blk[16 + 67] = 0xC0;
        let mut out = [0.0f32; 256];
        dequantize_q4_k(&blk, &mut out);
        assert_eq!(out[0], 0.5 * 3.0 * 10.0 - 0.25 * 2.0);
        assert_eq!(out[1], -0.5); // code 0 -> -dmin*m
        assert_eq!(out[5 * 32 + 3], 0.5 * 21.0 * 12.0 - 0.25 * 39.0);
        assert_eq!(out[5 * 32], -0.25 * 39.0);
        assert_eq!(out[255], 0.0);
    }

    #[test]
    fn q6_k_block() {
        let mut blk = [0u8; 210];
        blk[208..210].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for s in blk[192..208].iter_mut() {
            *s = 1;
        }
        blk[192 + 2] = (-3i8) as u8; // scale of weights 32..48
                                     // weight 0: q = (ql[0] & 0xF) | (qh[0] & 3) << 4 = 5 | 2<<4 = 37 -> 37-32 = 5
        blk[0] = 0x05;
        blk[128] = 0b0000_0010;
        // weight 32+1: q = (ql[33] & 0xF) | ((qh[1] >> 2) & 3) << 4 = 0 | 3<<4 = 48 -> 16
        blk[128 + 1] = 0b0000_1100;
        let mut out = [0.0f32; 256];
        dequantize_q6_k(&blk, &mut out);
        assert_eq!(out[0], 0.5 * 5.0);
        assert_eq!(out[33], 0.5 * -3.0 * 16.0);
        // an all-zero code is q = -32
        assert_eq!(out[2], 0.5 * -32.0);
        assert_eq!(out[32], 0.5 * -3.0 * -32.0);
    }
}
