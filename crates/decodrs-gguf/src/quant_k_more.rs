//! Dequantisers of the 256-weight super-block formats not in [`crate::quant`]:
//! Q3_K (ggml type 11), Q5_K (13) and IQ4_XS (23). Transcribed from upstream
//! llama.cpp `ggml/src/ggml-quants.c` (`dequantize_row_*`).

use crate::iq_tables::KVALUES_IQ4NL;
use crate::quant::f16_to_f32;

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn check(data: &[u8], out: &[f32], bytes: usize) {
    assert_eq!(data.len() % bytes, 0, "partial block");
    assert_eq!(out.len(), data.len() / bytes * 256, "output length");
}

/// The 16 signed 6-bit scales of a Q3_K block, unpacked from 12 bytes as
/// ggml does with `kmask1 = 0x03030303`, `kmask2 = 0x0f0f0f0f`.
fn q3_k_scales(s: &[u8]) -> [i8; 16] {
    let w = |i: usize| u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
    let (a0, a1, tmp) = (w(0), w(1), w(2));
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let aux = [
        (a0 & k2) | ((tmp & k1) << 4),
        (a1 & k2) | (((tmp >> 2) & k1) << 4),
        ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
        ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
    ];
    let mut out = [0i8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (aux[i / 4] >> (8 * (i % 4))) as u8 as i8;
    }
    out
}

/// Q2_K: 84 bytes = `scales[16]` (low 4b scale, high 4b min), `qs[64]` (2-bit codes), `d` (f16), `dmin` (f16).
/// `w = d * (scales[u] & 0xF) * q - dmin * (scales[u] >> 4)`.
pub fn dequantize_q2_k(data: &[u8], out: &mut [f32]) {
    check(data, out, 84);
    for (b, o) in data.chunks_exact(84).zip(out.chunks_exact_mut(256)) {
        let scales = &b[0..16];
        let d = half(b, 80);
        let dmin = half(b, 82);
        let mut y = 0;
        let mut is = 0;
        for n in 0..2 {
            let q = &b[16 + 32 * n..48 + 32 * n];
            for j in 0..4 {
                let shift = 2 * j;
                for half16 in 0..2 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0xF) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for l in 16 * half16..16 * half16 + 16 {
                        let v = ((q[l] >> shift) & 3) as f32;
                        o[y] = dl * v - ml;
                        y += 1;
                    }
                }
            }
        }
    }
}

/// Q3_K: 110 bytes = `hmask[32]`, `qs[64]` (2-bit lows), `scales[12]`, `d`.
/// `w = d * (scale - 32) * (q2 - (hbit ? 0 : 4))`.
pub fn dequantize_q3_k(data: &[u8], out: &mut [f32]) {
    check(data, out, 110);
    for (b, o) in data.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
        let hm = &b[0..32];
        let d_all = half(b, 108);
        let sc = q3_k_scales(&b[96..108]);
        let mut y = 0;
        let mut is = 0;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &b[32 + 32 * n..64 + 32 * n];
            for j in 0..4 {
                let shift = 2 * j;
                for half16 in 0..2 {
                    let dl = d_all * (sc[is] as i32 - 32) as f32;
                    is += 1;
                    for l in 16 * half16..16 * half16 + 16 {
                        let lo = ((q[l] >> shift) & 3) as i32;
                        let sub = if hm[l] & m != 0 { 0 } else { 4 };
                        o[y] = dl * (lo - sub) as f32;
                        y += 1;
                    }
                }
                m <<= 1;
            }
        }
    }
}

/// The (scale, min) pair `j` of the 12-byte 6-bit table shared by Q4_K and
/// Q5_K (`get_scale_min_k4`).
pub fn scale_min_k4(j: usize, s: &[u8]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}

/// Q5_K: 176 bytes = `d`, `dmin`, `scales[12]`, `qh[32]`, `qs[128]`.
/// `w = d * sc * (q4 + 16 * hbit) - dmin * m`.
pub fn dequantize_q5_k(data: &[u8], out: &mut [f32]) {
    check(data, out, 176);
    for (b, o) in data.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
        let (d, min) = (half(b, 0), half(b, 2));
        let scales = &b[4..16];
        let qh = &b[16..48];
        for chunk in 0..4 {
            let ql = &b[48 + 32 * chunk..80 + 32 * chunk];
            let (u1, u2) = (1u8 << (2 * chunk), 2u8 << (2 * chunk));
            let (sc1, m1) = scale_min_k4(2 * chunk, scales);
            let (sc2, m2) = scale_min_k4(2 * chunk + 1, scales);
            let (d1, mn1) = (d * sc1 as f32, min * m1 as f32);
            let (d2, mn2) = (d * sc2 as f32, min * m2 as f32);
            let o = &mut o[64 * chunk..64 * chunk + 64];
            for l in 0..32 {
                let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                o[l] = d1 * ((ql[l] & 0xF) + h1) as f32 - mn1;
                o[l + 32] = d2 * ((ql[l] >> 4) + h2) as f32 - mn2;
            }
        }
    }
}

/// IQ4_XS: 136 bytes = `d`, u16 `scales_h`, `scales_l[4]`, `qs[128]`; eight
/// sub-blocks of 32 with a 6-bit scale `ls`, `w = d * (ls - 32) * kvalues[q]`.
pub fn dequantize_iq4_xs(data: &[u8], out: &mut [f32]) {
    check(data, out, 136);
    for (b, o) in data.chunks_exact(136).zip(out.chunks_exact_mut(256)) {
        let d = half(b, 0);
        let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
        let sl = &b[4..8];
        for ib in 0..8 {
            let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as u32 | (((sh >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let qs = &b[8 + 16 * ib..24 + 16 * ib];
            let o = &mut o[32 * ib..32 * ib + 32];
            for j in 0..16 {
                o[j] = dl * KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32;
                o[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    #[test]
    fn q3_k_scale_unpack_and_values() {
        let mut b = vec![0u8; 110];
        // scale 0: low nibble 0x1 of byte 0, high bits 0b10 from byte 8 -> 0x21 = 33
        b[96] = 0x01;
        b[96 + 8] = 0b10;
        assert_eq!(q3_k_scales(&b[96..108])[0], 33);
        b[108..110].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[32] = 3; // element 0 low bits = 3, hmask clear -> 3 - 4 = -1
        b[0] = 0; // no high bit
        let mut o = [0f32; 256];
        dequantize_q3_k(&b, &mut o);
        assert_eq!(o[0], 1.0 * (33 - 32) as f32 * -1.0);
        b[0] = 1; // high bit set for element 0 -> 3
        dequantize_q3_k(&b, &mut o);
        assert_eq!(o[0], 3.0);
    }

    #[test]
    fn iq4_xs_scale() {
        let mut b = vec![0u8; 136];
        b[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        // sub-block 1: ls = 0x3 | (0b10 << 4) = 35 -> dl = 0.5 * 3
        b[4] = 0x30;
        b[2] = 0b1000;
        b[8 + 16] = 0x0F; // element 32 -> kvalues[15] = 113
        let mut o = [0f32; 256];
        dequantize_iq4_xs(&b, &mut o);
        assert_eq!(o[32], 1.5 * 113.0);
    }
}
