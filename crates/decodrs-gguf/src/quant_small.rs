//! Dequantisers of the small-block formats (blocks of 32 or 64 weights with
//! one f16 scale): Q2_0 (ggml type 42), Q4_0 (2), Q5_0 (6) and IQ4_NL (20).
//! Transcribed from upstream llama.cpp `ggml/src/ggml-quants.c`
//! (`dequantize_row_*`); the reference lookup tables are in [`crate::iq_tables`].

use crate::iq_tables::KVALUES_IQ4NL;
use crate::quant::f16_to_f32;

/// Q2_0: 64 weights, `d` (f16) + 16 bytes of 2-bit codes, element `j` in bits
/// `2*(j%4)` of byte `j/4`; `w = (code - 1) * d` (codes -1, 0, +1, +2).
pub const Q2_0_BLOCK: usize = 64;
pub const Q2_0_BYTES: usize = 18;

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn check(data: &[u8], out: &[f32], blk: usize, bytes: usize) {
    assert_eq!(data.len() % bytes, 0, "partial block");
    assert_eq!(out.len(), data.len() / bytes * blk, "output length");
}

pub fn dequantize_q2_0(data: &[u8], out: &mut [f32]) {
    check(data, out, Q2_0_BLOCK, Q2_0_BYTES);
    for (b, o) in data.chunks_exact(Q2_0_BYTES).zip(out.chunks_exact_mut(Q2_0_BLOCK)) {
        let d = half(b, 0);
        for (j, o) in o.iter_mut().enumerate() {
            let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 3;
            *o = (q as i32 - 1) as f32 * d;
        }
    }
}

/// Q4_0: 32 weights, `d` + 16 bytes; low nibbles are elements 0..16, high
/// nibbles 16..32; `w = (q - 8) * d`.
pub fn dequantize_q4_0(data: &[u8], out: &mut [f32]) {
    check(data, out, 32, 18);
    for (b, o) in data.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = half(b, 0);
        for j in 0..16 {
            o[j] = ((b[2 + j] & 0xF) as i32 - 8) as f32 * d;
            o[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
        }
    }
}

/// Q5_0: 32 weights, `d` + u32 `qh` (fifth bits) + 16 bytes of nibbles;
/// `w = (q5 - 16) * d`.
pub fn dequantize_q5_0(data: &[u8], out: &mut [f32]) {
    check(data, out, 32, 22);
    for (b, o) in data.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
        let d = half(b, 0);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let qs = &b[6..22];
        for j in 0..16 {
            let h0 = (((qh >> j) << 4) & 0x10) as u8;
            let h1 = ((qh >> (j + 12)) & 0x10) as u8;
            o[j] = (((qs[j] & 0xF) | h0) as i32 - 16) as f32 * d;
            o[j + 16] = (((qs[j] >> 4) | h1) as i32 - 16) as f32 * d;
        }
    }
}

/// IQ4_NL: 32 weights, `d` + 16 bytes of nibbles indexing the non-linear
/// table `kvalues_iq4nl`; nibble layout as Q4_0.
pub fn dequantize_iq4_nl(data: &[u8], out: &mut [f32]) {
    check(data, out, 32, 18);
    for (b, o) in data.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = half(b, 0);
        for j in 0..16 {
            o[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xF) as usize] as f32;
            o[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
        }
    }
}

/// `ggml_e8m0_to_fp32_half`: `0.5 * 2^(x - 127)` matching `kvalues_mxfp4` (2 * E2M1).
#[inline]
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

/// `kvalues_mxfp4`: twice E2M1 values.
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// MXFP4: 32 weights, 1 byte E8M0 exponent `e` + 16 bytes of E2M1 nibbles (nibble layout as Q4_0).
pub fn dequantize_mxfp4(data: &[u8], out: &mut [f32]) {
    check(data, out, 32, 17);
    for (b, o) in data.chunks_exact(17).zip(out.chunks_exact_mut(32)) {
        let d = e8m0_to_fp32_half(b[0]);
        for j in 0..16 {
            o[j] = d * KVALUES_MXFP4[(b[1 + j] & 0xF) as usize] as f32;
            o[j + 16] = d * KVALUES_MXFP4[(b[1 + j] >> 4) as usize] as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    fn block(d: f32, body: &[u8]) -> Vec<u8> {
        let mut b = f32_to_f16(d).to_le_bytes().to_vec();
        b.extend_from_slice(body);
        b
    }

    #[test]
    fn q2_0_codes() {
        // byte 0 = codes 0,1,2,3 for elements 0..4
        let mut body = [0u8; 16];
        body[0] = 0b11_10_01_00;
        let b = block(0.5, &body);
        let mut o = [0f32; 64];
        dequantize_q2_0(&b, &mut o);
        assert_eq!(&o[..5], &[-0.5, 0.0, 0.5, 1.0, -0.5]);
    }

    #[test]
    fn q4_0_and_iq4_nl_nibbles() {
        let mut body = [0x88u8; 16];
        body[3] = 0x2F; // element 3 = 15, element 19 = 2
        let b = block(2.0, &body);
        let mut o = [0f32; 32];
        dequantize_q4_0(&b, &mut o);
        assert_eq!((o[0], o[3], o[19]), (0.0, 14.0, -12.0));
        dequantize_iq4_nl(&b, &mut o);
        assert_eq!((o[3], o[19], o[0]), (2.0 * 113.0, 2.0 * -83.0, 2.0 * 1.0));
    }

    #[test]
    fn q5_0_high_bits() {
        let mut body = vec![0u8; 20];
        // fifth bit of element 1 (bit 1) and of element 17 (bit 17)
        body[..4].copy_from_slice(&((1u32 << 1) | (1u32 << 17)).to_le_bytes());
        body[4 + 1] = 0x31; // element 1 low = 1, element 17 low = 3
        let b = block(1.0, &body);
        let mut o = [0f32; 32];
        dequantize_q5_0(&b, &mut o);
        assert_eq!((o[0], o[1], o[17], o[16]), (-16.0, 1.0, 3.0, -16.0));
    }
}
