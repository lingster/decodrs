//! Dequantisers of the grid ("i-quant") formats used by the coder build:
//! IQ2_S (ggml type 22), IQ3_XXS (18) and IQ3_S (21). Transcribed from
//! upstream llama.cpp `ggml/src/ggml-quants.c`; the grids are generated into
//! [`crate::iq_tables`] by `tools/gen_iq_tables.py`.

use crate::iq_tables::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
use crate::quant::f16_to_f32;

pub const IQ2_S_BYTES: usize = 82;
pub const IQ3_XXS_BYTES: usize = 98;
pub const IQ3_S_BYTES: usize = 110;

fn check(data: &[u8], out: &[f32], bytes: usize) {
    assert_eq!(data.len() % bytes, 0, "partial block");
    assert_eq!(out.len(), data.len() / bytes * 256, "output length");
}

fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Byte `j` of a u64 grid entry (little endian, as ggml reads it through a `uint8_t *`).
fn g64(v: u64, j: usize) -> f32 {
    ((v >> (8 * j)) & 0xFF) as f32
}

fn g32(v: u32, j: usize) -> f32 {
    ((v >> (8 * j)) & 0xFF) as f32
}

/// IQ2_S: `d`, `qs[64]` (32 grid indices low bytes, then 32 sign bytes),
/// `qh[8]` (2 high index bits per group of 8), `scales[8]` (two 4-bit scales
/// per 32 weights). `w = d * (0.5 + s) * 0.25 * grid * sign`.
pub fn dequantize_iq2_s(data: &[u8], out: &mut [f32]) {
    check(data, out, IQ2_S_BYTES);
    for (b, o) in data.chunks_exact(IQ2_S_BYTES).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qs_all = &b[2..66];
        let qh = &b[66..74];
        let scales = &b[74..82];
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25,
                d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let qs = qs_all[4 * ib32 + l] as usize;
                let signs = qs_all[32 + 4 * ib32 + l];
                let hi = ((qh[ib32] as usize) << (8 - 2 * l)) & 0x300;
                let grid = IQ2S_GRID[qs | hi];
                let dl = db[l / 2];
                let o = &mut o[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                for (j, o) in o.iter_mut().enumerate() {
                    *o = dl * g64(grid, j) * sign(signs, j);
                }
            }
        }
    }
}

/// IQ3_XXS: `d`, `qs[64]` grid indices, then 8 u32 of `scale(4) | 4 x 7-bit
/// sign codes`. `w = d * (0.5 + s) * 0.5 * grid * sign`.
pub fn dequantize_iq3_xxs(data: &[u8], out: &mut [f32]) {
    check(data, out, IQ3_XXS_BYTES);
    for (b, o) in data.chunks_exact(IQ3_XXS_BYTES).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..66];
        let ss = &b[66..98];
        for ib32 in 0..8 {
            let aux = u32::from_le_bytes([ss[4 * ib32], ss[4 * ib32 + 1], ss[4 * ib32 + 2], ss[4 * ib32 + 3]]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize];
                let o = &mut o[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                for j in 0..4 {
                    o[j] = db * g32(g1, j) * sign(signs, j);
                    o[j + 4] = db * g32(g2, j) * sign(signs, j + 4);
                }
            }
        }
    }
}

/// IQ3_S: `d`, `qs[64]` index low bytes, `qh[8]` ninth index bits,
/// `signs[32]`, `scales[4]` (two 4-bit scales per 64 weights).
/// `w = d * (1 + 2 s) * grid * sign`.
pub fn dequantize_iq3_s(data: &[u8], out: &mut [f32]) {
    check(data, out, IQ3_S_BYTES);
    for (b, o) in data.chunks_exact(IQ3_S_BYTES).zip(out.chunks_exact_mut(256)) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let qs = &b[2..66];
        let qh = &b[66..74];
        let signs = &b[74..106];
        let scales = &b[106..110];
        // 8 groups of 32 weights; group `ib32` uses qh[ib32], qs[8*ib32..], signs[4*ib32..]
        for ib32 in 0..8 {
            let s = scales[ib32 / 2];
            let nib = if ib32 % 2 == 0 { s & 0xF } else { s >> 4 };
            let db = d * (1 + 2 * nib as i32) as f32;
            let h = qh[ib32] as usize;
            for l in 0..4 {
                let i1 = qs[8 * ib32 + 2 * l] as usize | ((h << (8 - 2 * l)) & 256);
                let i2 = qs[8 * ib32 + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256);
                let (g1, g2) = (IQ3S_GRID[i1], IQ3S_GRID[i2]);
                let sg = signs[4 * ib32 + l];
                let o = &mut o[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8];
                for j in 0..4 {
                    o[j] = db * g32(g1, j) * sign(sg, j);
                    o[j + 4] = db * g32(g2, j) * sign(sg, j + 4);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16;

    #[test]
    fn iq3_xxs_first_group() {
        let mut b = vec![0u8; IQ3_XXS_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        b[2] = 1; // grid entry 1 = 0x04040414 -> bytes 0x14, 4, 4, 4
        // scale nibble 1 -> db = 1.5 * 0.5; sign code 1 -> ksigns[1] = 129: elements 0 and 7 negative
        b[66..70].copy_from_slice(&((1u32 << 28) | 1).to_le_bytes());
        let mut o = [0f32; 256];
        dequantize_iq3_xxs(&b, &mut o);
        let db = 0.75;
        assert_eq!(&o[..8], &[-db * 20.0, db * 4.0, db * 4.0, db * 4.0, db * 4.0, db * 4.0, db * 4.0, -db * 4.0]);
    }

    #[test]
    fn iq3_s_high_bit_and_scale() {
        let mut b = vec![0u8; IQ3_S_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        // group 1 (elements 32..64): scale high nibble 2 -> db = 5; first index 0 | 256 via qh[1] bit 0
        b[106] = 0x20;
        b[66 + 1] = 1;
        let mut o = [0f32; 256];
        dequantize_iq3_s(&b, &mut o);
        let g = IQ3S_GRID[256];
        assert_eq!(o[32], 5.0 * (g & 0xFF) as f32);
        assert_eq!(o[0], 1.0 * (IQ3S_GRID[0] & 0xFF) as f32);
    }

    #[test]
    fn iq2_s_index_and_signs() {
        let mut b = vec![0u8; IQ2_S_BYTES];
        b[0..2].copy_from_slice(&f32_to_f16(4.0).to_le_bytes());
        b[2] = 5; // group 0, index 5 | (qh bits 0..1 = 0b11) << 8 = 0x305
        b[66] = 0b11;
        b[2 + 32] = 0b10; // element 1 negative
        b[74] = 0x01; // db0 = 4 * 1.5 * 0.25 = 1.5
        let mut o = [0f32; 256];
        dequantize_iq2_s(&b, &mut o);
        let g = IQ2S_GRID[0x305];
        assert_eq!(o[0], 1.5 * (g & 0xFF) as f32);
        assert_eq!(o[1], -1.5 * ((g >> 8) & 0xFF) as f32);
    }
}
