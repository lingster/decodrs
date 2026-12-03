//! The one-scale-per-block formats besides `Q8_0` / `NVFP4`: `Q2_0` (64
//! weights, codes -1..2, its own device cell) and `Q4_0`, `Q5_0`, `IQ4_NL`
//! (32 weights, converted exactly to `Q8_0` for the device).
//!
//! # Q2_0 device cell (32 rows x 128 columns, 1152 bytes)
//!
//! ```text
//! plane p < 2 (block p: columns 64p..64p+63): 16 bytes per lane at (p*32 + l)*16;
//!     word k = columns 16k..16k+15 of the block, crumb j (bits 2j..2j+1) holds
//!     column 8*(j & 1) + 4*(j >> 3) + ((j & 7) >> 1), the stored 2-bit code c
//!     (weight = (c - 1) * d)
//! scales: 2 f16 per lane (blocks 0, 1) at 1024 + l*4
//! ```
//!
//! The crumb order lets a kernel decode a word with `prmt`: the nibbles of
//! `w & 0x33333333` select columns 0-3 (low half) and 4-7 (high half), those
//! of `(w >> 2) & 0x33333333` columns 8-11 and 12-15, from the table
//! `0x020100FF` (codes 0..3 -> -1..2).

use super::kquant::IQ4_VALUES;
use super::{QFmt, GROUP, TILE};
use crate::host::f16_to_f32;

/// Column (within its 16-column word) of crumb `j` of a Q2_0 device word.
pub fn q2_crumb_col(j: usize) -> usize {
    8 * (j & 1) + 4 * (j >> 3) + ((j & 7) >> 1)
}

/// The signed codes of one on-disk block of a small format.
fn block_codes(fmt: QFmt, b: &[u8], out: &mut [i8]) {
    match fmt {
        QFmt::Q2_0 => {
            for (j, o) in out.iter_mut().enumerate().take(64) {
                *o = ((b[2 + j / 4] >> (2 * (j % 4))) & 3) as i8 - 1;
            }
        }
        QFmt::Q4_0 | QFmt::Iq4Nl => {
            for j in 0..16 {
                let (lo, hi) = (b[2 + j] & 0xF, b[2 + j] >> 4);
                (out[j], out[j + 16]) = if fmt == QFmt::Q4_0 { (lo as i8 - 8, hi as i8 - 8) } else { (IQ4_VALUES[lo as usize], IQ4_VALUES[hi as usize]) };
            }
        }
        QFmt::Q5_0 => {
            let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
            for j in 0..16 {
                let h0 = (((qh >> j) << 4) & 0x10) as u8;
                let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                out[j] = ((b[6 + j] & 0xF) | h0) as i8 - 16;
                out[j + 16] = ((b[6 + j] >> 4) | h1) as i8 - 16;
            }
        }
        _ => unreachable!("not a small format: {fmt:?}"),
    }
}

/// Codes and per-32-column scales of one on-disk row (Q2_0: each block's
/// scale twice).
pub fn decode(fmt: QFmt, row: &[u8], codes: &mut [i8], scales: &mut [f32]) {
    let (bb, n) = (fmt.block_bytes(), fmt.block());
    for (i, b) in row.chunks_exact(bb).enumerate() {
        block_codes(fmt, b, &mut codes[i * n..(i + 1) * n]);
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for s in 0..n / 32 {
            scales[i * n / 32 + s] = d;
        }
    }
}

/// A row of Q4_0 / Q5_0 / IQ4_NL as the same values in Q8_0 blocks.
pub fn to_q8_0(fmt: QFmt, row: &[u8]) -> Vec<u8> {
    let nb = row.len() / fmt.block_bytes();
    let mut out = vec![0u8; nb * 34];
    let mut codes = [0i8; 32];
    for (b, o) in row.chunks_exact(fmt.block_bytes()).zip(out.chunks_exact_mut(34)) {
        block_codes(fmt, b, &mut codes);
        o[..2].copy_from_slice(&b[..2]);
        for (d, c) in o[2..].iter_mut().zip(codes) {
            *d = c as u8;
        }
    }
    out
}

/// Write row `r`'s Q2_0 cells (all groups) into the matrix image `out`.
pub fn q2_write_row(row: &[u8], r: usize, cols: usize, out: &mut [u8]) {
    let (ng, cell) = (cols / GROUP, QFmt::Q2_0.cell_bytes());
    let (t, l) = (r / TILE, r % TILE);
    for g in 0..ng {
        let c = &mut out[(t * ng + g) * cell..][..cell];
        for p in 0..2 {
            let b = &row[(g * 2 + p) * 18..][..18];
            let code = |col: usize| (b[2 + col / 4] >> (2 * (col % 4))) & 3;
            for k in 0..4 {
                let mut w = 0u32;
                for j in 0..16 {
                    w |= (code(16 * k + q2_crumb_col(j)) as u32) << (2 * j);
                }
                c[(p * 32 + l) * 16 + 4 * k..][..4].copy_from_slice(&w.to_le_bytes());
            }
            c[1024 + l * 4 + 2 * p..][..2].copy_from_slice(&b[..2]);
        }
    }
}
