//! `Q2_0`: 64 weights, one f16 scale, codes -1..2, its own device cell.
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

use super::{QFmt, GROUP, TILE};
use crate::host::f16_to_f32;

/// Column (within its 16-column word) of crumb `j` of a Q2_0 device word.
pub fn q2_crumb_col(j: usize) -> usize {
    8 * (j & 1) + 4 * (j >> 3) + ((j & 7) >> 1)
}

/// Codes and per-32-column scales of one on-disk Q2_0 row (each block's
/// scale twice).
pub fn decode(fmt: QFmt, row: &[u8], codes: &mut [i8], scales: &mut [f32]) {
    assert_eq!(fmt, QFmt::Q2_0);
    for (i, b) in row.chunks_exact(18).enumerate() {
        for j in 0..64 {
            codes[i * 64 + j] = ((b[2 + j / 4] >> (2 * (j % 4))) & 3) as i8 - 1;
        }
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        scales[2 * i] = d;
        scales[2 * i + 1] = d;
    }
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
