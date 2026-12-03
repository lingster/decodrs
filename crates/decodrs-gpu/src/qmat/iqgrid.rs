//! The grid formats of the coder build (`IQ3_XXS`, `IQ2_S`, `IQ3_S`; 256
//! weights per super-block): each group of 4 or 8 weights is an index into
//! one of ggml's grids ([`super::grids`]) of unsigned magnitudes, with one
//! sign bit per weight, and a 4-bit scale per unit. Decoding gives int8
//! codes (`±grid byte`) and an exact f32 unit scale:
//!
//! ```text
//! IQ3_XXS (98 bytes):  d | qs[64] grid indices (4 weights) | aux[8] u32 per 32 weights:
//!                      4 x 7-bit sign indices (8th sign = parity) | scale s (bits 28..31)
//!                      scale = d * (0.5 + s) * 0.5, unit 32
//! IQ2_S   (82 bytes):  d | qs[32] index low bytes (8 weights) | signs[32] | qh[8] (2 index
//!                      bits per 8 weights) | scales[8] (a nibble per 16 weights)
//!                      scale = d * (0.5 + s) * 0.25, unit 16
//! IQ3_S  (110 bytes):  d | qs[64] index low bytes (4 weights) | qh[8] (1 index bit per 4) |
//!                      signs[32] | scales[4] (a nibble per 32 weights)
//!                      scale = d * (1 + 2 s), unit 32
//! ```
//! Every scale is exact in f32 and `code * scale` is ggml's weight bit for
//! bit (its `dl * grid[j] * ±1`).
//!
//! # Device cell (32 rows x 128 columns; lane = row, sections per lane)
//!
//! The group's own on-disk bytes, regrouped into 16-byte planes (lane
//! stride 16), then an 8-byte meta section (lane stride 8, IQ2_S and IQ3_S)
//! and the 4-byte d section (`d` f16, lane stride 4):
//!
//! ```text
//! IQ3_XXS: plane 0, 1: qs (byte n = columns 4n..4n+3) | plane 2: aux of units 0..3 | d
//! IQ2_S:   plane 0: qs low bytes (byte k = columns 8k..8k+7) | plane 1: signs (byte k)
//!          | meta: qh of units 0..3, scales of units 0..3 (two nibbles each) | d
//! IQ3_S:   plane 0, 1: qs low bytes (byte n = columns 4n..) | plane 2: signs (byte k =
//!          columns 8k..8k+7) | meta: qh of units 0..3, scale nibbles of units 0..3, 0, 0 | d
//! ```

use super::grids::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID};
use super::{QFmt, GROUP, TILE};
use crate::host::f16_to_f32;

/// Sections of a grid cell: planes of 16 bytes, an 8-byte meta section or
/// not, then the 4-byte d section.
pub fn sections(fmt: QFmt) -> (usize, bool) {
    match fmt {
        QFmt::Iq3Xxs => (3, false),
        QFmt::Iq2S => (2, true),
        QFmt::Iq3S => (3, true),
        _ => unreachable!("not a grid format: {fmt:?}"),
    }
}

/// Bytes of a grid cell.
pub fn cell_bytes(fmt: QFmt) -> usize {
    let (p, meta) = sections(fmt);
    TILE * (16 * p + if meta { 8 } else { 0 } + 4)
}

/// ggml's `ksigns_iq2xs`: 7 sign bits plus their parity as the 8th.
pub fn ksigns(i: u32) -> u8 {
    (i | ((i.count_ones() & 1) << 7)) as u8
}

fn put(codes: &mut [i8], c0: usize, grid: u64, n: usize, signs: u32) {
    for j in 0..n {
        let g = (grid >> (8 * j)) as u8 as i8;
        codes[c0 + j] = if (signs >> j) & 1 == 1 { -g } else { g };
    }
}

/// Codes and per-unit scales of one on-disk row.
pub fn decode(fmt: QFmt, row: &[u8], codes: &mut [i8], scales: &mut [f32]) {
    for (s, b) in row.chunks_exact(fmt.block_bytes()).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let (c, us) = (s * 256, s * 256 / fmt.unit());
        match fmt {
            QFmt::Iq3Xxs => {
                let (qs, sas) = (&b[2..66], &b[66..98]);
                for u in 0..8 {
                    let aux = u32::from_le_bytes([sas[4 * u], sas[4 * u + 1], sas[4 * u + 2], sas[4 * u + 3]]);
                    scales[us + u] = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let sg = ksigns((aux >> (7 * l)) & 127) as u32;
                        put(codes, c + 32 * u + 8 * l, IQ3XXS_GRID[qs[8 * u + 2 * l] as usize] as u64, 4, sg);
                        put(codes, c + 32 * u + 8 * l + 4, IQ3XXS_GRID[qs[8 * u + 2 * l + 1] as usize] as u64, 4, sg >> 4);
                    }
                }
            }
            QFmt::Iq2S => {
                let (qs, sg, qh, sc) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
                for u in 0..8 {
                    scales[us + 2 * u] = d * (0.5 + (sc[u] & 0xF) as f32) * 0.25;
                    scales[us + 2 * u + 1] = d * (0.5 + (sc[u] >> 4) as f32) * 0.25;
                    for l in 0..4 {
                        let idx = qs[4 * u + l] as usize | ((qh[u] as usize >> (2 * l)) & 3) << 8;
                        put(codes, c + 32 * u + 8 * l, IQ2S_GRID[idx], 8, sg[4 * u + l] as u32);
                    }
                }
            }
            QFmt::Iq3S => {
                let (qs, qh, sg, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                for u in 0..8 {
                    scales[us + u] = d * (1 + 2 * ((sc[u / 2] >> (4 * (u % 2))) & 0xF) as i32) as f32;
                    for l in 0..4 {
                        let i1 = qs[8 * u + 2 * l] as usize | ((qh[u] as usize >> (2 * l)) & 1) << 8;
                        let i2 = qs[8 * u + 2 * l + 1] as usize | ((qh[u] as usize >> (2 * l + 1)) & 1) << 8;
                        put(codes, c + 32 * u + 8 * l, IQ3S_GRID[i1] as u64, 4, sg[4 * u + l] as u32);
                        put(codes, c + 32 * u + 8 * l + 4, IQ3S_GRID[i2] as u64, 4, sg[4 * u + l] as u32 >> 4);
                    }
                }
            }
            _ => unreachable!("not a grid format: {fmt:?}"),
        }
    }
}

/// Write row `r`'s cells (all groups) into the matrix image `out`.
pub fn write_row(fmt: QFmt, row: &[u8], r: usize, cols: usize, out: &mut [u8]) {
    let (ng, cell) = (cols / GROUP, fmt.cell_bytes());
    let (np, meta) = sections(fmt);
    let (t, l) = (r / TILE, r % TILE);
    let meta_off = np * 16 * TILE;
    let d_off = meta_off + if meta { 8 * TILE } else { 0 };
    for g in 0..ng {
        let c = &mut out[(t * ng + g) * cell..][..cell];
        let b = &row[(g / 2) * fmt.block_bytes()..][..fmt.block_bytes()];
        let h = g % 2; // which half of the super-block
        let mut plane = |p: usize, bytes: &[u8]| c[(p * 32 + l) * 16..][..16].copy_from_slice(bytes);
        match fmt {
            QFmt::Iq3Xxs => {
                plane(0, &b[2 + 32 * h..2 + 32 * h + 16]);
                plane(1, &b[2 + 32 * h + 16..2 + 32 * h + 32]);
                plane(2, &b[66 + 16 * h..66 + 16 * h + 16]);
            }
            QFmt::Iq2S => {
                plane(0, &b[2 + 16 * h..2 + 16 * h + 16]);
                plane(1, &b[34 + 16 * h..34 + 16 * h + 16]);
                c[meta_off + l * 8..][..4].copy_from_slice(&b[66 + 4 * h..66 + 4 * h + 4]);
                c[meta_off + l * 8 + 4..][..4].copy_from_slice(&b[74 + 4 * h..74 + 4 * h + 4]);
            }
            QFmt::Iq3S => {
                plane(0, &b[2 + 32 * h..2 + 32 * h + 16]);
                plane(1, &b[2 + 32 * h + 16..2 + 32 * h + 32]);
                plane(2, &b[74 + 16 * h..74 + 16 * h + 16]);
                c[meta_off + l * 8..][..4].copy_from_slice(&b[66 + 4 * h..66 + 4 * h + 4]);
                c[meta_off + l * 8 + 4..][..2].copy_from_slice(&b[106 + 2 * h..106 + 2 * h + 2]);
            }
            _ => unreachable!("not a grid format: {fmt:?}"),
        }
        c[d_off + l * 4..][..2].copy_from_slice(&b[..2]);
    }
}
