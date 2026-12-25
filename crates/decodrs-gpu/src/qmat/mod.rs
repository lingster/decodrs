//! GGUF weight matrices for the int8-activation kernels: `Q8_0` and `NVFP4`
//! (the Inkling port), `Q2_0` ([`small`]), the K family (`Q3_K`, `Q4_K`,
//! `Q5_K`, `Q6_K`, `IQ4_XS`) and `Q4_0` / `Q5_0` / `IQ4_NL` ([`kquant`]),
//! the grid formats `IQ3_XXS`, `IQ2_S`, `IQ3_S` ([`iqgrid`]):
//! the on-disk blocks, the device layout the NVIDIA kernels read
//! (`kernels/qmat.ptx`, `kernels/q_mv*.ptx`, `kernels/q_mma*.ptx`), and in
//! [`arith`] the arithmetic every device kernel implements bit for bit.
//!
//! On disk (a row is `cols / block` consecutive blocks, a matrix `rows`
//! consecutive rows, an expert stack `n_mat` consecutive matrices):
//!
//! ```text
//! Q8_0   34 bytes / 32 weights:  d f16 | q[32] i8            w = d * q
//! NVFP4  36 bytes / 64 weights:  s[4] ue4m3 | qs[32]         sub-block j < 4 of 16 weights:
//!                                w = E2M1[nibble] * ue4m3(s[j]), byte qs[8j + i] holds
//!                                weight i (low nibble) and weight i + 8 (high nibble)
//! Q2_0   18 bytes / 64 weights:  d f16 | qs[16]              w = d * (crumb - 1), weight j
//!                                in bits 2(j%4) of qs[j/4]
//! others: ggml's blocks, see [`kquant`] and [`small`]
//! ```
//!
//! # Device layout
//!
//! The matrix is cut into tiles of 32 rows (one row per lane) and groups of
//! 128 columns. A (tile, group) cell holds the bytes of 32 rows x 128
//! columns, reordered so that a warp reads each section with one load per
//! lane of contiguous bytes, lane `l` getting row `tile*32 + l`:
//!
//! ```text
//! Q8_0 cell, 4352 bytes:  plane p < 8 (columns 16p..16p+15 of the group):
//!                             16 bytes per lane, the int8 codes      at  (p*32 + l) * 16
//!                         scales: 4 f16 per lane (blocks 0..3)       at  4096 + l * 8
//! NVFP4 cell, 2304 bytes: plane p < 4 (columns 32p..32p+31: sub-blocks 2p, 2p+1):
//!                             16 bytes per lane, the on-disk qs      at  (p*32 + l) * 16
//!                         scales: 8 ue4m3 bytes per lane            at  2048 + l * 8
//! Q2_0 cell, 1152 bytes:  see [`small`];  K-family cells: see [`kquant`];
//! grid cells: see [`iqgrid`]
//! Q4_0, Q5_0, IQ4_NL:     code-plane cells as the K family's, see [`kquant`]
//! ```
//!
//! Cells are stored `[matrix][tile][group]`, so one warp streams its rows'
//! groups contiguously. Rows past the end of the last tile are zero.

pub mod arith;
mod fmt;
pub mod grids;
pub mod iqgrid;
pub mod kquant;
pub mod small;

pub use fmt::{KCell, QFmt, ALL};

use crate::host::Rng;

/// Columns per group of the device layout (and of the summation order).
pub const GROUP: usize = 128;
/// Rows per tile of the device layout.
pub const TILE: usize = 32;

/// `E2M1` code -> twice its value (`kvalues_mxfp4` in ggml).
pub const FP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Unsigned E4M3 scale byte, times 0.5 (`ggml_ue4m3_to_fp32`): 0 and 0x7F
/// are zero, the top bit is ignored. Every value is exact in f32.
pub fn ue4m3(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 7) as f32;
    let raw = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    raw * 0.5
}

/// `ggml_e8m0_to_fp32_half`: `0.5 * 2^(x - 127)` for MXFP4 (`FP4_VALUES` = 2 * E2M1).
#[inline]
pub fn e8m0_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

/// One on-disk row as integer codes, per-unit scales and per-unit offsets:
/// `w[c] = code[c] * scale[u] + off[u]`, `u = c / fmt.unit()` (`off` is 0
/// except for the formats with mins). Every value is exact in f32 and
/// equals ggml's definition of the weight. NVFP4 codes are twice the E2M1
/// value and its scales carry the 0.5; Q2_0 has one scale per 32 columns
/// (each block's twice).
pub fn decode_row(fmt: QFmt, row: &[u8], codes: &mut [i8], scales: &mut [f32], offs: &mut [f32]) {
    offs.iter_mut().for_each(|o| *o = 0.0);
    match fmt {
        QFmt::Q8_0 => {
            for (b, blk) in row.chunks_exact(34).enumerate() {
                scales[b] = crate::host::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    codes[b * 32 + i] = blk[2 + i] as i8;
                }
            }
        }
        QFmt::Nvfp4 => {
            for (b, blk) in row.chunks_exact(36).enumerate() {
                for s in 0..4 {
                    scales[b * 4 + s] = ue4m3(blk[s]);
                    for i in 0..8 {
                        let q = blk[4 + s * 8 + i];
                        codes[b * 64 + s * 16 + i] = FP4_VALUES[(q & 15) as usize];
                        codes[b * 64 + s * 16 + i + 8] = FP4_VALUES[(q >> 4) as usize];
                    }
                }
            }
        }
        QFmt::Q2_0 => small::decode(fmt, row, codes, scales),
        QFmt::Iq3Xxs | QFmt::Iq2S | QFmt::Iq3S => iqgrid::decode(fmt, row, codes, scales),
        _ => kquant::decode(fmt, row, codes, scales, offs),
    }
}

/// Columns per scale.
pub fn sub(fmt: QFmt) -> usize {
    fmt.unit()
}

/// Dequantise one on-disk row (exact: every weight is an f32).
pub fn dequantize_row(fmt: QFmt, row: &[u8], out: &mut [f32]) {
    let n = out.len();
    let mut codes = vec![0i8; n];
    let mut scales = vec![0f32; n / sub(fmt)];
    let mut offs = vec![0f32; n / sub(fmt)];
    decode_row(fmt, row, &mut codes, &mut scales, &mut offs);
    for (c, o) in out.iter_mut().enumerate() {
        let u = c / sub(fmt);
        // (ggml's `d1 * q - m1`; no offset term otherwise, which keeps -0)
        *o = if fmt.has_min() { codes[c] as f32 * scales[u] + offs[u] } else { codes[c] as f32 * scales[u] };
    }
}

/// Write the Q8_0 cells of row `r` (on-disk Q8_0 bytes) into `out`.
fn q8_write_row(row: &[u8], r: usize, cols: usize, out: &mut [u8]) {
    let (ng, cell) = (cols / GROUP, QFmt::Q8_0.cell_bytes());
    let (t, l) = (r / TILE, r % TILE);
    for g in 0..ng {
        let c = &mut out[(t * ng + g) * cell..][..cell];
        for b in 0..4 {
            let blk = &row[(g * 4 + b) * 34..][..34];
            for h in 0..2 {
                let p = b * 2 + h;
                c[(p * 32 + l) * 16..][..16].copy_from_slice(&blk[2 + h * 16..2 + h * 16 + 16]);
            }
            c[4096 + l * 8 + b * 2..][..2].copy_from_slice(&blk[..2]);
        }
    }
}

/// Write the NVFP4 cells of row `r` into `out`.
fn fp4_write_row(row: &[u8], r: usize, cols: usize, out: &mut [u8]) {
    let (ng, cell) = (cols / GROUP, QFmt::Nvfp4.cell_bytes());
    let (t, l) = (r / TILE, r % TILE);
    for g in 0..ng {
        let c = &mut out[(t * ng + g) * cell..][..cell];
        for b in 0..2 {
            let blk = &row[(g * 2 + b) * 36..][..36];
            for h in 0..2 {
                let p = b * 2 + h;
                c[(p * 32 + l) * 16..][..16].copy_from_slice(&blk[4 + h * 16..4 + h * 16 + 16]);
            }
            c[2048 + l * 8 + b * 4..][..4].copy_from_slice(&blk[..4]);
        }
    }
}

/// Write the device cells of one on-disk matrix (`rows x cols`) into `out`
/// (`device_mat_bytes(rows, cols)` bytes, zeroed by the caller).
fn matrix_to_device(fmt: QFmt, data: &[u8], rows: usize, cols: usize, out: &mut [u8]) {
    let rb = fmt.row_bytes(cols);
    for r in 0..rows {
        let row = &data[r * rb..(r + 1) * rb];
        match fmt {
            QFmt::Q8_0 => q8_write_row(row, r, cols, out),
            QFmt::Nvfp4 => fp4_write_row(row, r, cols, out),
            QFmt::Q2_0 => small::q2_write_row(row, r, cols, out),
            QFmt::Iq3Xxs | QFmt::Iq2S | QFmt::Iq3S => iqgrid::write_row(fmt, row, r, cols, out),
            _ => kquant::write_row(fmt, row, r, cols, out),
        }
    }
}

/// On-disk stack of `n_mat` matrices -> device layout, matrices one after
/// the other (`n_mat * device_mat_bytes`). Matrices in parallel threads.
pub fn to_device(fmt: QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize) -> Vec<u8> {
    assert_eq!(cols % fmt.col_multiple(), 0);
    assert_eq!(data.len(), fmt.mat_bytes(rows, cols, n_mat));
    let dm = fmt.device_mat_bytes(rows, cols);
    let sm = fmt.mat_bytes(rows, cols, 1);
    let mut out = vec![0u8; n_mat * dm];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    if n_mat == 1 {
        // one large matrix (the output head): split by tiles instead
        let nt = rows.div_ceil(TILE);
        let per = nt.div_ceil(threads).max(1);
        let tile_dev = dm / nt;
        std::thread::scope(|s| {
            for (i, chunk) in out.chunks_mut(per * tile_dev).enumerate() {
                let r0 = i * per * TILE;
                let r1 = (r0 + per * TILE).min(rows);
                let rb = fmt.row_bytes(cols);
                let src = &data[r0 * rb..r1 * rb];
                s.spawn(move || matrix_to_device(fmt, src, r1 - r0, cols, chunk));
            }
        });
        return out;
    }
    std::thread::scope(|s| {
        let per = n_mat.div_ceil(threads).max(1);
        for (i, chunk) in out.chunks_mut(per * dm).enumerate() {
            let src = &data[i * per * sm..((i + 1) * per).min(n_mat) * sm];
            s.spawn(move || {
                for (m, o) in chunk.chunks_mut(dm).enumerate() {
                    matrix_to_device(fmt, &src[m * sm..(m + 1) * sm], rows, cols, o);
                }
            });
        }
    });
    out
}

/// A random stack in the on-disk format (tests, benches): every code and
/// sub-scale byte random, the f16 block scales set so that weights stay
/// around 0.01..1 (Q8_0 2^-10..2^-6; NVFP4 scale bytes 1/32..1/2).
pub fn random_matrix(fmt: QFmt, rng: &mut Rng, rows: usize, cols: usize, n_mat: usize) -> Vec<u8> {
    let mut v = vec![0u8; fmt.mat_bytes(rows, cols, n_mat)];
    for blk in v.chunks_exact_mut(fmt.block_bytes()) {
        for b in blk.iter_mut() {
            *b = rng.next_u64() as u8;
        }
        let mut f16 = |lo: f32, span: f32| crate::host::f32_to_f16(lo + span * rng.uniform()).to_le_bytes();
        match fmt {
            QFmt::Q8_0 => blk[..2].copy_from_slice(&f16(0.001, 0.01)),
            QFmt::Nvfp4 => {
                for s in blk[..4].iter_mut() {
                    *s = ((3 + (rng.next_u64() % 4) as u8) << 3) | (rng.next_u64() % 8) as u8;
                }
            }
            QFmt::Q2_0 => blk[..2].copy_from_slice(&f16(0.01, 0.1)),
            QFmt::Q4_0 | QFmt::Q5_0 | QFmt::Iq4Nl => blk[..2].copy_from_slice(&f16(0.001, 0.01)),
            QFmt::Mxfp4 => blk[0] = 118 + (rng.next_u64() % 6) as u8,
            QFmt::Q2K => {
                blk[80..82].copy_from_slice(&f16(0.0005, 0.002));
                blk[82..84].copy_from_slice(&f16(0.0005, 0.002));
            }
            QFmt::Q3K => blk[108..110].copy_from_slice(&f16(0.001, 0.01)),
            QFmt::Q4K | QFmt::Q5K => {
                blk[..2].copy_from_slice(&f16(0.0005, 0.002));
                blk[2..4].copy_from_slice(&f16(0.0005, 0.002));
            }
            QFmt::Q6K => blk[208..210].copy_from_slice(&f16(0.0001, 0.0005)),
            QFmt::Iq4Xs => blk[..2].copy_from_slice(&f16(0.0001, 0.0005)),
            QFmt::Iq3Xxs | QFmt::Iq2S | QFmt::Iq3S => blk[..2].copy_from_slice(&f16(0.0005, 0.002)),
        }
    }
    v
}

#[cfg(test)]
mod tests;
