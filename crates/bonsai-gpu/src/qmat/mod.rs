//! GGUF `Q8_0` (ggml type 8) and `NVFP4` (ggml type 40) weight matrices:
//! the on-disk blocks, the device layout the NVIDIA kernels read
//! (`kernels/qmat.ptx`, `kernels/q_mv.ptx`, `kernels/q_mma.ptx`), and in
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
//! ```
//!
//! # Device layout
//!
//! The matrix is cut into tiles of 32 rows (one row per lane) and groups of
//! 128 columns. A (tile, group) cell holds the same bytes as on disk, at
//! the same size, reordered so that a warp reads it with 16-byte loads of
//! 512 contiguous bytes, lane `l` getting row `tile*32 + l`:
//!
//! ```text
//! Q8_0 cell, 4352 bytes:  plane p < 8 (columns 16p..16p+15 of the group):
//!                             16 bytes per lane, the int8 codes      at  (p*32 + l) * 16
//!                         scales: 4 f16 per lane (blocks 0..3)       at  4096 + l * 8
//! NVFP4 cell, 2304 bytes: plane p < 4 (columns 32p..32p+31: sub-blocks 2p, 2p+1):
//!                             16 bytes per lane, the on-disk qs      at  (p*32 + l) * 16
//!                         scales: 8 ue4m3 bytes per lane            at  2048 + l * 8
//! ```
//!
//! Cells are stored `[matrix][tile][group]`, so one warp streams its rows'
//! groups contiguously. Rows past the end of the last tile are zero.

pub mod arith;

use crate::host::Rng;

/// Columns per group of the device layout (and of the summation order).
pub const GROUP: usize = 128;
/// Rows per tile of the device layout.
pub const TILE: usize = 32;

/// Weight format of a [`crate::QMat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QFmt {
    /// ggml type 8
    Q8_0,
    /// ggml type 40
    Nvfp4,
}

impl QFmt {
    /// Weights per on-disk block.
    pub fn block(self) -> usize {
        match self {
            QFmt::Q8_0 => 32,
            QFmt::Nvfp4 => 64,
        }
    }
    /// Bytes per on-disk block.
    pub fn block_bytes(self) -> usize {
        match self {
            QFmt::Q8_0 => 34,
            QFmt::Nvfp4 => 36,
        }
    }
    /// Bytes of one device cell (32 rows x 128 columns).
    pub fn cell_bytes(self) -> usize {
        TILE * GROUP / self.block() * self.block_bytes()
    }
    /// On-disk bytes of one row of `cols` weights.
    pub fn row_bytes(self, cols: usize) -> usize {
        cols / self.block() * self.block_bytes()
    }
    /// On-disk bytes of `n_mat` matrices of `rows x cols`.
    pub fn mat_bytes(self, rows: usize, cols: usize, n_mat: usize) -> usize {
        n_mat * rows * self.row_bytes(cols)
    }
    /// Device bytes of one matrix (rows rounded up to whole tiles).
    pub fn device_mat_bytes(self, rows: usize, cols: usize) -> usize {
        rows.div_ceil(TILE) * (cols / GROUP) * self.cell_bytes()
    }
}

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

/// One on-disk row as integer codes and per-code-group scales:
/// `w[c] = code[c] * scale[c / sub]` with `sub` = 32 (Q8_0) or 16 (NVFP4).
/// NVFP4 codes are twice the E2M1 value and its scales carry the 0.5.
pub fn decode_row(fmt: QFmt, row: &[u8], codes: &mut [i8], scales: &mut [f32]) {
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
    }
}

/// Columns per scale.
pub fn sub(fmt: QFmt) -> usize {
    match fmt {
        QFmt::Q8_0 => 32,
        QFmt::Nvfp4 => 16,
    }
}

/// Dequantise one on-disk row (exact: every weight is an f32).
pub fn dequantize_row(fmt: QFmt, row: &[u8], out: &mut [f32]) {
    let n = out.len();
    let mut codes = vec![0i8; n];
    let mut scales = vec![0f32; n / sub(fmt)];
    decode_row(fmt, row, &mut codes, &mut scales);
    for (c, o) in out.iter_mut().enumerate() {
        *o = codes[c] as f32 * scales[c / sub(fmt)];
    }
}

/// Write the device cells of one on-disk matrix (`rows x cols`) into `out`
/// (`device_mat_bytes(rows, cols)` bytes, zeroed by the caller).
fn matrix_to_device(fmt: QFmt, data: &[u8], rows: usize, cols: usize, out: &mut [u8]) {
    let (ng, cell, rb) = (cols / GROUP, fmt.cell_bytes(), fmt.row_bytes(cols));
    for r in 0..rows {
        let row = &data[r * rb..(r + 1) * rb];
        let (t, l) = (r / TILE, r % TILE);
        for g in 0..ng {
            let c = &mut out[(t * ng + g) * cell..][..cell];
            match fmt {
                QFmt::Q8_0 => {
                    for b in 0..4 {
                        let blk = &row[(g * 4 + b) * 34..][..34];
                        for h in 0..2 {
                            let p = b * 2 + h;
                            c[(p * 32 + l) * 16..][..16].copy_from_slice(&blk[2 + h * 16..2 + h * 16 + 16]);
                        }
                        c[4096 + l * 8 + b * 2..][..2].copy_from_slice(&blk[..2]);
                    }
                }
                QFmt::Nvfp4 => {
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
        }
    }
}

/// On-disk stack of `n_mat` matrices -> device layout, matrices one after
/// the other (`n_mat * device_mat_bytes`). Matrices in parallel threads.
pub fn to_device(fmt: QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize) -> Vec<u8> {
    assert_eq!(cols % GROUP, 0);
    assert_eq!(data.len(), fmt.mat_bytes(rows, cols, n_mat));
    let dm = fmt.device_mat_bytes(rows, cols);
    let sm = fmt.mat_bytes(rows, cols, 1);
    let mut out = vec![0u8; n_mat * dm];
    if n_mat == 1 {
        // one large matrix (the output head): split by tiles instead
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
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
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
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

/// A random stack in the on-disk format (tests, benches): Q8_0 scales
/// 2^-10..2^-6, every code; NVFP4 scale bytes around 2^-6 (exponent 0..3
/// below 1/2: values 1/32..1/2 after the 0.5) and every nibble.
pub fn random_matrix(fmt: QFmt, rng: &mut Rng, rows: usize, cols: usize, n_mat: usize) -> Vec<u8> {
    let mut v = vec![0u8; fmt.mat_bytes(rows, cols, n_mat)];
    for blk in v.chunks_exact_mut(fmt.block_bytes()) {
        for b in blk.iter_mut() {
            *b = rng.next_u64() as u8;
        }
        match fmt {
            QFmt::Q8_0 => {
                let d = crate::host::f32_to_f16(0.001 + 0.01 * rng.uniform());
                blk[..2].copy_from_slice(&d.to_le_bytes());
            }
            QFmt::Nvfp4 => {
                for s in blk[..4].iter_mut() {
                    *s = ((3 + (rng.next_u64() % 4) as u8) << 3) | (rng.next_u64() % 8) as u8;
                }
            }
        }
    }
    v
}

#[cfg(test)]
mod tests;
