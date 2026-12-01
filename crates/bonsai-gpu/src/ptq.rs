//! The fork-private PTQ1_0 ternary format (ggml type 143), per
//! `ggml-common.h` / `ggml-quants.c` of the reference fork.
//!
//! One block = 128 weights = 28 bytes:
//!
//! ```text
//! qs[24]  base-3 packed trits, 5 per byte
//! qh[2]   base-3 packed trits, 4 per byte
//! d       f16 scale (little endian)
//! ```
//!
//! Byte `b` holds trits `t_n = ((b * 3^n mod 256) * 3) >> 8`, `n = 0..5`
//! (weight = `(t_n - 1) * d`). Element order inside a block:
//!
//! * `qs[m]`,      `m < 16`: trit `n` is element `16*n + m`      (0..80)
//! * `qs[16 + m]`, `m < 8`:  trit `n` is element `80 + 8*n + m`  (80..120)
//! * `qh[h]`,      `h < 2`:  trit `n < 4` is element `120 + 2*n + h`

/// Weights per block.
pub const QK: usize = 128;
/// Bytes per block.
pub const BLOCK_BYTES: usize = 28;

/// The 5 trits (0, 1, 2) encoded by one byte, exactly as the reference
/// dequantiser extracts them (valid for every byte value, canonical or not).
pub fn byte_trits(b: u8) -> [u8; 5] {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let mut t = [0u8; 5];
    for n in 0..5 {
        let q = b.wrapping_mul(POW3[n]);
        t[n] = ((q as u16 * 3) >> 8) as u8;
    }
    t
}

/// For data byte `m` (0..24 = qs, 24..26 = qh) the block-local element index
/// of each of its trits (`usize::MAX` for the unused 5th trit of qh bytes).
pub fn byte_elements(m: usize) -> [usize; 5] {
    let mut e = [usize::MAX; 5];
    for (n, slot) in e.iter_mut().enumerate() {
        if m < 16 {
            *slot = 16 * n + m;
        } else if m < 24 {
            *slot = 80 + 8 * n + (m - 16);
        } else if n < 4 {
            *slot = 120 + 2 * n + (m - 24);
        }
    }
    e
}

/// Bytes of a `rows x cols` matrix.
pub fn mat_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / QK) * BLOCK_BYTES
}

/// Reference quantiser (`quantize_row_ptq1_0_ref`): `x.len() % 128 == 0`.
/// Each block gets `d = max|x|` and trits `round(x/d) + 1`.
pub fn quantize_row(x: &[f32], out: &mut Vec<u8>) {
    assert_eq!(x.len() % QK, 0);
    for blk in x.chunks_exact(QK) {
        let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let tr = |v: f32| -> u32 { ((v * id).round() as i32 + 1) as u32 };
        let mut bytes = [0u8; BLOCK_BYTES];
        for (m, byte) in bytes.iter_mut().enumerate().take(24) {
            let el = byte_elements(m);
            let mut q = 0u32;
            for e in el {
                q = q * 3 + tr(blk[e]);
            }
            *byte = ((q * 256 + 242) / 243) as u8;
        }
        for h in 0..2 {
            let el = byte_elements(24 + h);
            let mut q = 0u32;
            for e in el.iter().take(4) {
                q = q * 3 + tr(blk[*e]);
            }
            q *= 3;
            bytes[24 + h] = ((q * 256 + 242) / 243) as u8;
        }
        let dh = crate::host::f32_to_f16(d);
        bytes[26] = dh as u8;
        bytes[27] = (dh >> 8) as u8;
        out.extend_from_slice(&bytes);
    }
}

/// Quantise a row-major `rows x cols` f32 matrix to on-disk PTQ1_0 bytes.
pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(w.len(), rows * cols);
    let mut out = Vec::with_capacity(mat_bytes(rows, cols));
    for r in 0..rows {
        quantize_row(&w[r * cols..(r + 1) * cols], &mut out);
    }
    out
}

/// Reference dequantiser (`dequantize_row_ptq1_0`) for one row of blocks.
pub fn dequantize_row(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % BLOCK_BYTES, 0);
    assert_eq!(out.len(), data.len() / BLOCK_BYTES * QK);
    for (blk, o) in data.chunks_exact(BLOCK_BYTES).zip(out.chunks_exact_mut(QK)) {
        let d = crate::host::f16_to_f32(blk[26] as u16 | (blk[27] as u16) << 8);
        for m in 0..26 {
            let t = byte_trits(blk[m]);
            let el = byte_elements(m);
            for n in 0..5 {
                if el[n] != usize::MAX {
                    o[el[n]] = (t[n] as f32 - 1.0) * d;
                }
            }
        }
    }
}

/// Random matrix in genuine PTQ1_0 format: random trits with roughly the
/// given fraction of zeros and random positive f16 scales, produced by
/// running the reference quantiser on `trit * d` (so every byte is
/// canonical, as in real files). Returns on-disk bytes.
pub fn random_matrix(rng: &mut crate::host::Rng, rows: usize, cols: usize, zero_frac: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(mat_bytes(rows, cols));
    let mut row = vec![0f32; cols];
    for _ in 0..rows {
        for blk in row.chunks_exact_mut(QK) {
            let d = crate::host::f16_to_f32(crate::host::f32_to_f16(0.01 + 0.05 * rng.uniform()));
            for v in blk.iter_mut() {
                let u = rng.uniform();
                *v = if u < zero_frac {
                    0.0
                } else if rng.next_u64() & 1 == 0 {
                    d
                } else {
                    -d
                };
            }
            // make sure max|x| == d so the quantiser recovers the scale
            blk[0] = d;
        }
        quantize_row(&row, &mut out);
    }
    out
}

/// Reorder whole blocks from on-disk row-major `[row][kblock]` to
/// block-major `[kblock][row]`. Same bytes, same size; see `nv::PtqLayout`.
pub fn to_block_major(data: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let bpr = cols / QK;
    assert_eq!(data.len(), rows * bpr * BLOCK_BYTES);
    let mut out = vec![0u8; data.len()];
    // cache-friendlier for huge matrices: iterate destination-sequentially
    // over k in strips so both sides stay within a few pages per strip
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(bpr.max(1));
    let chunk = bpr.div_ceil(nthreads.max(1)).max(1);
    std::thread::scope(|s| {
        for (ci, dst) in out.chunks_mut(chunk * rows * BLOCK_BYTES).enumerate() {
            s.spawn(move || {
                let k0 = ci * chunk;
                for (kk, col) in dst.chunks_exact_mut(rows * BLOCK_BYTES).enumerate() {
                    let k = k0 + kk;
                    for r in 0..rows {
                        let src = (r * bpr + k) * BLOCK_BYTES;
                        col[r * BLOCK_BYTES..(r + 1) * BLOCK_BYTES].copy_from_slice(&data[src..src + BLOCK_BYTES]);
                    }
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Rng;

    #[test]
    fn quant_dequant_roundtrip_ternary() {
        let mut rng = Rng(1);
        let rows = 3;
        let cols = 256;
        let q = random_matrix(&mut rng, rows, cols, 0.3);
        assert_eq!(q.len(), mat_bytes(rows, cols));
        let mut w = vec![0f32; rows * cols];
        for r in 0..rows {
            dequantize_row(&q[r * 56..(r + 1) * 56], &mut w[r * cols..(r + 1) * cols]);
        }
        // already-ternary data must be reproduced exactly by quantise
        let q2 = quantize(&w, rows, cols);
        assert_eq!(q, q2);
        // and every weight is in {-d, 0, d}
        for blk in w.chunks_exact(QK) {
            let d = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
            for v in blk {
                assert!(*v == 0.0 || v.abs() == d);
            }
        }
    }

    #[test]
    fn element_map_is_a_permutation() {
        let mut seen = [false; QK];
        for m in 0..26 {
            for e in byte_elements(m) {
                if e != usize::MAX {
                    assert!(!seen[e]);
                    seen[e] = true;
                }
            }
        }
        assert!(seen.iter().all(|s| *s));
    }

    #[test]
    fn canonical_bytes_decode_to_base3_digits() {
        for v in 0u32..243 {
            let b = ((v * 256 + 242) / 243) as u8;
            let t = byte_trits(b);
            let digits = [v / 81, (v / 27) % 3, (v / 9) % 3, (v / 3) % 3, v % 3];
            for n in 0..5 {
                assert_eq!(t[n] as u32, digits[n]);
            }
        }
    }

    #[test]
    fn block_major_reorders_whole_blocks() {
        let mut rng = Rng(3);
        let (rows, cols) = (5, 384);
        let q = random_matrix(&mut rng, rows, cols, 0.3);
        let b = to_block_major(&q, rows, cols);
        for r in 0..rows {
            for k in 0..3 {
                assert_eq!(&q[(r * 3 + k) * 28..(r * 3 + k + 1) * 28], &b[(k * rows + r) * 28..(k * rows + r + 1) * 28]);
            }
        }
    }
}

/// Fast random matrix for benchmarks: uniformly random canonical trit bytes
/// and random f16 scales written directly (no f32 detour). On-disk order.
pub fn random_matrix_fast(rng: &mut crate::host::Rng, rows: usize, cols: usize) -> Vec<u8> {
    let n = mat_bytes(rows, cols);
    let mut out = vec![0u8; n];
    let canon: Vec<u8> = (0u32..243).map(|v| ((v * 256 + 242) / 243) as u8).collect();
    let canon_h: Vec<u8> = (0u32..81).map(|v| ((v * 3 * 256 + 242) / 243) as u8).collect();
    for blk in out.chunks_exact_mut(BLOCK_BYTES) {
        let mut r = rng.next_u64();
        for (i, b) in blk.iter_mut().enumerate().take(24) {
            if i % 8 == 0 {
                r = rng.next_u64();
            }
            *b = canon[((r & 0xff) as usize * 243) >> 8];
            r >>= 8;
        }
        let r = rng.next_u64();
        blk[24] = canon_h[((r & 0xff) as usize * 81) >> 8];
        blk[25] = canon_h[(((r >> 8) & 0xff) as usize * 81) >> 8];
        let d = crate::host::f32_to_f16(0.01 + 0.05 * ((r >> 40) as f32 / (1u64 << 24) as f32));
        blk[26] = d as u8;
        blk[27] = (d >> 8) as u8;
    }
    out
}
