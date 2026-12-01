//! GGUF `Q6_K` (ggml type 14) as the MTP draft head stores its matrices,
//! and the device layout the NVIDIA mat-vec kernel reads (`kernels/q6.ptx`).
//!
//! On disk one block = 256 weights = 210 bytes:
//!
//! ```text
//! ql[128]     low 4 bits of each 6-bit code
//! qh[64]      high 2 bits
//! scales[16]  i8, one per 16 weights
//! d           f16
//! ```
//!
//! `weight = d * scale * (code - 32)`. Every weight is exactly an f32
//! (11 x 7 x 6 significant bits).

use crate::host::f16_to_f32;

/// Weights per block.
pub const QK: usize = 256;
/// On-disk bytes per block.
pub const BLOCK_BYTES: usize = 210;
/// u32 planes of one (block, 32-row chunk) cell of the device layout.
pub const PLANES: usize = 53;

/// Bytes of a `rows x cols` matrix on disk.
pub fn mat_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / QK) * BLOCK_BYTES
}

/// Bytes of a `rows x cols` matrix in the device layout.
pub fn device_bytes(rows: usize, cols: usize) -> usize {
    (cols / QK) * rows.div_ceil(32) * PLANES * 32 * 4
}

/// One on-disk block: the 256 signed codes (`code - 32`), the 16 group
/// scales and the block scale.
pub fn decode_block(blk: &[u8], q: &mut [i8; QK]) -> ([i8; 16], f32) {
    debug_assert_eq!(blk.len(), BLOCK_BYTES);
    for half in 0..2 {
        let ql = &blk[half * 64..half * 64 + 64];
        let qh = &blk[128 + half * 32..128 + half * 32 + 32];
        let o = &mut q[half * 128..half * 128 + 128];
        for l in 0..32 {
            o[l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
            o[l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            o[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            o[l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
        }
    }
    let mut sc = [0i8; 16];
    for (s, b) in sc.iter_mut().zip(&blk[192..208]) {
        *s = *b as i8;
    }
    (sc, f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])))
}

/// Dequantise on-disk blocks to f32 (`out.len() == blocks * 256`).
pub fn dequantize(data: &[u8], out: &mut [f32]) {
    assert_eq!(data.len() % BLOCK_BYTES, 0);
    assert_eq!(out.len(), data.len() / BLOCK_BYTES * QK);
    let mut q = [0i8; QK];
    for (blk, o) in data.chunks_exact(BLOCK_BYTES).zip(out.chunks_exact_mut(QK)) {
        let (sc, d) = decode_block(blk, &mut q);
        for (i, o) in o.iter_mut().enumerate() {
            *o = d * sc[i / 16] as f32 * q[i] as f32;
        }
    }
}

/// The 53 plane words of one on-disk block (see `kernels/q6.ptx`).
pub fn pack_block(blk: &[u8], out: &mut [u32; PLANES]) {
    let mut q = [0i8; QK];
    let (sc, d) = decode_block(blk, &mut q);
    for qt in 0..4 {
        for g in 0..4 {
            let w = &q[qt * 64 + g * 16..][..16];
            let last = (w[15] as u32) & 63;
            for wi in 0..3 {
                let mut word = 0u32;
                for e in 0..5 {
                    word |= ((w[wi * 5 + e] as u32) & 63) << (6 * e);
                }
                word |= ((last >> (4 - 2 * wi)) & 3) << 30;
                out[13 * qt + 3 * g + wi] = word;
            }
        }
        let s = &sc[qt * 4..qt * 4 + 4];
        out[13 * qt + 12] = u32::from_le_bytes([s[0] as u8, s[1] as u8, s[2] as u8, s[3] as u8]);
    }
    out[52] = d.to_bits();
}

/// On-disk row-major matrix -> device layout `[block][row chunk][plane][lane]`.
/// Rows past the end of the last chunk are zero weights.
pub fn to_device(data: &[u8], rows: usize, cols: usize) -> Vec<u32> {
    assert_eq!(cols % QK, 0);
    assert_eq!(data.len(), mat_bytes(rows, cols));
    let nb = cols / QK;
    let nrc = rows.div_ceil(32);
    let mut out = vec![0u32; nb * nrc * PLANES * 32];
    let cell = PLANES * 32;
    // one thread per stripe of blocks; plain std threads (this crate has no dependencies)
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(nb).max(1);
    let per = nb.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, chunk) in out.chunks_mut(per * nrc * cell).enumerate() {
            s.spawn(move || {
                let mut planes = [0u32; PLANES];
                for (bi, blk_cells) in chunk.chunks_mut(nrc * cell).enumerate() {
                    let b = ti * per + bi;
                    for r in 0..rows {
                        let src = &data[(r * nb + b) * BLOCK_BYTES..][..BLOCK_BYTES];
                        pack_block(src, &mut planes);
                        let c = &mut blk_cells[(r / 32) * cell..][..cell];
                        for (j, p) in planes.iter().enumerate() {
                            c[j * 32 + r % 32] = *p;
                        }
                    }
                }
            });
        }
    });
    out
}

/// A random matrix in the on-disk format (tests, benches).
pub fn random_matrix(rng: &mut crate::host::Rng, rows: usize, cols: usize) -> Vec<u8> {
    let n = mat_bytes(rows, cols);
    let mut v = vec![0u8; n];
    for blk in v.chunks_exact_mut(BLOCK_BYTES) {
        for b in blk[..208].iter_mut() {
            *b = rng.next_u64() as u8;
        }
        // scale in a sane range: d = 2^-10 .. 2^-6
        let d = crate::host::f32_to_f16(0.001 + 0.01 * rng.uniform());
        blk[208..210].copy_from_slice(&d.to_le_bytes());
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unpack the device planes the way the kernel does.
    fn unpack(p: &[u32; PLANES]) -> [f32; QK] {
        let mut w = [0f32; QK];
        let d = f32::from_bits(p[52]);
        for qt in 0..4 {
            for g in 0..4 {
                let words = &p[13 * qt + 3 * g..][..3];
                let sc = (p[13 * qt + 12] >> (8 * g)) as u8 as i8;
                let fs = sc as f32 * d;
                let sext = |v: u32| ((v << 26) as i32) >> 26;
                for wi in 0..3 {
                    for e in 0..5 {
                        w[qt * 64 + g * 16 + wi * 5 + e] = fs * sext(words[wi] >> (6 * e)) as f32;
                    }
                }
                let last = (((words[0] as i32) >> 30) << 4) | (((words[1] >> 30) << 2) | (words[2] >> 30)) as i32;
                w[qt * 64 + g * 16 + 15] = fs * last as f32;
            }
        }
        w
    }

    #[test]
    fn device_planes_hold_the_on_disk_weights_exactly() {
        let mut rng = crate::host::Rng(3);
        let data = random_matrix(&mut rng, 4, 512);
        for blk in data.chunks_exact(BLOCK_BYTES) {
            let mut want = [0f32; QK];
            dequantize(blk, &mut want);
            let mut planes = [0u32; PLANES];
            pack_block(blk, &mut planes);
            let got = unpack(&planes);
            for i in 0..QK {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "weight {i}");
            }
        }
    }

    #[test]
    fn every_code_value_round_trips() {
        // all 64 codes in every position class (5 per word, the split one)
        let mut blk = [0u8; BLOCK_BYTES];
        for code in 0..64u8 {
            for i in 0..QK {
                let c = (code as usize + i) % 64;
                let (half, r) = (i / 128, i % 128);
                let (l, j) = (r % 32, r / 32);
                let (qli, hi) = (half * 64 + l + if j % 2 == 1 { 32 } else { 0 }, j >= 2);
                if hi {
                    blk[qli] = (blk[qli] & 0x0F) | (((c & 15) as u8) << 4);
                } else {
                    blk[qli] = (blk[qli] & 0xF0) | (c & 15) as u8;
                }
                let qhi = 128 + half * 32 + l;
                blk[qhi] = (blk[qhi] & !(3 << (2 * j))) | (((c >> 4) as u8) << (2 * j));
            }
            for (g, s) in blk[192..208].iter_mut().enumerate() {
                *s = (g as i32 * 17 - 100) as i8 as u8;
            }
            blk[208..210].copy_from_slice(&crate::host::f32_to_f16(0.0123).to_le_bytes());
            let mut q = [0i8; QK];
            decode_block(&blk, &mut q);
            for (i, v) in q.iter().enumerate() {
                assert_eq!(*v as i32, ((code as usize + i) % 64) as i32 - 32);
            }
            let mut want = [0f32; QK];
            dequantize(&blk, &mut want);
            let mut planes = [0u32; PLANES];
            pack_block(&blk, &mut planes);
            assert_eq!(unpack(&planes).map(f32::to_bits), want.map(f32::to_bits));
        }
    }

    #[test]
    fn device_layout_is_block_major_by_row_chunk() {
        let mut rng = crate::host::Rng(9);
        let (rows, cols) = (70usize, 768usize);
        let data = random_matrix(&mut rng, rows, cols);
        let dev = to_device(&data, rows, cols);
        assert_eq!(dev.len() * 4, device_bytes(rows, cols));
        let (nb, nrc) = (cols / QK, rows.div_ceil(32));
        for (r, b) in [(0usize, 0usize), (31, 2), (32, 1), (69, 2)] {
            let mut planes = [0u32; PLANES];
            pack_block(&data[(r * nb + b) * BLOCK_BYTES..][..BLOCK_BYTES], &mut planes);
            for (j, p) in planes.iter().enumerate() {
                assert_eq!(dev[((b * nrc + r / 32) * PLANES + j) * 32 + r % 32], *p);
            }
        }
        // padding rows are zero
        assert_eq!(dev[((nrc - 1) * PLANES + 52) * 32 + 31], 0);
    }
}
