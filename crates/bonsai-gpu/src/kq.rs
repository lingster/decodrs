//! GGUF K-quant matrices (`Q4_K`, `Q5_K`, `Q6_K`; ggml types 12, 13, 14):
//! block layouts, the scalar dequantisers that define them here, and the
//! device layout the NVIDIA kernels read (`kernels/kq.ptx`, `kq_mma.ptx`).
//!
//! Layouts are those of `ggml/src/ggml-common.h` (`block_q4_K`, `block_q5_K`,
//! `block_q6_K`) and the arithmetic that of `dequantize_row_q*_K` in
//! `ggml/src/ggml-quants.c`. One block is 256 weights of one matrix row.
//!
//! ```text
//! Q4_K, 144 bytes                Q5_K, 176 bytes                Q6_K, 210 bytes
//!   0  d      f16                  0  d      f16                  0  ql[128]   low 4 bits
//!   2  dmin   f16                  2  dmin   f16                128  qh[64]    high 2 bits
//!   4  scales[12]                  4  scales[12]                192  scales[16] i8
//!  16  qs[128]  4-bit codes       16  qh[32]   high bits        208  d         f16
//!                                 48  qs[128]  low 4 bits
//! ```
//!
//! Q4_K / Q5_K: 8 sub-blocks of 32 weights, each with a 6-bit scale `sc` and a
//! 6-bit minimum `m` packed in `scales` (see [`scale_min`]);
//! `w = (d*sc)*q - (dmin*m)`. Weight `e` of the block (`p = e/64`,
//! `h = (e/32)%2`, `l = e%32`) has its low 4 bits in nibble `h` of
//! `qs[32p + l]` and, for Q5_K, bit 4 in bit `2p + h` of `qh[l]`.
//!
//! Q6_K: 16 groups of 16 weights with an `i8` scale each;
//! `w = (d*sc)*(q - 32)`. Weight `e` (`hf = e/128`, `v = (e/32)%4`,
//! `l = e%32`) has its low 4 bits in nibble `v/2` of `ql[64hf + 32(v%2) + l]`
//! and its high 2 bits at bit `2v` of `qh[32hf + l]`.
//!
//! # Device layout
//!
//! The on-disk block is cut into little-endian u32 words (36, 44, or 53 with
//! the last one zero-padded: Q6_K grows by 2 bytes in 210, the other two
//! formats keep exactly their on-disk size). The matrix is cut into
//! 256-column blocks `b` and 32-row chunks `rc` (one warp); the device copy
//! is `[b][rc][word][lane]`, lane `l` holding the word of row `32*rc + l`.
//! Nothing is re-encoded: it is a transposition of whole words, so that a
//! warp with one row per lane reads one coalesced 128-byte line per word.
//! Rows past the end of the last chunk are zero words (zero weights).
//!
//! The byte at on-disk offset `o` of block `b` of row `r` is therefore at
//! `((b*nrc + r/32) * words + o/4) * 128 + (r%32) * 4 + o%4`
//! ([`device_byte_offset`]); the embedding gather and the tensor-core kernel
//! address single bytes that way, so one upload serves the mat-vec, the
//! batch kernel and the gather (a tied output head costs nothing extra).

use crate::host::f16_to_f32;

/// Weights per block (`QK_K`).
pub const QK: usize = 256;

/// A K-quant weight format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KqFormat {
    /// ggml type 12, 4.5 bits per weight.
    Q4K,
    /// ggml type 13, 5.5 bits per weight.
    Q5K,
    /// ggml type 14, 6.5625 bits per weight.
    Q6K,
}

impl KqFormat {
    pub const ALL: [KqFormat; 3] = [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Q6K];

    /// From a GGUF tensor type id.
    pub fn from_ggml(t: u32) -> Option<KqFormat> {
        match t {
            12 => Some(KqFormat::Q4K),
            13 => Some(KqFormat::Q5K),
            14 => Some(KqFormat::Q6K),
            _ => None,
        }
    }
    /// The GGUF tensor type id.
    pub fn ggml_type(self) -> u32 {
        match self {
            KqFormat::Q4K => 12,
            KqFormat::Q5K => 13,
            KqFormat::Q6K => 14,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            KqFormat::Q4K => "Q4_K",
            KqFormat::Q5K => "Q5_K",
            KqFormat::Q6K => "Q6_K",
        }
    }
    /// On-disk bytes per 256-weight block.
    pub fn block_bytes(self) -> usize {
        match self {
            KqFormat::Q4K => 144,
            KqFormat::Q5K => 176,
            KqFormat::Q6K => 210,
        }
    }
    /// u32 words per block in the device layout.
    pub fn words(self) -> usize {
        self.block_bytes().div_ceil(4)
    }
    /// The digit the kernels are named by (`kq4_*`, `kq5_*`, `kq6_*`).
    pub fn digit(self) -> u32 {
        match self {
            KqFormat::Q4K => 4,
            KqFormat::Q5K => 5,
            KqFormat::Q6K => 6,
        }
    }
}

/// Bytes of a `rows x cols` matrix on disk.
pub fn mat_bytes(fmt: KqFormat, rows: usize, cols: usize) -> usize {
    rows * (cols / QK) * fmt.block_bytes()
}

/// Bytes of a `rows x cols` matrix in the device layout.
pub fn device_bytes(fmt: KqFormat, rows: usize, cols: usize) -> usize {
    (cols / QK) * rows.div_ceil(32) * fmt.words() * 128
}

/// Byte offset in the device layout of on-disk byte `o` of block `b` of row
/// `r` (`nrc = ceil(rows / 32)`).
pub fn device_byte_offset(fmt: KqFormat, nrc: usize, r: usize, b: usize, o: usize) -> usize {
    ((b * nrc + r / 32) * fmt.words() + o / 4) * 128 + (r % 32) * 4 + o % 4
}

/// The 6-bit `(scale, min)` of sub-block `j` (`get_scale_min_k4`), `scales`
/// being the 12 bytes at offset 4 of a Q4_K / Q5_K block.
#[inline]
pub fn scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4), (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4))
    }
}

fn half(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

/// Dequantise one on-disk block to its 256 weights.
pub fn dequantize_block(fmt: KqFormat, blk: &[u8], o: &mut [f32]) {
    debug_assert_eq!(blk.len(), fmt.block_bytes());
    debug_assert_eq!(o.len(), QK);
    match fmt {
        KqFormat::Q4K | KqFormat::Q5K => {
            let (d, dmin) = (half(&blk[0..2]), half(&blk[2..4]));
            let scales = &blk[4..16];
            let (qh, qs) = if fmt == KqFormat::Q5K { (Some(&blk[16..48]), &blk[48..176]) } else { (None, &blk[16..144]) };
            for e in 0..QK {
                let (p, h, l) = (e / 64, (e / 32) % 2, e % 32);
                let (sc, m) = scale_min(scales, 2 * p + h);
                let mut q = (qs[32 * p + l] >> (4 * h)) & 0xF;
                if let Some(qh) = qh {
                    q |= ((qh[l] >> (2 * p + h)) & 1) << 4;
                }
                o[e] = (d * sc as f32) * q as f32 - dmin * m as f32;
            }
        }
        KqFormat::Q6K => {
            let d = half(&blk[208..210]);
            for e in 0..QK {
                let (hf, v, l) = (e / 128, (e / 32) % 4, e % 32);
                let lo = (blk[64 * hf + 32 * (v % 2) + l] >> (4 * (v / 2))) & 0xF;
                let hi = (blk[128 + 32 * hf + l] >> (2 * v)) & 3;
                let q = (lo | (hi << 4)) as i32 - 32;
                let sc = blk[192 + e / 16] as i8;
                o[e] = (d * sc as f32) * q as f32;
            }
        }
    }
}

/// Dequantise on-disk blocks to f32 (`out.len() == blocks * 256`).
pub fn dequantize(fmt: KqFormat, data: &[u8], out: &mut [f32]) {
    let bb = fmt.block_bytes();
    assert_eq!(data.len() % bb, 0);
    assert_eq!(out.len(), data.len() / bb * QK);
    for (blk, o) in data.chunks_exact(bb).zip(out.chunks_exact_mut(QK)) {
        dequantize_block(fmt, blk, o);
    }
}

/// On-disk row-major matrix -> device layout `[block][row chunk][word][lane]`.
pub fn to_device(fmt: KqFormat, data: &[u8], rows: usize, cols: usize) -> Vec<u32> {
    assert_eq!(cols % QK, 0);
    assert_eq!(data.len(), mat_bytes(fmt, rows, cols));
    let (bb, p) = (fmt.block_bytes(), fmt.words());
    let nb = cols / QK;
    let nrc = rows.div_ceil(32);
    let cell = p * 32;
    let mut out = vec![0u32; nb * nrc * cell];
    // one thread per stripe of blocks; plain std threads (this crate has no dependencies)
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(nb).max(1);
    let per = nb.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, chunk) in out.chunks_mut(per * nrc * cell).enumerate() {
            s.spawn(move || {
                let full = bb / 4;
                for (bi, blk_cells) in chunk.chunks_mut(nrc * cell).enumerate() {
                    let b = ti * per + bi;
                    for r in 0..rows {
                        let src = &data[(r * nb + b) * bb..][..bb];
                        let c = &mut blk_cells[(r / 32) * cell..][..cell];
                        let lane = r % 32;
                        for j in 0..full {
                            c[j * 32 + lane] = u32::from_le_bytes([src[4 * j], src[4 * j + 1], src[4 * j + 2], src[4 * j + 3]]);
                        }
                        if full < p {
                            let mut w = [0u8; 4];
                            w[..bb - 4 * full].copy_from_slice(&src[4 * full..]);
                            c[full * 32 + lane] = u32::from_le_bytes(w);
                        }
                    }
                }
            });
        }
    });
    out
}

/// A random matrix in the on-disk format (tests, benches): every code,
/// scale and minimum bit is random; the block scales are sane f16 values of
/// either sign.
pub fn random_matrix(rng: &mut crate::host::Rng, fmt: KqFormat, rows: usize, cols: usize) -> Vec<u8> {
    let bb = fmt.block_bytes();
    let n = mat_bytes(fmt, rows, cols);
    let mut v = vec![0u8; n];
    for c in v.chunks_mut(8) {
        let r = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&r[..c.len()]);
    }
    let pos: &[usize] = match fmt {
        KqFormat::Q6K => &[208],
        _ => &[0, 2],
    };
    for blk in v.chunks_exact_mut(bb) {
        for &at in pos {
            // |d| in 2e-4 .. 2e-3, either sign: weights stay O(0.1)
            let r = rng.next_u64();
            let mag = 2.0e-4 + 1.8e-3 * ((r >> 40) as f32 / (1u64 << 24) as f32);
            let d = crate::host::f32_to_f16(if r & 1 == 0 { mag } else { -mag });
            blk[at..at + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The loops of ggml's `dequantize_row_q4_K` / `q5_K` / `q6_K`,
    /// transcribed with their own indexing (not the per-element form above).
    fn ggml_style(fmt: KqFormat, blk: &[u8]) -> [f32; QK] {
        let mut y = [0f32; QK];
        match fmt {
            KqFormat::Q4K | KqFormat::Q5K => {
                let d = half(&blk[0..2]);
                let min = half(&blk[2..4]);
                let scales = &blk[4..16];
                let (qh, q) = if fmt == KqFormat::Q5K { (&blk[16..48], &blk[48..176]) } else { (&blk[0..0], &blk[16..144]) };
                let (mut is, mut yi, mut qo) = (0, 0, 0);
                let (mut u1, mut u2) = (1u8, 2u8);
                for _ in (0..QK).step_by(64) {
                    let (sc, m) = scale_min(scales, is);
                    let (d1, m1) = (d * sc as f32, min * m as f32);
                    let (sc, m) = scale_min(scales, is + 1);
                    let (d2, m2) = (d * sc as f32, min * m as f32);
                    for l in 0..32 {
                        let (mut a, mut b) = ((q[qo + l] & 0xF) as u32, (q[qo + l] >> 4) as u32);
                        if fmt == KqFormat::Q5K {
                            a += if qh[l] & u1 != 0 { 16 } else { 0 };
                            b += if qh[l] & u2 != 0 { 16 } else { 0 };
                        }
                        y[yi + l] = d1 * a as f32 - m1;
                        y[yi + l + 32] = d2 * b as f32 - m2;
                    }
                    yi += 64;
                    qo += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            KqFormat::Q6K => {
                let d = half(&blk[208..210]);
                for hf in 0..2 {
                    let ql = &blk[64 * hf..];
                    let qh = &blk[128 + 32 * hf..];
                    let sc = &blk[192 + 8 * hf..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 as i32 - 32;
                        let o = &mut y[128 * hf..];
                        o[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        o[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        o[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        o[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        y
    }

    #[test]
    fn per_element_form_equals_the_ggml_loops() {
        let mut rng = crate::host::Rng(11);
        for fmt in KqFormat::ALL {
            let data = random_matrix(&mut rng, fmt, 6, 512);
            let mut got = vec![0f32; 6 * 512];
            dequantize(fmt, &data, &mut got);
            for (blk, g) in data.chunks_exact(fmt.block_bytes()).zip(got.chunks_exact(QK)) {
                let want = ggml_style(fmt, blk);
                for i in 0..QK {
                    assert_eq!(g[i].to_bits(), want[i].to_bits(), "{:?} weight {i}", fmt);
                }
            }
        }
    }

    #[test]
    fn device_layout_is_a_transposition_of_whole_words() {
        let mut rng = crate::host::Rng(9);
        for fmt in KqFormat::ALL {
            let (rows, cols) = (70usize, 768usize);
            let data = random_matrix(&mut rng, fmt, rows, cols);
            let dev = to_device(fmt, &data, rows, cols);
            assert_eq!(dev.len() * 4, device_bytes(fmt, rows, cols));
            let bytes = crate::host::u32_bytes(&dev);
            let (nb, nrc, bb) = (cols / QK, rows.div_ceil(32), fmt.block_bytes());
            for r in 0..rows {
                for b in 0..nb {
                    for o in 0..bb {
                        assert_eq!(bytes[device_byte_offset(fmt, nrc, r, b, o)], data[(r * nb + b) * bb + o], "{:?} r{r} b{b} o{o}", fmt);
                    }
                }
            }
            // padding rows and padding bytes are zero
            assert_eq!(bytes[device_byte_offset(fmt, nrc, 95, 2, 0)], 0);
            if fmt == KqFormat::Q6K {
                assert_eq!(bytes[device_byte_offset(fmt, nrc, 3, 1, 211)], 0);
            }
        }
    }
}
