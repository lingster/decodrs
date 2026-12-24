//! The code-plane formats: the K family (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
//! `IQ4_XS`; 256 weights per super-block) and the 32-weight `Q4_0`, `Q5_0`,
//! `IQ4_NL`: unpacking an on-disk row into code indices, integer sub-scales
//! and mins and the f16 block scales exactly as ggml's `dequantize_row_*`
//! reads them, and the device cell.
//!
//! A weight is `code(idx) * (d * sc) - dmin * m` (the last term only for
//! `Q4_K` / `Q5_K`), with `code` = `idx - 4` (Q3_K), `idx` (Q4_K, Q5_K),
//! `idx - 32` (Q6_K), `idx - 8` (Q4_0), `idx - 16` (Q5_0) or
//! `IQ4_VALUES[idx]` (IQ4_XS, IQ4_NL); `sc = 1` for the 32-weight formats.
//! `d * sc` and `dmin * m` are exact in f32 (an f16 times an integer below
//! 2^7).
//!
//! # Device cell (32 rows x 128 columns; lane = row, sections per lane)
//!
//! ```text
//! lo planes (KCell::lo of 16 bytes):  4-bit: plane p = columns 32p..32p+31, word k
//!     = columns 32p+8k..+7: byte b holds column 8k+b (low nibble), 8k+4+b (high)
//!     2-bit: plane p = columns 64p..64p+63, word k = 16k..16k+15: byte b, bits
//!     2s..2s+1 = column 16k+4s+b
//! hi planes (KCell::hi of 16 bytes):  1 bit: word k = columns 32k..32k+31: byte b,
//!     bit s = column 32k+4s+b;  2 bits: as the 2-bit low planes
//! meta, 8 bytes:  unit 16: sc[8] i8;  unit 32: sc[4], then m[4] (Q4_K, Q5_K) or 0;
//!                 32-weight formats: the four blocks' d (f16)
//! d, 4 bytes:     d f16, dmin f16 (0 where unused; K formats only)
//! ```
//! Section s of lane l starts at `section_off + l * width`.

use super::{QFmt, GROUP, TILE};
use crate::host::f16_to_f32;

/// `kvalues_iq4nl` of ggml (`IQ4_NL`, `IQ4_XS` code values).
pub const IQ4_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// One on-disk K-family row, unpacked.
pub struct KRow {
    /// per column: code index (low bits | high bits << low width)
    pub idx: Vec<u8>,
    /// per unit: signed integer sub-scale (Q3_K: sc - 32, IQ4_XS: ls - 32)
    pub sc: Vec<i8>,
    /// per unit: integer min (Q4_K, Q5_K; else 0)
    pub m: Vec<u8>,
    /// per block (256 or 32 columns): f16 bits of d and dmin (0 where unused)
    pub d: Vec<u16>,
    pub dmin: Vec<u16>,
}

/// ggml's `get_scale_min_k4`.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// The 16 Q3_K sub-scales (ggml's `aux` shuffle), minus 32.
fn q3k_scales(s: &[u8]) -> [i8; 16] {
    let w = |i: usize| u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
    let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let (a0, a1, tmp) = (w(0), w(1), w(2));
    let aux = [(a0 & k2) | (((tmp) & k1) << 4), (a1 & k2) | (((tmp >> 2) & k1) << 4), ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4), ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4)];
    let mut out = [0i8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        *o = ((aux[i / 4] >> (8 * (i % 4))) as u8 as i8).wrapping_sub(32);
    }
    out
}

fn f16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

/// Unpack one on-disk row of a K-family format.
pub fn unpack(fmt: QFmt, row: &[u8]) -> KRow {
    let (nsb, bw) = (row.len() / fmt.block_bytes(), fmt.block());
    let cols = nsb * bw;
    let units = cols / fmt.unit();
    let mut k = KRow { idx: vec![0; cols], sc: vec![0; units], m: vec![0; units], d: vec![0; nsb], dmin: vec![0; nsb] };
    for (s, b) in row.chunks_exact(fmt.block_bytes()).enumerate() {
        let (idx, c0) = (&mut k.idx[s * bw..(s + 1) * bw], s * bw / fmt.unit());
        match fmt {
            QFmt::Q2K => {
                let (scales, qs) = (&b[..16], &b[16..80]);
                k.d[s] = f16_at(b, 80);
                k.dmin[s] = f16_at(b, 82);
                for u in 0..16 {
                    k.sc[c0 + u] = (scales[u] & 0xF) as i8;
                    k.m[c0 + u] = scales[u] >> 4;
                }
                for c in 0..256 {
                    let (n, j, h, l) = (c / 128, (c / 32) % 4, (c / 16) % 2, c % 16);
                    idx[c] = (qs[n * 32 + h * 16 + l] >> (2 * j)) & 3;
                }
            }
            QFmt::Q3K => {
                let (hm, qs) = (&b[..32], &b[32..96]);
                let sc = q3k_scales(&b[96..108]);
                k.d[s] = f16_at(b, 108);
                k.sc[c0..c0 + 16].copy_from_slice(&sc);
                for c in 0..256 {
                    let (n, j, h, l) = (c / 128, (c / 32) % 4, (c / 16) % 2, c % 16);
                    let lo = (qs[n * 32 + h * 16 + l] >> (2 * j)) & 3;
                    let hb = (hm[h * 16 + l] >> (n * 4 + j)) & 1;
                    idx[c] = lo | hb << 2;
                }
            }
            QFmt::Q4K | QFmt::Q5K => {
                k.d[s] = f16_at(b, 0);
                k.dmin[s] = f16_at(b, 2);
                let scales = &b[4..16];
                let (qh, qs) = if fmt == QFmt::Q5K { (Some(&b[16..48]), &b[48..176]) } else { (None, &b[16..144]) };
                for u in 0..8 {
                    let (sc, m) = scale_min_k4(u, scales);
                    k.sc[c0 + u] = sc as i8;
                    k.m[c0 + u] = m;
                }
                for c in 0..256 {
                    let (jj, h, l) = (c / 64, (c / 32) % 2, c % 32);
                    let lo = (qs[32 * jj + l] >> (4 * h)) & 0xF;
                    let hb = qh.map_or(0, |qh| (qh[l] >> (2 * jj + h)) & 1);
                    idx[c] = lo | hb << 4;
                }
            }
            QFmt::Q6K => {
                let (ql, qh, sc) = (&b[..128], &b[128..192], &b[192..208]);
                k.d[s] = f16_at(b, 208);
                for u in 0..16 {
                    k.sc[c0 + u] = sc[u] as i8;
                }
                for c in 0..256 {
                    let (n, a, l) = (c / 128, (c / 32) % 4, c % 32);
                    let lo = (ql[n * 64 + (a % 2) * 32 + l] >> (4 * (a / 2))) & 0xF;
                    let hb = (qh[n * 32 + l] >> (2 * a)) & 3;
                    idx[c] = lo | hb << 4;
                }
            }
            QFmt::Iq4Xs => {
                k.d[s] = f16_at(b, 0);
                let sh = f16_at(b, 2);
                let (sl, qs) = (&b[4..8], &b[8..136]);
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as u16 | ((sh >> (2 * ib)) & 3) << 4;
                    k.sc[c0 + ib] = (ls as i8).wrapping_sub(32);
                }
                for c in 0..256 {
                    let (ib, h, j) = (c / 32, (c / 16) % 2, c % 16);
                    idx[c] = (qs[16 * ib + j] >> (4 * h)) & 0xF;
                }
            }
            QFmt::Q4_0 | QFmt::Iq4Nl | QFmt::Q5_0 => {
                k.d[s] = f16_at(b, 0);
                k.sc[c0] = 1;
                let (qh, qs) = if fmt == QFmt::Q5_0 { (Some(u32::from_le_bytes([b[2], b[3], b[4], b[5]])), &b[6..22]) } else { (None, &b[2..18]) };
                for c in 0..32 {
                    let lo = (qs[c % 16] >> (4 * (c / 16))) & 0xF;
                    let hb = qh.map_or(0, |h| ((h >> c) & 1) as u8);
                    idx[c] = lo | hb << 4;
                }
            }
            QFmt::Mxfp4 => {
                k.d[s] = b[0] as u16;
                k.sc[c0] = 1;
                let qs = &b[1..17];
                for c in 0..32 {
                    idx[c] = (qs[c % 16] >> (4 * (c / 16))) & 0xF;
                }
            }
            _ => unreachable!("not a code-plane format: {fmt:?}"),
        }
    }
    k
}

/// The signed code of index `i`.
pub fn code(fmt: QFmt, i: u8) -> i8 {
    match fmt {
        QFmt::Q3K => i as i8 - 4,
        QFmt::Q6K => i as i8 - 32,
        QFmt::Q4_0 => i as i8 - 8,
        QFmt::Q5_0 => i as i8 - 16,
        QFmt::Iq4Xs | QFmt::Iq4Nl => IQ4_VALUES[i as usize],
        QFmt::Mxfp4 => super::FP4_VALUES[i as usize],
        _ => i as i8,
    }
}

/// Codes, unit scales and unit offsets (`w = code * scale + off`) of a row.
pub fn decode(fmt: QFmt, row: &[u8], codes: &mut [i8], scales: &mut [f32], offs: &mut [f32]) {
    let k = unpack(fmt, row);
    let upb = fmt.block() / fmt.unit();
    for (c, o) in codes.iter_mut().enumerate() {
        *o = code(fmt, k.idx[c]);
    }
    for u in 0..scales.len() {
        let s = u / upb;
        scales[u] = if fmt == QFmt::Mxfp4 {
            super::e8m0_half(k.d[s] as u8)
        } else {
            f16_to_f32(k.d[s]) * k.sc[u] as f32
        };
        offs[u] = -(f16_to_f32(k.dmin[s]) * k.m[u] as f32);
    }
}

/// Write row `r`'s cells (all groups) of a matrix into `out` (the matrix's
/// device image, zeroed).
pub fn write_row(fmt: QFmt, row: &[u8], r: usize, cols: usize, out: &mut [u8]) {
    let kc = fmt.kcell().expect("code-plane format");
    let k = unpack(fmt, row);
    let (ng, cell, unit) = (cols / GROUP, fmt.cell_bytes(), fmt.unit());
    let (t, l) = (r / TILE, r % TILE);
    for g in 0..ng {
        let c = &mut out[(t * ng + g) * cell..][..cell];
        let idx = &k.idx[g * GROUP..(g + 1) * GROUP];
        // low planes
        for p in 0..kc.lo {
            let plane = &mut c[(p * 32 + l) * 16..][..16];
            for (bi, byte) in plane.iter_mut().enumerate() {
                *byte = if kc.lo == 4 {
                    let col = 32 * p + 8 * (bi / 4) + bi % 4;
                    (idx[col] & 0xF) | (idx[col + 4] & 0xF) << 4
                } else {
                    let base = 64 * p + 16 * (bi / 4) + bi % 4;
                    (0..4).fold(0u8, |a, s| a | (idx[base + 4 * s] & 3) << (2 * s))
                };
            }
        }
        // high planes
        for p in 0..kc.hi {
            let plane = &mut c[((kc.lo + p) * 32 + l) * 16..][..16];
            for (bi, byte) in plane.iter_mut().enumerate() {
                *byte = if kc.hi == 1 {
                    let base = 32 * (bi / 4) + bi % 4;
                    (0..8).fold(0u8, |a, s| a | ((idx[base + 4 * s] >> kc.lo) & 1) << s)
                } else {
                    let base = 64 * p + 16 * (bi / 4) + bi % 4;
                    (0..4).fold(0u8, |a, s| a | ((idx[base + 4 * s] >> kc.lo) & 3) << (2 * s))
                };
            }
        }
        // meta: sub-scales (and mins)
        let meta = &mut c[kc.meta_off() + l * 8..][..8];
        let u0 = g * GROUP / unit;
        if !kc.dsec {
            if fmt == QFmt::Mxfp4 {
                for i in 0..4 {
                    meta[i] = k.d[u0 + i] as u8;
                }
            } else {
                // the four 32-column blocks' d
                for i in 0..4 {
                    meta[2 * i..2 * i + 2].copy_from_slice(&k.d[u0 + i].to_le_bytes());
                }
            }
            continue;
        }
        if unit == 16 {
            if fmt == QFmt::Q2K {
                for i in 0..8 {
                    meta[i] = (k.m[u0 + i] << 4) | (k.sc[u0 + i] as u8 & 0xF);
                }
            } else {
                for i in 0..8 {
                    meta[i] = k.sc[u0 + i] as u8;
                }
            }
        } else {
            for i in 0..4 {
                meta[i] = k.sc[u0 + i] as u8;
                meta[4 + i] = k.m[u0 + i];
            }
        }
        let s = g * GROUP / 256;
        c[kc.d_off() + l * 4..][..2].copy_from_slice(&k.d[s].to_le_bytes());
        c[kc.d_off() + l * 4 + 2..][..2].copy_from_slice(&k.dmin[s].to_le_bytes());
    }
}
