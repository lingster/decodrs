//! The formats added for qwen4exp: decoders against ggml's own dequantiser
//! (fixture `tests/data/ggml_dequant.bin`), and the device cells read back
//! the way the kernels read them.

use super::*;
use crate::host::f16_to_f32;

/// `(fmt, ggml bytes, ggml f32 output)` of every fixture record.
fn fixture() -> Vec<(QFmt, Vec<u8>, Vec<f32>)> {
    let b: &[u8] = include_bytes!("../../tests/data/ggml_dequant.bin");
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
    let mut out = Vec::new();
    let mut o = 0;
    while o < b.len() {
        let (t, n, nb) = (u(o) as u32, u(o + 4), u(o + 8));
        o += 12;
        let bytes = b[o..o + nb].to_vec();
        o += nb;
        let f: Vec<f32> = (0..n).map(|i| f32::from_bits(u(o + 4 * i) as u32)).collect();
        o += 4 * n;
        out.push((QFmt::from_ggml(t).expect("fixture type"), bytes, f));
    }
    out
}

#[test]
fn dequantize_matches_ggml_bit_for_bit() {
    let fx = fixture();
    assert_eq!(fx.len(), 10);
    for (fmt, bytes, want) in fx {
        let mut got = vec![0f32; want.len()];
        dequantize_row(fmt, &bytes, &mut got);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{fmt:?} weight {i}: {g} vs ggml {w}");
        }
    }
}

#[test]
fn ggml_type_numbers_round_trip() {
    for f in ALL {
        assert_eq!(QFmt::from_ggml(f.ggml_type()), Some(f));
    }
    assert_eq!(QFmt::from_ggml(0), None);
}

/// `prmt.b32 d, a, b, sel` in its default mode (selector nibbles 0..7, sign
/// mode bit unused here).
fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let src = (a as u64) | (b as u64) << 32;
    (0..4).fold(0u32, |d, i| d | ((src >> (8 * ((sel >> (4 * i)) & 7))) as u32 & 0xFF) << (8 * i))
}

fn word(c: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([c[o], c[o + 1], c[o + 2], c[o + 3]])
}

/// Codes (4 per int8 word, columns in order), unit scales and offsets of
/// lane `l` of a cell, decoded with the kernels' instructions.
fn read_cell(fmt: QFmt, c: &[u8], l: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let mut words = Vec::new();
    let (mut sc, mut off) = (Vec::new(), Vec::new());
    if fmt == QFmt::Q2_0 {
        for p in 0..2 {
            for k in 0..4 {
                let w = word(c, (p * 32 + l) * 16 + 4 * k);
                let (lo, hi) = (w & 0x3333_3333, (w >> 2) & 0x3333_3333);
                words.extend([prmt(0x0201_00FF, 0x0201_00FF, lo), prmt(0x0201_00FF, 0x0201_00FF, lo >> 16), prmt(0x0201_00FF, 0x0201_00FF, hi), prmt(0x0201_00FF, 0x0201_00FF, hi >> 16)]);
            }
            let d = f16_to_f32(u16::from_le_bytes([c[1024 + l * 4 + 2 * p], c[1025 + l * 4 + 2 * p]]));
            sc.extend([d, d]);
            off.extend([0.0, 0.0]);
        }
    } else {
        let kc = fmt.kcell().unwrap();
        let plane = |p: usize, k: usize| word(c, (p * 32 + l) * 16 + 4 * k);
        for n in 0..32 {
            // columns 4n..4n+3
            let lo = if kc.lo == 4 { (plane(n / 8, (n / 2) % 4) >> (4 * (n % 2))) & 0x0F0F_0F0F } else { (plane(n / 16, (n / 4) % 4) >> (2 * (n % 4))) & 0x0303_0303 };
            let hi = match kc.hi {
                0 => 0,
                1 => (plane(kc.lo, n / 8) >> (n % 8)) & 0x0101_0101,
                _ => (plane(kc.lo + n / 16, (n / 4) % 4) >> (2 * (n % 4))) & 0x0303_0303,
            };
            let idx = lo | hi << kc.lo;
            words.push(match fmt {
                // per-byte idx - B without borrows: ((idx | 0x80..) - B) ^ 0x80..
                QFmt::Q3K => ((idx | 0x8080_8080).wrapping_sub(0x0404_0404)) ^ 0x8080_8080,
                QFmt::Q6K => ((idx | 0x8080_8080).wrapping_sub(0x2020_2020)) ^ 0x8080_8080,
                QFmt::Iq4Xs => {
                    let t: Vec<u32> = (0..4).map(|i| u32::from_le_bytes(std::array::from_fn(|j| kquant::IQ4_VALUES[4 * i + j] as u8))).collect();
                    // nibble selector: idx bytes -> nibbles, as FP4_DEC does
                    let sel = (idx & 0xF) | (idx >> 4 & 0xF0) | (idx >> 8 & 0xF00) | (idx >> 12 & 0xF000);
                    let hs = ((sel & 0x8888) >> 1) | 0x3210;
                    prmt(prmt(t[0], t[1], sel & 0x7777), prmt(t[2], t[3], sel & 0x7777), hs)
                }
                _ => idx,
            });
        }
        let meta = &c[kc.meta_off() + l * 8..][..8];
        let d = f16_to_f32(u16::from_le_bytes([c[kc.d_off() + l * 4], c[kc.d_off() + l * 4 + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([c[kc.d_off() + l * 4 + 2], c[kc.d_off() + l * 4 + 3]]));
        let nu = GROUP / fmt.unit();
        for u in 0..nu {
            sc.push(d * meta[u] as i8 as f32);
            off.push(if fmt.has_min() { -(dmin * meta[4 + u] as f32) } else { 0.0 });
        }
    }
    let codes = words.iter().flat_map(|w| w.to_le_bytes().map(|b| b as i8)).collect();
    (codes, sc, off)
}

#[test]
fn device_cells_decode_to_the_on_disk_values() {
    let mut rng = Rng(7);
    for fmt in [QFmt::Q2_0, QFmt::Q3K, QFmt::Q4K, QFmt::Q5K, QFmt::Q6K, QFmt::Iq4Xs] {
        let (rows, cols, n_mat) = (40usize, 512usize, 2usize);
        let data = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        let dev = to_device(fmt, &data, rows, cols, n_mat);
        assert_eq!(dev.len(), n_mat * fmt.device_mat_bytes(rows, cols));
        let (rb, ng, cell) = (fmt.row_bytes(cols), cols / GROUP, fmt.cell_bytes());
        let nu = cols / fmt.unit();
        for m in 0..n_mat {
            for r in 0..rows {
                let (mut codes, mut sc, mut off) = (vec![0i8; cols], vec![0f32; nu], vec![0f32; nu]);
                decode_row(fmt, &data[(m * rows + r) * rb..][..rb], &mut codes, &mut sc, &mut off);
                for g in 0..ng {
                    let c = &dev[m * fmt.device_mat_bytes(rows, cols) + ((r / TILE) * ng + g) * cell..][..cell];
                    let (dc, ds, dof) = read_cell(fmt, c, r % TILE);
                    let u0 = g * GROUP / fmt.unit();
                    assert_eq!(&dc[..], &codes[g * GROUP..(g + 1) * GROUP], "{fmt:?} m{m} r{r} g{g} codes");
                    assert_eq!(&ds[..], &sc[u0..u0 + GROUP / fmt.unit()], "{fmt:?} scales");
                    assert_eq!(&dof[..], &off[u0..u0 + GROUP / fmt.unit()], "{fmt:?} offsets");
                }
            }
        }
    }
}

#[test]
fn converted_formats_are_their_q8_0_image() {
    let mut rng = Rng(9);
    for fmt in [QFmt::Q4_0, QFmt::Q5_0, QFmt::Iq4Nl] {
        let (rows, cols) = (33usize, 256usize);
        let data = random_matrix(fmt, &mut rng, rows, cols, 1);
        let q8: Vec<u8> = data.chunks_exact(fmt.row_bytes(cols)).flat_map(|r| small::to_q8_0(fmt, r)).collect();
        assert_eq!(to_device(fmt, &data, rows, cols, 1), to_device(QFmt::Q8_0, &q8, rows, cols, 1));
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        dequantize_row(fmt, &data[..fmt.row_bytes(cols)], &mut a);
        dequantize_row(QFmt::Q8_0, &q8[..QFmt::Q8_0.row_bytes(cols)], &mut b);
        assert_eq!(a, b);
    }
}

#[test]
fn q2_0_hand_computed_block() {
    let mut blk = [0u8; 18];
    blk[..2].copy_from_slice(&crate::host::f32_to_f16(0.5).to_le_bytes());
    blk[2] = 0b11_10_01_00; // weights 0..3: codes 0, 1, 2, 3
    blk[17] = 0b00_00_00_11; // weight 60: code 3
    let mut out = [9.0f32; 64];
    dequantize_row(QFmt::Q2_0, &blk, &mut out);
    assert_eq!(&out[..4], &[-0.5, 0.0, 0.5, 1.0]);
    assert_eq!(out[60], 1.0);
    // the other 59 weights have code 0: -d
    assert_eq!(out.iter().filter(|&&v| v == -0.5).count(), 60);
}
