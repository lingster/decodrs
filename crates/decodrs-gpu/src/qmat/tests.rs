use super::arith::{dot_row, quantize_act};
use super::*;

#[test]
fn ue4m3_scale_bytes() {
    assert_eq!(ue4m3(0), 0.0);
    assert_eq!(ue4m3(0x7F), 0.0);
    assert_eq!(ue4m3(7 << 3), 0.5);
    assert_eq!(ue4m3((8 << 3) | 4), 1.5);
    assert_eq!(ue4m3(1), 2f32.powi(-10));
    assert_eq!(ue4m3(0x80 | (7 << 3)), 0.5); // top bit ignored
}

#[test]
fn nvfp4_hand_computed_block() {
    let mut blk = [0u8; 36];
    blk[0] = 7 << 3; // sub-block 0: 0.5
    blk[3] = 8 << 3; // sub-block 3: 1.0
    blk[4] = 0x7F; // sub-block 0, i = 0: low 15 (-12), high 7 (12)
    blk[4 + 24 + 7] = 0x21; // sub-block 3, i = 7: low 1, high 2
    let mut out = [9.0f32; 64];
    dequantize_row(QFmt::Nvfp4, &blk, &mut out);
    assert_eq!(out[0], -6.0);
    assert_eq!(out[8], 6.0);
    assert_eq!(out[48 + 7], 1.0);
    assert_eq!(out[48 + 15], 2.0);
    assert_eq!(out.iter().filter(|&&v| v != 0.0).count(), 4);
}

#[test]
fn q8_0_hand_computed_block() {
    let mut blk = [0u8; 34];
    blk[..2].copy_from_slice(&crate::host::f32_to_f16(0.25).to_le_bytes());
    blk[2] = (-128i8) as u8;
    blk[33] = 7;
    let mut out = [9.0f32; 32];
    dequantize_row(QFmt::Q8_0, &blk, &mut out);
    assert_eq!(out[0], -32.0);
    assert_eq!(out[31], 1.75);
    assert_eq!(out.iter().filter(|&&v| v != 0.0).count(), 2);
}

/// Read row `r`, columns of group `g` back out of the device cells.
fn device_row_group(fmt: QFmt, dev: &[u8], rows: usize, cols: usize, m: usize, r: usize, g: usize) -> (Vec<u8>, Vec<u8>) {
    let ng = cols / GROUP;
    let cell = &dev[m * fmt.device_mat_bytes(rows, cols) + ((r / TILE) * ng + g) * fmt.cell_bytes()..][..fmt.cell_bytes()];
    let l = r % TILE;
    let (np, so) = match fmt {
        QFmt::Q8_0 => (8, 4096),
        QFmt::Nvfp4 => (4, 2048),
        _ => unreachable!(),
    };
    let mut qs = Vec::new();
    for p in 0..np {
        qs.extend_from_slice(&cell[(p * 32 + l) * 16..][..16]);
    }
    (qs, cell[so + l * 8..][..8].to_vec())
}

#[test]
fn device_cells_hold_the_on_disk_bytes() {
    let mut rng = Rng(5);
    for fmt in [QFmt::Q8_0, QFmt::Nvfp4] {
        for &(rows, cols, n_mat) in &[(70usize, 384usize, 3usize), (33, 128, 1), (5, 256, 1)] {
            let data = random_matrix(fmt, &mut rng, rows, cols, n_mat);
            let dev = to_device(fmt, &data, rows, cols, n_mat);
            assert_eq!(dev.len(), n_mat * fmt.device_mat_bytes(rows, cols));
            let rb = fmt.row_bytes(cols);
            for m in 0..n_mat {
                for r in 0..rows {
                    let row = &data[(m * rows + r) * rb..][..rb];
                    for g in 0..cols / GROUP {
                        let (qs, sc) = device_row_group(fmt, &dev, rows, cols, m, r, g);
                        match fmt {
                            QFmt::Q8_0 => {
                                for b in 0..4 {
                                    let blk = &row[(g * 4 + b) * 34..][..34];
                                    assert_eq!(&qs[b * 32..b * 32 + 32], &blk[2..]);
                                    assert_eq!(&sc[b * 2..b * 2 + 2], &blk[..2]);
                                }
                            }
                            QFmt::Nvfp4 => {
                                for b in 0..2 {
                                    let blk = &row[(g * 2 + b) * 36..][..36];
                                    assert_eq!(&qs[b * 32..b * 32 + 32], &blk[4..]);
                                    assert_eq!(&sc[b * 4..b * 4 + 4], &blk[..4]);
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                // padding rows of the last tile are zero
                if rows % TILE != 0 {
                    let (qs, sc) = device_row_group(fmt, &dev, rows, cols, m, rows.div_ceil(TILE) * TILE - 1, 0);
                    assert!(qs.iter().chain(&sc).all(|b| *b == 0));
                }
            }
        }
    }
}

#[test]
fn activation_rounding() {
    let mut x = vec![0f32; 64];
    x[0] = 1.27;
    x[1] = -0.635; // exactly half a step: ties to even
    x[2] = 0.005;
    let a = quantize_act(&x, 64);
    assert_eq!(a.d[0], 1.27 / 127.0);
    assert_eq!(a.q[0], 127);
    assert_eq!(a.q[1], (-0.635f32 / (1.27f32 / 127.0)).round_ties_even() as i8);
    assert_eq!(a.d[1], 0.0);
    assert!(a.q[32..].iter().all(|q| *q == 0));
}

#[test]
fn integer_dot_is_close_to_the_exact_product() {
    let mut rng = Rng(11);
    for fmt in ALL {
        let (rows, cols) = (8, 2560);
        let w = random_matrix(fmt, &mut rng, rows, cols, 1);
        let x = rng.normals(cols, 1.0);
        let act = quantize_act(&x, cols);
        let rb = fmt.row_bytes(cols);
        for r in 0..rows {
            let row = &w[r * rb..(r + 1) * rb];
            let mut wf = vec![0f32; cols];
            dequantize_row(fmt, row, &mut wf);
            let exact: f64 = wf.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
            let got = dot_row(fmt, row, &act, 0);
            let bound = arith::rounding_bound(fmt, row, &x, &act, 0);
            assert!((got as f64 - exact).abs() <= bound as f64, "{fmt:?} row {r}: {got} vs {exact} (bound {bound})");
        }
    }
}

#[test]
fn kernel_rounding_constant_matches() {
    let inc = include_str!("../../kernels/qmat.inc");
    let lit = inc.lines().find_map(|l| l.trim().strip_prefix("#def ACT_QMAX_F32 ")).expect("ACT_QMAX_F32 in qmat.inc");
    let bits = u32::from_str_radix(lit.trim().trim_start_matches("0f"), 16).unwrap();
    assert_eq!(f32::from_bits(bits), arith::ACT_QMAX);
    assert!(arith::ACT_QMAX <= 127.0, "codes must fit in int8");
}

#[cfg(test)]
#[path = "tests_fmt.rs"]
mod tests_fmt;
