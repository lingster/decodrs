//! The coder build's expert formats (IQ3_XXS, IQ2_S, IQ3_S: grids; IQ4_NL:
//! code planes): the NVIDIA kernels against the host definition (bit for
//! bit, every kernel choice) and the CPU backend (exact f32, within the
//! activation-rounding bound), on the coder's expert shapes and awkward
//! ones; the gate/up GLU op; row independence.
mod common;
use common::qfmt::{check, route, x_for, Glu};
use common::qmat::{same_bits, Case};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};

const GRID: [QFmt; 3] = [QFmt::Iq3Xxs, QFmt::Iq2S, QFmt::Iq3S];
/// The coder's experts: 256 per layer, nff 640, hidden 2560.
const N_EXP: usize = 256;
const NFF: usize = 640;
const HID: usize = 2560;
const K: usize = 10;

#[test]
fn dense_awkward_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(61);
    for fmt in GRID {
        for &(rows, cols, n) in &[(1usize, 256usize, 1usize), (70, 512, 5), (33, 256, 17), (100, 1280, 2), (31, 768, 40)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, 1);
            let x = x_for(&mut rng, n, cols);
            let c = Case { fmt, w: &w, rows, cols, n_mat: 1, scale: None, x: &x, n_rows: n, experts: None };
            check(&mut nv, &c, &format!("{fmt:?} {rows}x{cols} n={n}"), true);
        }
    }
}

#[test]
fn experts_model_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(62);
    for fmt in GRID.into_iter().chain([QFmt::Iq4Nl]) {
        // gate/up stacks of the grid formats, the IQ4_NL down stack
        let (rows, cols, per_slot) = if fmt == QFmt::Iq4Nl { (HID, NFF, true) } else { (2 * NFF, HID, false) };
        let w = random_matrix(fmt, &mut rng, rows, cols, N_EXP);
        for n_rows in [1usize, 4, 16, 40] {
            let ids = route(&mut rng, n_rows, K, N_EXP);
            let x = x_for(&mut rng, if per_slot { n_rows * K } else { n_rows }, cols);
            let c = Case { fmt, w: &w, rows, cols, n_mat: N_EXP, scale: None, x: &x, n_rows, experts: Some((&ids, K, per_slot)) };
            check(&mut nv, &c, &format!("{fmt:?} experts {rows}x{cols} n={n_rows}"), n_rows == 1);
        }
    }
}

#[test]
fn glu_fused_equals_unfused() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(63);
    for fmt in GRID {
        let gate = random_matrix(fmt, &mut rng, NFF, HID, N_EXP);
        let up = random_matrix(fmt, &mut rng, NFF, HID, N_EXP);
        for n in [1usize, 3, 16, 40] {
            let x = x_for(&mut rng, n, HID);
            let ids = route(&mut rng, n, K, N_EXP);
            let g = Glu { fmt, gate: &gate, up: &up, nff: NFF, cols: HID, n_mat: N_EXP, x: &x, n, ids: Some((&ids, K)) };
            g.check(&mut nv, &format!("{fmt:?} glu n={n}"), n == 1);
        }
    }
}

#[test]
fn rows_are_independent() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(64);
    for fmt in GRID {
        let (rows, cols, n_mat, k) = (128usize, 512usize, 16usize, 4usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        let x = x_for(&mut rng, 40, cols);
        let ids = route(&mut rng, 40, k, n_mat);
        let alone: Vec<Vec<f32>> = (0..40)
            .map(|t| Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x[t * cols..(t + 1) * cols], n_rows: 1, experts: Some((&ids[t * k..(t + 1) * k], k, false)) }.run(&mut nv))
            .collect();
        for r in [2usize, 3, 16, 33, 40] {
            let y = Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x[..r * cols], n_rows: r, experts: Some((&ids[..r * k], k, false)) }.run(&mut nv);
            for t in 0..r {
                same_bits(&format!("{fmt:?} row {t} of {r}"), &y[t * k * rows..(t + 1) * k * rows], &alone[t]);
            }
        }
    }
}
