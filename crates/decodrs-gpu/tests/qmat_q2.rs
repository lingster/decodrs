//! Q2_0 matrices and expert stacks (qwen4exp): the NVIDIA kernels against
//! the host definition of their arithmetic (bit for bit, every kernel
//! choice) and the CPU backend (exact f32, within the activation-rounding
//! bound), on the model's shapes and awkward ones; row independence; the
//! gate/up GLU op fused and unfused.
mod common;
use common::qfmt::{check, route, x_for, Glu};
use common::qmat::{same_bits, Case};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::Backend;

const F: QFmt = QFmt::Q2_0;
/// The model's expert shapes: 512 experts, 10 per row, nff 640, hidden 2560.
const N_EXP: usize = 512;
const K: usize = 10;
const NFF: usize = 640;
const HID: usize = 2560;

#[test]
fn dense_model_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(21);
    // ple_key 2560 -> 10240, attn_q 2560 -> 12288, shared gate 2560 -> 640, shared down 640 -> 2560
    for &(rows, cols) in &[(10240usize, 2560usize), (12288, 2560), (640, 2560), (2560, 640)] {
        let w = random_matrix(F, &mut rng, rows, cols, 1);
        for n in [1usize, 3, 16, 64] {
            let x = x_for(&mut rng, n, cols);
            let c = Case { fmt: F, w: &w, rows, cols, n_mat: 1, scale: None, x: &x, n_rows: n, experts: None };
            check(&mut nv, &c, &format!("q2 {rows}x{cols} n={n}"), n <= 3 && rows <= 2560);
        }
    }
}

#[test]
fn dense_awkward_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(22);
    for &(rows, cols, n) in &[(1usize, 128usize, 1usize), (70, 384, 5), (33, 256, 17), (100, 1152, 2), (64, 640, 9), (31, 128, 40)] {
        let w = random_matrix(F, &mut rng, rows, cols, 1);
        let x = x_for(&mut rng, n, cols);
        let sc = [0.37f32];
        for scale in [None, Some(&sc[..])] {
            let c = Case { fmt: F, w: &w, rows, cols, n_mat: 1, scale, x: &x, n_rows: n, experts: None };
            check(&mut nv, &c, &format!("q2 {rows}x{cols} n={n} scale={}", scale.is_some()), true);
        }
    }
}

#[test]
fn experts_awkward() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(23);
    let (rows, cols, n_mat) = (70usize, 384usize, 6usize);
    let w = random_matrix(F, &mut rng, rows, cols, n_mat);
    let scale: Vec<f32> = (0..n_mat).map(|i| 0.5 + i as f32 * 0.25).collect();
    for &(n_rows, k) in &[(1usize, 1usize), (1, 4), (3, 4), (7, 2), (19, 3), (40, 5)] {
        let ids = route(&mut rng, n_rows, k, n_mat);
        for per_slot in [false, true] {
            let x = x_for(&mut rng, if per_slot { n_rows * k } else { n_rows }, cols);
            let c = Case { fmt: F, w: &w, rows, cols, n_mat, scale: Some(&scale), x: &x, n_rows, experts: Some((&ids, k, per_slot)) };
            check(&mut nv, &c, &format!("q2 experts n={n_rows} k={k} per_slot={per_slot}"), true);
        }
    }
}

#[test]
fn experts_model_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(24);
    // stacked gate+up 2560 -> 1280 and down 640 -> 2560
    for &(rows, cols, per_slot) in &[(2 * NFF, HID, false), (HID, NFF, true)] {
        let w = random_matrix(F, &mut rng, rows, cols, N_EXP);
        for n_rows in [1usize, 4, 16, 40] {
            let ids = route(&mut rng, n_rows, K, N_EXP);
            let x = x_for(&mut rng, if per_slot { n_rows * K } else { n_rows }, cols);
            let c = Case { fmt: F, w: &w, rows, cols, n_mat: N_EXP, scale: None, x: &x, n_rows, experts: Some((&ids, K, per_slot)) };
            check(&mut nv, &c, &format!("q2 experts {rows}x{cols} n={n_rows}"), n_rows == 1);
        }
    }
}

/// Row t of an R-row call is the bits of the same row alone.
#[test]
fn rows_are_independent() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(25);
    let (rows, cols, n_mat, k) = (256usize, 1280usize, 32usize, 10usize);
    let w = random_matrix(F, &mut rng, rows, cols, n_mat);
    let x = x_for(&mut rng, 40, cols);
    let ids = route(&mut rng, 40, k, n_mat);
    let alone: Vec<Vec<f32>> = (0..40)
        .map(|t| Case { fmt: F, w: &w, rows, cols, n_mat, scale: None, x: &x[t * cols..(t + 1) * cols], n_rows: 1, experts: Some((&ids[t * k..(t + 1) * k], k, false)) }.run(&mut nv))
        .collect();
    for r in [2usize, 3, 8, 16, 33, 40] {
        let y = Case { fmt: F, w: &w, rows, cols, n_mat, scale: None, x: &x[..r * cols], n_rows: r, experts: Some((&ids[..r * k], k, false)) }.run(&mut nv);
        for t in 0..r {
            same_bits(&format!("q2 row {t} of {r}"), &y[t * k * rows..(t + 1) * k * rows], &alone[t]);
        }
    }
}

#[test]
fn glu_fused_equals_unfused() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(26);
    for &(nff, cols, n_mat, k) in &[(64usize, 256usize, 6usize, 3usize), (NFF, HID, N_EXP, K)] {
        let gate = random_matrix(F, &mut rng, nff, cols, n_mat);
        let up = random_matrix(F, &mut rng, nff, cols, n_mat);
        for n in [1usize, 2, 3, 8, 16, 40] {
            let x = x_for(&mut rng, n, cols);
            let ids = route(&mut rng, n, k, n_mat);
            let g = Glu { fmt: F, gate: &gate, up: &up, nff, cols, n_mat, x: &x, n, ids: Some((&ids, k)) };
            g.check(&mut nv, &format!("q2 glu experts {nff}x{cols} n={n}"), n <= 2);
            // the shared expert: one stacked matrix
            let g = Glu { fmt: F, gate: &gate[..F.mat_bytes(nff, cols, 1)], up: &up[..F.mat_bytes(nff, cols, 1)], nff, cols, n_mat: 1, x: &x, n, ids: None };
            g.check(&mut nv, &format!("q2 glu dense {nff}x{cols} n={n}"), n <= 2);
        }
    }
}

/// An expert call of more pairs than one device sort takes (2048) is cut
/// into slices of rows on the tensor-core path; the bits do not change.
#[test]
fn large_expert_call_is_sliced() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(27);
    let (rows, cols, n_mat, n_rows, k) = (64usize, 256usize, 16usize, 300usize, 10usize);
    let w = random_matrix(F, &mut rng, rows, cols, n_mat);
    let ids = route(&mut rng, n_rows, k, n_mat);
    for per_slot in [false, true] {
        let x = x_for(&mut rng, if per_slot { n_rows * k } else { n_rows }, cols);
        let c = Case { fmt: F, w: &w, rows, cols, n_mat, scale: None, x: &x, n_rows, experts: Some((&ids, k, per_slot)) };
        let want = c.reference();
        for kk in [QKernels::Mma, QKernels::Auto] {
            nv.set_q_kernels(kk);
            same_bits(&format!("q2 {n_rows} rows per_slot={per_slot} {kk:?}"), &c.run(&mut nv), &want);
        }
        nv.set_q_kernels(QKernels::Auto);
    }
}

#[test]
fn many_products_in_one_call() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(28);
    let cols = 640;
    let shapes = [100usize, 64, 7, 33, 96, 40];
    let ws: Vec<Vec<u8>> = shapes.iter().map(|&r| random_matrix(F, &mut rng, r, cols, 1)).collect();
    for n in [1usize, 2, 3, 16, 30] {
        let xs: Vec<Vec<f32>> = (0..3).map(|_| x_for(&mut rng, n, cols)).collect();
        let which = [0usize, 0, 0, 1, 2, 0];
        let mats: Vec<_> = ws.iter().zip(&shapes).map(|(w, &r)| nv.load_qmat(F, w, r, cols, 1, None).unwrap()).collect();
        let bxs: Vec<_> = xs.iter().map(|x| nv.alloc_f32(x).unwrap()).collect();
        let bys: Vec<_> = shapes.iter().map(|&r| nv.alloc(n * r * 4).unwrap()).collect();
        let ops: Vec<decodrs_gpu::QLinear> = (0..shapes.len()).map(|j| decodrs_gpu::QLinear { w: mats[j], x: bxs[which[j]].into(), y: bys[j].into() }).collect();
        nv.linear_q_many(&ops, n).unwrap();
        for j in 0..shapes.len() {
            let got = nv.download_f32(bys[j].into(), n * shapes[j]).unwrap();
            let pairs: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
            let want = decodrs_gpu::qmat::arith::reference(F, &ws[j], shapes[j], cols, None, &xs[which[j]], &pairs);
            same_bits(&format!("q2 n={n} product {j}"), &got, &want);
        }
        for b in mats.iter().map(|m| m.buf).chain(bxs).chain(bys) {
            nv.free(b).unwrap();
        }
    }
}

/// Skewed routing (real prompts send most rows to a few experts): the
/// prefill path puts experts of more than 8 pairs in 32-pair tiles (a
/// second tile table and launch); every result is still the host
/// definition's, every format family.
#[test]
fn skewed_routing_two_tables() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(29);
    for fmt in [QFmt::Q2_0, QFmt::Q4K, QFmt::Iq3S] {
        let (rows, cols, n_mat, k, n_rows) = (96usize, 512usize, 48usize, 10usize, 200usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        // per row: experts 0..3 most of the time, then a geometric tail
        let mut ids = Vec::new();
        for _ in 0..n_rows {
            let mut row: Vec<u32> = Vec::new();
            while row.len() < k {
                let r = rng.uniform();
                let e = if r < 0.5 { (rng.next_u64() % 4) as u32 } else { (rng.next_u64() % n_mat as u64) as u32 };
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            ids.extend(row);
        }
        for per_slot in [false, true] {
            let x = x_for(&mut rng, if per_slot { n_rows * k } else { n_rows }, cols);
            let c = Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x, n_rows, experts: Some((&ids, k, per_slot)) };
            let want = c.reference();
            for kk in [QKernels::Mma, QKernels::Auto] {
                nv.set_q_kernels(kk);
                same_bits(&format!("{fmt:?} skewed per_slot={per_slot} {kk:?}"), &c.run(&mut nv), &want);
            }
            nv.set_q_kernels(QKernels::Auto);
        }
    }
}
