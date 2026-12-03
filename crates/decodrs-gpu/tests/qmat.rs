//! Q8_0 / NVFP4 matrices and expert stacks: the NVIDIA kernels against the
//! host definition of their arithmetic (bit for bit) and against the CPU
//! backend (exact f32; within the bound the int8 activation rounding
//! allows), on the model's shapes and awkward ones; row independence.
mod common;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::Backend;
use common::qmat::*;

const FMTS: [QFmt; 2] = [QFmt::Q8_0, QFmt::Nvfp4];

/// Check one case on every kernel choice: device == host bits, CPU within
/// the rounding bound.
fn check(nv: &mut NvBackend, c: &Case, what: &str) {
    let mut first = None;
    for k in [QKernels::Plain, QKernels::Mv, QKernels::Mma, QKernels::Auto] {
        nv.set_q_kernels(k);
        let got = c.run(nv);
        match &first {
            // every kernel gives the bits of the first, which match the host
            None => {
                c.check_bits(&format!("{what} {k:?}"), &got);
                first = Some(got);
            }
            Some(f) => same_bits(&format!("{what} {k:?}"), &got, f),
        }
    }
    nv.set_q_kernels(QKernels::Auto);
    if cfg!(debug_assertions) && c.rows * c.cols * c.n_rows > 4_000_000 {
        return; // the exact-f32 comparison of large shapes runs in release
    }
    let cpu = c.run(&mut CpuBackend::new());
    within(&format!("{what} cpu"), first.as_ref().unwrap(), &cpu, &c.bounds());
}

fn x_for(rng: &mut Rng, n: usize, cols: usize) -> Vec<f32> {
    let mut x = rng.normals(n * cols, 1.0);
    // a zero block, an outlier block, a tiny block
    if x.len() >= 128 {
        x[32..64].iter_mut().for_each(|v| *v = 0.0);
        x[64] = 300.0;
        x[96..128].iter_mut().for_each(|v| *v *= 1e-30);
    }
    x
}

#[test]
fn dense_real_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    eprintln!("device: {}", nv.info().name);
    let mut rng = Rng(1);
    // attention projections (q / gate, k / v, out, rel)
    for &(rows, cols) in &[(3072usize, 2304usize), (1024, 2304), (2304, 3072), (384, 2304)] {
        let w = random_matrix(QFmt::Q8_0, &mut rng, rows, cols, 1);
        for n in [1usize, 3, 16] {
            let x = x_for(&mut rng, n, cols);
            let c = Case { fmt: QFmt::Q8_0, w: &w, rows, cols, n_mat: 1, scale: None, x: &x, n_rows: n, experts: None };
            check(&mut nv, &c, &format!("q8 {rows}x{cols} n={n}"));
        }
    }
}

#[test]
fn dense_awkward_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(2);
    for fmt in FMTS {
        for &(rows, cols, n) in &[(1usize, 128usize, 1usize), (70, 384, 5), (33, 256, 17), (100, 1152, 2), (64, 640, 9)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, 1);
            let x = x_for(&mut rng, n, cols);
            let sc = [0.37f32];
            for scale in [None, Some(&sc[..])] {
                let c = Case { fmt, w: &w, rows, cols, n_mat: 1, scale, x: &x, n_rows: n, experts: None };
                check(&mut nv, &c, &format!("{fmt:?} {rows}x{cols} n={n} scale={}", scale.is_some()));
            }
        }
    }
}

/// `n_rows` rows of `k` distinct experts each (repeats across rows).
fn route(rng: &mut Rng, n_rows: usize, k: usize, n_mat: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    for _ in 0..n_rows {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < k {
            let e = (rng.next_u64() % n_mat as u64) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

#[test]
fn experts_awkward() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(3);
    for fmt in FMTS {
        let (rows, cols, n_mat) = (70usize, 384usize, 6usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        let scale: Vec<f32> = (0..n_mat).map(|i| 0.5 + i as f32 * 0.25).collect();
        for &(n_rows, k) in &[(1usize, 1usize), (1, 4), (3, 4), (7, 2), (19, 3)] {
            let ids = route(&mut rng, n_rows, k, n_mat);
            for per_slot in [false, true] {
                let x = x_for(&mut rng, if per_slot { n_rows * k } else { n_rows }, cols);
                let c = Case { fmt, w: &w, rows, cols, n_mat, scale: Some(&scale), x: &x, n_rows, experts: Some((&ids, k, per_slot)) };
                check(&mut nv, &c, &format!("{fmt:?} experts n={n_rows} k={k} per_slot={per_slot}"));
            }
        }
        // every row on the same expert, and an id list that repeats within a row
        let ids = vec![2u32; 5 * 3];
        let x = x_for(&mut rng, 5, cols);
        let c = Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x, n_rows: 5, experts: Some((&ids, 3, false)) };
        check(&mut nv, &c, &format!("{fmt:?} one expert"));
    }
}

#[test]
fn experts_real_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(4);
    let n_mat = 128;
    for fmt in FMTS {
        // gate+up 2304 -> 2304 and down 1152 -> 2304, 128 experts, 8 per row
        for &(rows, cols, per_slot) in &[(2304usize, 2304usize, false), (2304, 1152, true)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
            let scale: Vec<f32> = (0..n_mat).map(|_| 0.5 + rng.uniform()).collect();
            for n_rows in [1usize, 5] {
                let ids = route(&mut rng, n_rows, 8, n_mat);
                let x = x_for(&mut rng, if per_slot { n_rows * 8 } else { n_rows }, cols);
                let c = Case { fmt, w: &w, rows, cols, n_mat, scale: Some(&scale), x: &x, n_rows, experts: Some((&ids, 8, per_slot)) };
                c.check_bits(&format!("{fmt:?} {rows}x{cols} n={n_rows}"), &c.run(&mut nv));
            }
        }
    }
}

/// Row t of an R-row call is the bits of the same row alone, for every R
/// the kernels distinguish, dense and experts.
#[test]
fn rows_are_independent() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(5);
    for fmt in FMTS {
        let (rows, cols, n_mat) = (256usize, 1152usize, 16usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        let x = x_for(&mut rng, 40, cols);
        let ids = route(&mut rng, 40, 4, n_mat);
        let alone: Vec<Vec<f32>> = (0..40)
            .map(|t| {
                let c = Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x[t * cols..(t + 1) * cols], n_rows: 1, experts: Some((&ids[t * 4..t * 4 + 4], 4, false)) };
                c.run(&mut nv)
            })
            .collect();
        for r in [2usize, 3, 8, 16, 33, 40] {
            let c = Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x[..r * cols], n_rows: r, experts: Some((&ids[..r * 4], 4, false)) };
            let y = c.run(&mut nv);
            for t in 0..r {
                same_bits(&format!("{fmt:?} row {t} of {r}"), &y[t * 4 * rows..(t + 1) * 4 * rows], &alone[t]);
            }
        }
    }
}

#[test]
fn embedding_rows_are_exact() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(6);
    let (rows, cols) = (1000usize, 2304usize);
    let w = random_matrix(QFmt::Q8_0, &mut rng, rows, cols, 1);
    let ids = [0u32, 999, 31, 32, 517, 517];
    let run = |be: &mut dyn Backend| {
        let m = be.load_qmat(QFmt::Q8_0, &w, rows, cols, 1, None).unwrap();
        let y = be.alloc(ids.len() * cols * 4).unwrap();
        be.embed_q(&m, &ids, y.into()).unwrap();
        be.download_f32(y.into(), ids.len() * cols).unwrap()
    };
    let want = run(&mut CpuBackend::new());
    same_bits("embed", &run(&mut nv), &want);
}

/// An expert call of more pairs than one device sort takes (2048): the
/// tensor-core path cuts it into slices of rows; the bits do not change.
#[test]
fn large_expert_call_is_sliced() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(8);
    for fmt in FMTS {
        let (rows, cols, n_mat, n_rows, k) = (64usize, 256usize, 16usize, 300usize, 8usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        let ids = route(&mut rng, n_rows, k, n_mat);
        for per_slot in [false, true] {
            let x = x_for(&mut rng, if per_slot { n_rows * k } else { n_rows }, cols);
            let c = Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x, n_rows, experts: Some((&ids, k, per_slot)) };
            let want = c.reference();
            for kk in [QKernels::Mma, QKernels::Auto] {
                nv.set_q_kernels(kk);
                same_bits(&format!("{fmt:?} {n_rows} rows per_slot={per_slot} {kk:?}"), &c.run(&mut nv), &want);
            }
            nv.set_q_kernels(QKernels::Auto);
        }
    }
}

/// Several products in one call (an attention layer's projections: three
/// share an input, two have their own): every result is the bits of the
/// host definition, at the row counts of each kernel family.
#[test]
fn many_products_in_one_call() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(9);
    for fmt in FMTS {
        let cols = 384;
        let shapes = [100usize, 64, 7, 33, 96, 40];
        let ws: Vec<Vec<u8>> = shapes.iter().map(|&r| random_matrix(fmt, &mut rng, r, cols, 1)).collect();
        for n in [1usize, 2, 3, 16, 30] {
            let xs: Vec<Vec<f32>> = (0..3).map(|_| x_for(&mut rng, n, cols)).collect();
            // product j reads input [0, 0, 0, 1, 2, 0][j]
            let which = [0usize, 0, 0, 1, 2, 0];
            let mats: Vec<_> = ws.iter().zip(&shapes).map(|(w, &r)| nv.load_qmat(fmt, w, r, cols, 1, None).unwrap()).collect();
            let bxs: Vec<_> = xs.iter().map(|x| nv.alloc_f32(x).unwrap()).collect();
            let bys: Vec<_> = shapes.iter().map(|&r| nv.alloc(n * r * 4).unwrap()).collect();
            let ops: Vec<decodrs_gpu::QLinear> = (0..shapes.len()).map(|j| decodrs_gpu::QLinear { w: mats[j], x: bxs[which[j]].into(), y: bys[j].into() }).collect();
            nv.linear_q_many(&ops, n).unwrap();
            for j in 0..shapes.len() {
                let got = nv.download_f32(bys[j].into(), n * shapes[j]).unwrap();
                let pairs: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
                let want = decodrs_gpu::qmat::arith::reference(fmt, &ws[j], shapes[j], cols, None, &xs[which[j]], &pairs);
                same_bits(&format!("{fmt:?} n={n} product {j}"), &got, &want);
            }
            for b in mats.iter().map(|m| m.buf).chain(bxs).chain(bys) {
                nv.free(b).unwrap();
            }
        }
    }
}
