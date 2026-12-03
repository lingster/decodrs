//! `ink_experts_situ` (the expert gate+up product with the SITU epilogue)
//! against the unfused pair `linear_q_experts` + `ink_situ` on the same
//! device, bit for bit: both formats, the model's shape and a small one,
//! row counts on both sides of the few-row / tensor-core switch, with and
//! without the tanh on the up half.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::ink::InklingOps;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::Backend;
use common::qmat::same_bits;

#[allow(clippy::too_many_arguments)]
fn run(nv: &mut NvBackend, fmt: QFmt, w: &[u8], rows: usize, cols: usize, n_mat: usize, x: &[f32], ids: &[u32], k: usize, n: usize, beta: f32, lbeta: f32) -> (Vec<f32>, Vec<f32>) {
    let scale: Vec<f32> = (0..n_mat).map(|i| 0.75 + 0.01 * i as f32).collect();
    let m = nv.load_qmat(fmt, w, rows, cols, n_mat, Some(&scale)).unwrap();
    let bx = nv.alloc_f32(x).unwrap();
    let bi = nv.alloc(ids.len() * 4).unwrap();
    nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let gu = nv.alloc(n * k * rows * 4).unwrap();
    let (a0, a1) = (nv.alloc(n * k * rows / 2 * 4).unwrap(), nv.alloc(n * k * rows / 2 * 4).unwrap());
    nv.linear_q_experts(&m, bx.into(), false, bi.into(), k, gu.into(), n).unwrap();
    nv.ink_situ(gu.into(), a0.into(), n * k, rows / 2, beta, lbeta).unwrap();
    nv.ink_experts_situ(&m, bx.into(), bi.into(), k, a1.into(), n, beta, lbeta).unwrap();
    let r = (nv.download_f32(a0.into(), n * k * rows / 2).unwrap(), nv.download_f32(a1.into(), n * k * rows / 2).unwrap());
    for b in [m.buf, m.scale.unwrap(), bx, bi, gu, a0, a1] {
        nv.free(b).unwrap();
    }
    r
}

fn route(rng: &mut Rng, n: usize, k: usize, n_mat: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    for _ in 0..n {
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
fn fused_situ_equals_the_unfused_pair() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(41);
    for fmt in [QFmt::Q8_0, QFmt::Nvfp4] {
        for &(rows, cols, n_mat, k) in &[(128usize, 256usize, 6usize, 3usize), (2304, 2304, 128, 8)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
            for n in [1usize, 2, 3, 8, 16, 33] {
                let x = rng.normals(n * cols, 1.0);
                let ids = route(&mut rng, n, k, n_mat);
                for (beta, lbeta) in [(4.0f32, 25.0f32), (4.0, 0.0)] {
                    let (want, got) = run(&mut nv, fmt, &w, rows, cols, n_mat, &x, &ids, k, n, beta, lbeta);
                    same_bits(&format!("{fmt:?} {rows}x{cols} n={n} lbeta={lbeta}"), &got, &want);
                }
            }
        }
    }
}
