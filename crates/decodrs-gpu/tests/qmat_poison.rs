//! The weight-format kernels added for qwen4exp against stale state: before
//! every call the registers of every SM are filled with NaN
//! (`poison_registers_for_tests`) and every output starts as NaN. A kernel
//! that reads a register or a shared word before writing it, or leaves an
//! output unwritten, gives NaN or different bits here. Awkward shapes
//! (rows not a multiple of 32, few groups, 1..40 rows) leave lanes, warps
//! and pairs without work.
mod common;
use common::qfmt::{route, x_for};
use common::qmat::same_bits;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{arith, random_matrix, QFmt};
use decodrs_gpu::{Backend, Buf};

/// Formats whose kernels this file covers (of the existing formats, their
/// new GLU kernels).
const FMTS: [QFmt; decodrs_gpu::qmat::ALL.len()] = decodrs_gpu::qmat::ALL;

fn nan_buf(nv: &mut NvBackend, n: usize) -> Buf {
    nv.alloc_f32(&vec![f32::NAN; n]).unwrap()
}

fn ids_buf(nv: &mut NvBackend, ids: &[u32]) -> Buf {
    let b = nv.alloc(ids.len() * 4).unwrap();
    nv.upload(b.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    b
}

#[test]
fn products_poisoned() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(31);
    let mut cases = 0;
    for fmt in FMTS {
        for &(rows, cols, n_mat, k) in &[(70usize, 768usize, 6usize, 3usize), (33, 256, 3, 2), (96, 1280, 9, 4)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
            let m = nv.load_qmat(fmt, &w, rows, cols, n_mat, None).unwrap();
            for n in [1usize, 2, 3, 7, 17, 40] {
                let x = x_for(&mut rng, n, cols);
                let ids = route(&mut rng, n, k, n_mat);
                let bx = nv.alloc_f32(&x).unwrap();
                let bi = ids_buf(&mut nv, &ids);
                for kk in [QKernels::Mv, QKernels::Mma] {
                    nv.set_q_kernels(kk);
                    // experts (gate/up kind) against the host definition
                    let pairs: Vec<(usize, usize)> = ids.iter().enumerate().map(|(p, &e)| (p / k, e as usize)).collect();
                    let want = arith::reference(fmt, &w, rows, cols, None, &x, &pairs);
                    let by = nan_buf(&mut nv, n * k * rows);
                    nv.poison_registers_for_tests().unwrap();
                    nv.linear_q_experts(&m, bx.into(), false, bi.into(), k, by.into(), n).unwrap();
                    same_bits(&format!("{fmt:?} {rows}x{cols} n={n} {kk:?} experts"), &nv.download_f32(by.into(), n * k * rows).unwrap(), &want);
                    nv.free(by).unwrap();
                    cases += 1;
                }
                nv.set_q_kernels(QKernels::Auto);
                nv.free(bx).unwrap();
                nv.free(bi).unwrap();
            }
            nv.free(m.buf).unwrap();
        }
    }
    println!("{cases} poisoned product cases");
}

#[test]
fn glu_poisoned() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(32);
    for fmt in FMTS {
        for &(nff, cols, n_mat, k) in &[(64usize, 256usize, 5usize, 3usize), (128, 768, 4, 2)] {
            let gate = random_matrix(fmt, &mut rng, nff, cols, n_mat);
            let up = random_matrix(fmt, &mut rng, nff, cols, n_mat);
            let w = nv.load_qmat_glu(fmt, &gate, &up, nff, cols, n_mat).unwrap();
            for n in [1usize, 2, 3, 9, 40] {
                let x = x_for(&mut rng, n, cols);
                let ids = route(&mut rng, n, k, n_mat);
                let (bx, bi) = (nv.alloc_f32(&x).unwrap(), ids_buf(&mut nv, &ids));
                let clean = nan_buf(&mut nv, n * k * nff);
                nv.linear_q_experts_glu(&w, bx.into(), bi.into(), k, clean.into(), n).unwrap();
                let want = nv.download_f32(clean.into(), n * k * nff).unwrap();
                assert!(want.iter().all(|v| v.is_finite()), "{fmt:?} glu n={n}: non-finite without poison");
                let by = nan_buf(&mut nv, n * k * nff);
                nv.poison_registers_for_tests().unwrap();
                nv.linear_q_experts_glu(&w, bx.into(), bi.into(), k, by.into(), n).unwrap();
                same_bits(&format!("{fmt:?} glu {nff}x{cols} n={n}"), &nv.download_f32(by.into(), n * k * nff).unwrap(), &want);
                for b in [bx, bi, clean, by] {
                    nv.free(b).unwrap();
                }
            }
            nv.free(w.buf).unwrap();
        }
    }
}

/// Wide dense calls (64-pair tensor-core tiles) poisoned: the bits of the
/// host definition.
#[test]
fn wide_dense_poisoned() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(34);
    for fmt in FMTS {
        let (rows, cols) = (200usize, 512usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, 1);
        let m = nv.load_qmat(fmt, &w, rows, cols, 1, None).unwrap();
        for n in [64usize, 100] {
            let x = x_for(&mut rng, n, cols);
            let bx = nv.alloc_f32(&x).unwrap();
            let pairs: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
            let want = arith::reference(fmt, &w, rows, cols, None, &x, &pairs);
            let by = nan_buf(&mut nv, n * rows);
            nv.poison_registers_for_tests().unwrap();
            nv.linear_q(&m, bx.into(), by.into(), n).unwrap();
            same_bits(&format!("{fmt:?} wide {rows}x{cols} n={n}"), &nv.download_f32(by.into(), n * rows).unwrap(), &want);
            nv.free(bx).unwrap();
            nv.free(by).unwrap();
        }
        nv.free(m.buf).unwrap();
    }
}
