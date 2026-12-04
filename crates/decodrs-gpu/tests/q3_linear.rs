//! `Qwen3Ops::q3_linear` on the NVIDIA backend against the CPU definition:
//! 16-bit (BF16, F16) and Q8_0 matrices, plain and GLU, with and without the
//! fused norm and the residual add, at row counts from 1 to 300; and a row's
//! bits alone against the same row in a call of many rows.
//!
//! Tolerance: |d| <= tol * rms(want) + 1e-5 |want|, tol = 5e-4 for 16-bit
//! matrices without the fused norm, 3e-3 with it and for Q8_0. Both sides round the input to the matrix's type
//! (16-bit) or to int8 per 32 (Q8_0) the same way, up to the norm's last bit;
//! they differ in summation order (f64 on the CPU, f32 on the device), ~1e-6
//! relative over 3072 terms. A one-ulp norm difference can round one input
//! element to the neighbouring bf16 (2^-8 of one term, ~1e-4 of rms at K =
//! 1024; a GLU product multiplies two such errors' carriers, measured up to
//! 2e-3 of rms with 300 rows): the bounds allow that and catch any wrong row,
//! column, half or epilogue (errors of the order of rms). Without the norm
//! the measured worst is 0.07 of the 5e-4 bound. Row counts cover
//! every tile variant (s: <= 16 rows, m, l) and ragged edges (rows not a
//! multiple of 16, columns not a multiple of the tile).

mod common;

use common::{backends, rms};
use decodrs_gpu::host::{f32_to_bf16, f32_to_f16, Rng};
use decodrs_gpu::q3::{Q3Linear, Q3Mat, Qwen3Ops};
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, DType};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Half(DType),
    Q8,
}

struct Case {
    kind: Kind,
    rows: usize,
    cols: usize,
    glu: bool,
    norm: bool,
    add: bool,
}

/// Matrix bytes (one part, or gate and up), x, norm weight, residual.
fn inputs(c: &Case, n: usize, seed: u64) -> (Vec<Vec<u8>>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let parts = if c.glu { 2 } else { 1 };
    let w = (0..parts)
        .map(|_| match c.kind {
            Kind::Half(dt) => rng.normals(c.rows * c.cols, 0.05).iter().flat_map(|&v| if dt == DType::BF16 { f32_to_bf16(v) } else { f32_to_f16(v) }.to_le_bytes()).collect(),
            Kind::Q8 => random_matrix(QFmt::Q8_0, &mut rng, c.rows, c.cols, 1),
        })
        .collect();
    let x = rng.normals(n * c.cols, 2.0);
    let nw: Vec<f32> = rng.normals(c.cols, 0.3).iter().map(|v| 1.0 + v).collect();
    let res = rng.normals(n * c.rows, 1.0);
    (w, x, nw, res)
}

fn run<B: Qwen3Ops>(be: &mut B, c: &Case, n: usize, seed: u64) -> Vec<f32> {
    let (w, x, nw, res) = inputs(c, n, seed);
    let m = match c.kind {
        Kind::Half(dt) => Q3Mat::Half(be.q3_load_half(dt, &w.iter().map(|p| p.as_slice()).collect::<Vec<_>>(), c.cols, c.glu).unwrap()),
        Kind::Q8 => {
            let q: Vec<_> = w.iter().map(|p| be.load_qmat(QFmt::Q8_0, p, c.rows, c.cols, 1, None).unwrap()).collect();
            if c.glu {
                Q3Mat::Q8Glu(q[0], q[1])
            } else {
                Q3Mat::Q8(q[0])
            }
        }
    };
    let (bx, bn) = (be.alloc_f32(&x).unwrap(), be.alloc_f32(&nw).unwrap());
    let by = be.alloc_f32(&res).unwrap();
    let tmp = be.alloc(m.tmp_floats(n, c.norm, c.add).max(4) * 4).unwrap();
    let a = Q3Linear { w: &m, x: bx.into(), n_rows: n, norm: c.norm.then_some(bn.into()), eps: 1e-6, add: c.add, y: by.into(), tmp: tmp.into(), y_carried: false, x_carried: false };
    be.q3_linear(&a).unwrap();
    be.download_f32(by.into(), n * c.rows).unwrap()
}

fn check(c: Case) {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut full = Vec::new();
    let tol = if c.kind == Kind::Q8 || c.norm { 3e-3 } else { 5e-4 };
    for n in [1, 5, 17, 40, 64, 100, 300] {
        let (want, got) = (run(&mut cpu, &c, n, 7), run(&mut nv, &c, n, 7));
        let scale = rms(&want);
        let (mut worst, mut at) = (0f32, 0);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let e = (g - w).abs() / (tol * scale + 1e-5 * w.abs());
            if e > worst || e.is_nan() {
                (worst, at) = (e, i);
            }
        }
        eprintln!("{:?} {}x{} glu {} norm {} add {} rows {n}: worst {worst:.3} of tolerance", c.kind, c.rows, c.cols, c.glu, c.norm, c.add);
        assert!(worst <= 1.0, "rows {n}: element {at}: got {} want {}", got[at], want[at]);
        if n == 300 {
            full = got;
        }
    }
    // the first row of the 300-row call alone: the same bits
    let (w, x, nw, res) = inputs(&c, 300, 7);
    let _ = (w, nw);
    let one = Case { ..c };
    let alone = run_row0(&mut nv, &one, &x, &res);
    assert!(alone == full[..c.rows], "{:?}: row 0 alone differs from row 0 of 300", one.kind);
}

/// Row 0 of the 300-row inputs, alone.
fn run_row0<B: Qwen3Ops>(be: &mut B, c: &Case, x300: &[f32], res300: &[f32]) -> Vec<f32> {
    // same seed, so the same matrix and norm weight; row 0 of x and res
    let (w, _, nw, _) = inputs(c, 300, 7);
    let m = match c.kind {
        Kind::Half(dt) => Q3Mat::Half(be.q3_load_half(dt, &w.iter().map(|p| p.as_slice()).collect::<Vec<_>>(), c.cols, c.glu).unwrap()),
        Kind::Q8 => {
            let q: Vec<_> = w.iter().map(|p| be.load_qmat(QFmt::Q8_0, p, c.rows, c.cols, 1, None).unwrap()).collect();
            if c.glu {
                Q3Mat::Q8Glu(q[0], q[1])
            } else {
                Q3Mat::Q8(q[0])
            }
        }
    };
    let (bx, bn, by) = (be.alloc_f32(&x300[..c.cols]).unwrap(), be.alloc_f32(&nw).unwrap(), be.alloc_f32(&res300[..c.rows]).unwrap());
    let tmp = be.alloc(m.tmp_floats(1, c.norm, c.add).max(4) * 4).unwrap();
    let a = Q3Linear { w: &m, x: bx.into(), n_rows: 1, norm: c.norm.then_some(bn.into()), eps: 1e-6, add: c.add, y: by.into(), tmp: tmp.into(), y_carried: false, x_carried: false };
    be.q3_linear(&a).unwrap();
    be.download_f32(by.into(), c.rows).unwrap()
}

#[test]
fn bf16_qkv_with_norm() {
    check(Case { kind: Kind::Half(DType::BF16), rows: 4096, cols: 1024, glu: false, norm: true, add: false });
}

#[test]
fn bf16_out_add() {
    check(Case { kind: Kind::Half(DType::BF16), rows: 1024, cols: 2048, glu: false, norm: false, add: true });
}

#[test]
fn bf16_glu_with_norm() {
    check(Case { kind: Kind::Half(DType::BF16), rows: 3072, cols: 1024, glu: true, norm: true, add: false });
}

#[test]
fn f16_down_add() {
    check(Case { kind: Kind::Half(DType::F16), rows: 1024, cols: 3072, glu: false, norm: false, add: true });
}

#[test]
fn bf16_ragged_columns() {
    check(Case { kind: Kind::Half(DType::BF16), rows: 520, cols: 1024, glu: false, norm: false, add: false });
}

#[test]
fn bf16_ragged_glu_add() {
    check(Case { kind: Kind::Half(DType::BF16), rows: 200, cols: 2048, glu: true, norm: true, add: true });
}

#[test]
fn f16_qkv_with_norm() {
    check(Case { kind: Kind::Half(DType::F16), rows: 4096, cols: 1024, glu: false, norm: true, add: false });
}

#[test]
fn q8_qkv_with_norm() {
    check(Case { kind: Kind::Q8, rows: 4096, cols: 1024, glu: false, norm: true, add: false });
}

#[test]
fn q8_glu_with_norm() {
    check(Case { kind: Kind::Q8, rows: 3072, cols: 1024, glu: true, norm: true, add: false });
}

#[test]
fn q8_down_add() {
    check(Case { kind: Kind::Q8, rows: 1024, cols: 3072, glu: false, norm: false, add: true });
}


/// Every tile variant (forced with `DECODRS_Q3_GEMM`), with and without the
/// fused input path (`DECODRS_Q3_FUSE`) and the K segments split over CTAs
/// (`DECODRS_Q3_SPLIT`), gives the same bits for every row,
/// plain and GLU, rows and columns not multiples of a tile.
/// (Setting the variable affects other tests of this process only in which
/// variant serves them, which by this test changes nothing.)
#[test]
fn every_variant_same_bits() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    for c in [
        Case { kind: Kind::Half(DType::BF16), rows: 200, cols: 1024, glu: false, norm: true, add: true },
        Case { kind: Kind::Half(DType::BF16), rows: 200, cols: 1024, glu: true, norm: false, add: false },
        Case { kind: Kind::Half(DType::F16), rows: 136, cols: 2048, glu: true, norm: true, add: true },
        // the split variants t2, t3, n2, n3 serve plain products of 2048 and 3072 columns
        Case { kind: Kind::Half(DType::BF16), rows: 100, cols: 3072, glu: false, norm: false, add: true },
        Case { kind: Kind::Half(DType::BF16), rows: 72, cols: 2048, glu: false, norm: true, add: false },
    ] {
        let n = 150;
        let want = run(&mut cpu, &c, n, 11);
        let mut first: Option<Vec<f32>> = None;
        for v in ["t", "s", "n", "w", "m", "l", "t2", "t3", "n2", "n3"] {
            // the fused input path (where the variant has one) and q3_xprep + GEMM;
            // K segments split over CTAs (where the product allows it) and not
            for (fuse, split) in [("0", "0"), ("1", "0"), ("0", "1")] {
                std::env::set_var("DECODRS_Q3_GEMM", v);
                std::env::set_var("DECODRS_Q3_FUSE", fuse);
                std::env::set_var("DECODRS_Q3_SPLIT", split);
                let got = run(&mut nv, &c, n, 11);
                std::env::remove_var("DECODRS_Q3_GEMM");
                std::env::remove_var("DECODRS_Q3_FUSE");
                std::env::remove_var("DECODRS_Q3_SPLIT");
                let scale = rms(&want);
                let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs() / (3e-3 * scale + 1e-5 * w.abs())).fold(0f32, f32::max);
                assert!(worst <= 1.0, "variant {v} fuse {fuse} split {split}: {worst} of tolerance");
                match &first {
                    None => first = Some(got),
                    Some(f) => assert!(*f == got, "variant {v} fuse {fuse} split {split} differs from variant t unfused ({:?} {}x{} glu {})", c.kind, c.rows, c.cols, c.glu),
                }
            }
        }
    }
}
