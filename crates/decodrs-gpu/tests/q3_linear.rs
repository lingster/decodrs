//! `Qwen3Ops::q3_linear` on the NVIDIA backend against the CPU definition:
//! 16-bit (BF16, F16) and Q8_0 matrices, plain and GLU, with and without the
//! fused norm and the residual add, at row counts from 1 to 300; and a row's
//! bits alone against the same row in a call of many rows.
//!
//! Tolerance: |d| <= 2e-3 * rms(want) + 1e-3 |want|. Both round the input
//! to the matrix's type (16-bit) or to int8 per 32 (Q8_0) the same way up
//! to the norm's last bit; they differ in summation order (f64 on the CPU,
//! f32 on the device), ~1e-6 relative over 3072 terms. The bound is loose
//! enough for an input that rounds differently after a one-ulp norm
//! difference (one bf16 ulp of one input: 2^-8 of one term) and catches any
//! wrong row, column, half or epilogue (errors of the order of rms).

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
    let a = Q3Linear { w: &m, x: bx.into(), n_rows: n, norm: c.norm.then_some(bn.into()), eps: 1e-6, add: c.add, y: by.into(), tmp: tmp.into() };
    be.q3_linear(&a).unwrap();
    be.download_f32(by.into(), n * c.rows).unwrap()
}

fn check(c: Case) {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut full = Vec::new();
    for n in [1, 5, 64, 300] {
        let (want, got) = (run(&mut cpu, &c, n, 7), run(&mut nv, &c, n, 7));
        let scale = rms(&want);
        let (mut worst, mut at) = (0f32, 0);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let e = (g - w).abs() / (2e-3 * scale + 1e-3 * w.abs());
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
    let a = Q3Linear { w: &m, x: bx.into(), n_rows: 1, norm: c.norm.then_some(bn.into()), eps: 1e-6, add: c.add, y: by.into(), tmp: tmp.into() };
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
