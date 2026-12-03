//! Shared helpers for the GPU-vs-CPU op tests.
#![allow(dead_code)]

pub mod qfmt;
pub mod qmat;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;

/// The pair of backends under comparison, or `None` (test is skipped, not
/// failed) when no NVIDIA device is usable.
pub fn backends() -> Option<(CpuBackend, NvBackend)> {
    // the tests share one GPU; serialise context creation a little
    let nv = NvBackend::try_new()?;
    Some((CpuBackend::new(), nv))
}

/// Largest |a-b| / (atol + rtol*|b|); <= 1 means within tolerance.
pub fn worst(a: &[f32], b: &[f32], rtol: f32, atol: f32) -> (f32, usize) {
    assert_eq!(a.len(), b.len());
    let mut w = 0f32;
    let mut wi = 0;
    for i in 0..a.len() {
        if a[i].is_nan() != b[i].is_nan() {
            return (f32::INFINITY, i);
        }
        let e = (a[i] - b[i]).abs() / (atol + rtol * b[i].abs());
        if e > w {
            w = e;
            wi = i;
        }
    }
    (w, wi)
}

/// Assert `got` matches `want` within `|d| <= atol + rtol*|want|`.
pub fn assert_close(what: &str, got: &[f32], want: &[f32], rtol: f32, atol: f32) {
    let (w, i) = worst(got, want, rtol, atol);
    assert!(
        w <= 1.0,
        "{}: mismatch at {}: got {} want {} (err {:.3e}, {:.2}x tolerance; n = {})",
        what,
        i,
        got[i],
        want[i],
        (got[i] - want[i]).abs(),
        w,
        got.len()
    );
}

/// Root-mean-square of a slice (for scale-relative tolerances).
pub fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / v.len().max(1) as f64).sqrt() as f32
}

/// Run `f` on both backends and return (cpu result, gpu result).
pub fn both<T>(cpu: &mut CpuBackend, nv: &mut NvBackend, mut f: impl FnMut(&mut dyn Backend) -> T) -> (T, T) {
    let a = f(cpu);
    let b = f(nv);
    (a, b)
}
