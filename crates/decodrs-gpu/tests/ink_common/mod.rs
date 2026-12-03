//! Helpers of the Inkling-2 glue tests (`tests/ink_glue*.rs`): device
//! buffers from host data on any backend, the rows of a pass, and the
//! comparisons.
#![allow(dead_code)]

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::ink::{InkRows, InklingOps};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Buf, View};

/// CPU and NVIDIA backends, or `None` (skip) without a usable device.
pub fn backends() -> Option<(CpuBackend, NvBackend)> {
    Some((CpuBackend::new(), NvBackend::try_new()?))
}

/// Buffers allocated for one run, freed together.
#[derive(Default)]
pub struct Bufs(pub Vec<Buf>);

impl Bufs {
    pub fn f32<B: InklingOps>(&mut self, be: &mut B, v: &[f32]) -> View {
        let b = be.alloc_f32(v).unwrap();
        self.0.push(b);
        b.into()
    }
    pub fn u32<B: InklingOps>(&mut self, be: &mut B, v: &[u32]) -> View {
        let b = be.alloc(v.len().max(1) * 4).unwrap();
        be.upload(b.into(), &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        self.0.push(b);
        b.into()
    }
    pub fn bytes<B: InklingOps>(&mut self, be: &mut B, v: &[u8]) -> View {
        let b = be.alloc(v.len().max(4)).unwrap();
        be.upload(b.into(), v).unwrap();
        self.0.push(b);
        b.into()
    }
    /// `v` with GUARD NaN floats on either side (a read past either end
    /// turns into NaN); the view is 16-byte aligned.
    pub fn guarded<B: InklingOps>(&mut self, be: &mut B, v: &[f32]) -> View {
        let mut all = vec![f32::NAN; v.len() + 2 * GUARD];
        all[GUARD..GUARD + v.len()].copy_from_slice(v);
        self.f32(be, &all).add_f32(GUARD)
    }
    /// `n` NaN floats with guards (an output every element of which must be written).
    pub fn nan_out<B: InklingOps>(&mut self, be: &mut B, n: usize) -> View {
        self.guarded(be, &vec![f32::NAN; n])
    }
    pub fn zeros<B: InklingOps>(&mut self, be: &mut B, n: usize) -> View {
        self.f32(be, &vec![0.0; n.max(1)])
    }
    pub fn free<B: InklingOps>(self, be: &mut B) {
        for b in self.0 {
            be.free(b).unwrap();
        }
    }
}

pub fn get<B: InklingOps>(be: &mut B, v: View, n: usize) -> Vec<f32> {
    be.download_f32(v, n).unwrap()
}

pub fn get_u32<B: InklingOps>(be: &mut B, v: View, n: usize) -> Vec<u32> {
    let mut b = vec![0u8; n * 4];
    be.download(v, &mut b).unwrap();
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The rows of a pass of sequences with `(first position, rows)` each, in
/// order; returns the rows and the host positions.
pub fn rows<B: InklingOps>(be: &mut B, bufs: &mut Bufs, seqs: &[(usize, usize)]) -> InkRows {
    let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
    for (s, &(p0, n)) in seqs.iter().enumerate() {
        span.extend([pos.len() as u32, n as u32]);
        for i in 0..n {
            pos.push((p0 + i) as u32);
            seq.push(s as u32);
        }
    }
    let n_rows = pos.len();
    InkRows {
        n_rows,
        n_seqs: seqs.len(),
        pos: bufs.u32(be, &pos),
        seq: bufs.u32(be, &seq),
        span: bufs.u32(be, &span),
        max_kv: seqs.iter().map(|s| s.0 + s.1).max().unwrap_or(0),
        max_seq_rows: seqs.iter().map(|s| s.1).max().unwrap_or(0),
    }
}

/// Assert `|got - want| <= bound` element-wise.
pub fn assert_bound(what: &str, got: &[f32], want: &[f32], bound: impl Fn(usize) -> f32) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let mut worst = (0.0f32, 0usize);
    for i in 0..got.len() {
        let (d, b) = ((got[i] - want[i]).abs(), bound(i));
        assert!(!(got[i].is_nan() || d > b), "{what}: element {i}: got {} want {} (|d| {d:.3e} > bound {b:.3e})", got[i], want[i]);
        if b > 0.0 && d / b > worst.0 {
            worst = (d / b, i);
        }
    }
    println!("{what}: worst {:.3} of the bound (element {}, n = {})", worst.0, worst.1, got.len());
}

/// Assert relative closeness against the scale of `want`: `|d| <= rtol (|want| + rms(want))`.
pub fn assert_rel(what: &str, got: &[f32], want: &[f32], rtol: f32) {
    let rms = (want.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / want.len().max(1) as f64).sqrt() as f32;
    assert_bound(what, got, want, |i| rtol * (want[i].abs() + rms));
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// NaN floats around a guarded buffer.
pub const GUARD: usize = 64;

/// Row counts every op is tested at.
pub const RS: &[usize] = &[1, 3, 8, 9, 17, 257];
