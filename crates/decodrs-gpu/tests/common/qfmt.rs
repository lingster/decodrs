//! Helpers of the per-format weight tests (Q2_0, the K family, ...): every
//! kernel choice against the host definition, inputs with awkward blocks,
//! routes, and the gate/up GLU run three ways.
#![allow(dead_code)]

use super::qmat::{same_bits, within, Case};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{glu_rows, Backend};

/// Every kernel choice gives the host definition's bits; the CPU backend
/// (exact f32) is within the activation-rounding bound. `cpu`: run that
/// comparison (slow on large shapes).
pub fn check(nv: &mut NvBackend, c: &Case, what: &str, cpu: bool) {
    let mut first: Option<Vec<f32>> = None;
    for k in [QKernels::Mv, QKernels::Mma, QKernels::Auto] {
        nv.set_q_kernels(k);
        let got = c.run(nv);
        match &first {
            None => {
                c.check_bits(&format!("{what} {k:?}"), &got);
                first = Some(got);
            }
            Some(f) => same_bits(&format!("{what} {k:?}"), &got, f),
        }
    }
    nv.set_q_kernels(QKernels::Auto);
    if cpu {
        let want = c.run(&mut CpuBackend::new());
        within(&format!("{what} cpu"), first.as_ref().unwrap(), &want, &c.bounds());
    }
}

/// Activations with a zero block, an outlier and a tiny block.
pub fn x_for(rng: &mut Rng, n: usize, cols: usize) -> Vec<f32> {
    let mut x = rng.normals(n * cols, 1.0);
    if x.len() >= 128 {
        x[32..64].iter_mut().for_each(|v| *v = 0.0);
        x[64] = 300.0;
        x[96..128].iter_mut().for_each(|v| *v *= 1e-30);
    }
    x
}

/// `n_rows` rows of `k` distinct experts each.
pub fn route(rng: &mut Rng, n_rows: usize, k: usize, n_mat: usize) -> Vec<u32> {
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

/// A gate/up GLU call: `gate` and `up` stacks on disk (`n_mat x nff x
/// cols`), `x: [n][cols]`, `ids: [n][k]` (`None`: the dense `linear_q_glu`).
pub struct Glu<'a> {
    pub fmt: QFmt,
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub nff: usize,
    pub cols: usize,
    pub n_mat: usize,
    pub x: &'a [f32],
    pub n: usize,
    pub ids: Option<(&'a [u32], usize)>,
}

impl Glu<'_> {
    fn pairs(&self) -> usize {
        self.ids.map_or(self.n, |(_, k)| self.n * k)
    }

    /// (fused op, the unfused product + `glu_rows`, the product itself).
    pub fn run(&self, be: &mut dyn Backend) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let w = be.load_qmat_glu(self.fmt, self.gate, self.up, self.nff, self.cols, self.n_mat).unwrap();
        let bx = be.alloc_f32(self.x).unwrap();
        let np = self.pairs();
        let (gu, a0, a1) = (be.alloc(np * 2 * self.nff * 4).unwrap(), be.alloc(np * self.nff * 4).unwrap(), be.alloc(np * self.nff * 4).unwrap());
        let bi = match self.ids {
            Some((ids, k)) => {
                let bi = be.alloc(ids.len() * 4).unwrap();
                be.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                be.linear_q_experts_glu(&w, bx.into(), bi.into(), k, a0.into(), self.n).unwrap();
                be.linear_q_experts(&w, bx.into(), false, bi.into(), k, gu.into(), self.n).unwrap();
                Some(bi)
            }
            None => {
                be.linear_q_glu(&w, bx.into(), a0.into(), self.n).unwrap();
                be.linear_q(&w, bx.into(), gu.into(), self.n).unwrap();
                None
            }
        };
        glu_rows(be, gu.into(), a1.into(), np, self.nff).unwrap();
        let r = (be.download_f32(a0.into(), np * self.nff).unwrap(), be.download_f32(a1.into(), np * self.nff).unwrap(), be.download_f32(gu.into(), np * 2 * self.nff).unwrap());
        for b in [Some(w.buf), Some(bx), Some(gu), Some(a0), Some(a1), bi].into_iter().flatten() {
            be.free(b).unwrap();
        }
        r
    }

    /// Fused == unfused bit for bit on the device; against the CPU backend
    /// within what the gate/up deviations allow (`|d act| <= 1.1 |u| dg +
    /// |silu(g)| du`, dg and du from the products' own comparison).
    pub fn check(&self, nv: &mut NvBackend, what: &str, cpu: bool) {
        let (fused, unfused, gu) = self.run(nv);
        same_bits(&format!("{what} fused vs unfused"), &fused, &unfused);
        if !cpu {
            return;
        }
        let (cact, _, cgu) = self.run(&mut CpuBackend::new());
        let nff = self.nff;
        for p in 0..self.pairs() {
            for i in 0..nff {
                let (g, u) = (cgu[p * 2 * nff + i], cgu[p * 2 * nff + nff + i]);
                let (dg, du) = ((gu[p * 2 * nff + i] - g).abs(), (gu[p * 2 * nff + nff + i] - u).abs());
                let silu = g / (1.0 + (-g).exp());
                let bound = 1.1 * (u.abs() + du) * dg + (silu.abs() + 1.1 * dg) * du + 1e-6 * (silu * u).abs() + 1e-30;
                let d = (fused[p * nff + i] - cact[p * nff + i]).abs();
                assert!(d <= bound, "{what} cpu: pair {p} i {i}: got {} want {} (|d| {d:.3e} > {bound:.3e})", fused[p * nff + i], cact[p * nff + i]);
            }
        }
    }
}
