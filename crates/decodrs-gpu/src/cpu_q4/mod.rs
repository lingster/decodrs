//! [`Qwen4Ops`] on [`CpuBackend`]: plain loops, the definition of correct
//! for the device kernels. This file: the row-independent ops (mixer with
//! combine, router); [`seq`]: n-gram block and GDN; [`attn`]: attention
//! prep, pool selection, attention.

mod attn;
mod dflash;
mod hc;
mod seq;

use super::CpuBackend;
use super::ink::math::{dot64, matvec, rms_inplace, sigmoid};
use crate::q4::{
    DFlashAttn, DFlashCapFeat, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16, InkDense, Q4Add, Q4Attn, Q4AttnPrep, Q4Gdn, Q4HcLo, Q4HcPost, Q4HcPre, Q4Mix, Q4Out, Q4Ple,
    Q4Router, Q4Select, Qwen4Ops,
};
use crate::{Error, Result};

/// The mixer's projection definition: the tensor-core one — the weights of
/// the down, inject and up products rounded to f16, their activation
/// operands (`xn`, `silu(lo / hc)`) as two f16 parts ([`mix_tc_round2`];
/// [`mix_p1`]), then exact products summed (in f64 here; f32 mma sums on the
/// device, high part then low part per chunk). Rounding: nearest even,
/// subnormals kept. `DECODRS_Q4_MIX_P1=0`: single f16 activations;
/// `DECODRS_Q4_MIX_F32=1`: the earlier f32 definition (no rounding).
pub fn mix_tc_round(x: f32) -> f32 {
    crate::host::f16_to_f32(crate::host::f32_to_f16(x))
}

/// The two-part ("P1") activation operand: `hi = f16(x)`, `lo = f16(x - hi)`
/// (both round to nearest even, subnormals kept), held as `hi + lo` (exact
/// in f32). The device runs the high part's mma, then the low part's, into
/// the same accumulator.
pub fn mix_tc_round2(x: f32) -> f32 {
    let hi = mix_tc_round(x);
    hi + mix_tc_round(x - hi)
}

/// The mixer's definition (PM decision 2026-12-04): the activation operands
/// (`xn` into down and inject, `silu(lo / hc)` into up) in two f16 parts,
/// weights f16, on the CPU definition and the device kernels alike.
/// `DECODRS_Q4_MIX_P1=0`: the earlier single-f16 operands ("P2"), kept for
/// comparison (with `DECODRS_Q4_MIX_F32=1`, the f32 one, CPU only).
pub fn mix_p1() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4_MIX_P1").map(|v| v != "0").unwrap_or(true))
}

/// (weight rounding, activation rounding) of the mixer's definition.
fn mix_rounding() -> (fn(f32) -> f32, fn(f32) -> f32) {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *V.get_or_init(|| std::env::var("DECODRS_Q4_MIX_F32").is_ok_and(|v| v == "1")) {
        (|x| x, |x| x)
    } else if mix_p1() {
        (mix_tc_round, mix_tc_round2)
    } else {
        (mix_tc_round, mix_tc_round)
    }
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl CpuBackend {
    /// The block output a combine adds, `[R][n]`.
    fn q4_out(&self, o: &Q4Out, n_rows: usize, n: usize) -> Result<Vec<f32>> {
        match *o {
            Q4Out::Plain(v) => self.rd(v, n_rows * n),
            Q4Out::Moe { src, wts, k, shared, sgate } => {
                let (src, wts) = (self.rd(src, n_rows * k * n)?, self.rd(wts, n_rows * k)?);
                let (shared, sgate) = (self.rd(shared, n_rows * n)?, self.rd(sgate, n_rows)?);
                let mut out = vec![0.0f32; n_rows * n];
                for (t, o) in out.chunks_exact_mut(n).enumerate() {
                    for j in 0..k {
                        let w = wts[t * k + j];
                        o.iter_mut().zip(&src[(t * k + j) * n..][..n]).for_each(|(o, &v)| *o += v * w);
                    }
                    let g = sgate[t];
                    o.iter_mut().zip(&shared[t * n..][..n]).for_each(|(o, &v)| *o += v * g);
                }
                Ok(out)
            }
        }
    }

    /// `res[t][s] += out[t] * 2 sigmoid(inj[t][s])`.
    pub(crate) fn q4_combine(&self, res: &mut [f32], add: &Q4Add, nr: usize, n: usize, hc: usize) -> Result<()> {
        let out = self.q4_out(&add.out, nr, n)?;
        let inj = self.rd(add.inj, nr * hc)?;
        for t in 0..nr {
            for s in 0..hc {
                let g = 2.0 * sigmoid(inj[t * hc + s]);
                res[(t * hc + s) * n..][..n].iter_mut().zip(&out[t * n..][..n]).for_each(|(r, &o)| *r += o * g);
            }
        }
        Ok(())
    }

    fn q4_mix_impl(&mut self, a: &Q4Mix) -> Result<()> {
        let (nr, n, hc, rank) = (a.n_rows, a.n, a.hc, a.rank);
        let w = hc * n;
        let mut res = self.rd(a.res, nr * w)?;
        if let Some(add) = &a.add {
            self.q4_combine(&mut res, add, nr, n, hc)?;
            self.wr(a.res, &res)?;
        }
        let gamma = self.rd(a.norm, w)?;
        // the projections' operands as the tensor-core definition holds them
        // (mix_tc_round); identity under the f32 definition
        let (rnd_w, rnd) = mix_rounding();
        let wr = |v: Vec<f32>| v.into_iter().map(rnd_w).collect::<Vec<f32>>();
        let down = wr(self.rd_dense(a.down, a.dtype, rank * w)?);
        let up = wr(self.rd_dense(a.up, a.dtype, w * rank)?);
        let inject = match a.inject {
            Some(v) => Some(wr(self.rd_dense(v, a.dtype, hc * w)?)),
            None => None,
        };
        let inv = 1.0 / hc as f32;
        let mut cur = vec![0.0f32; nr * n];
        let mut inj = vec![0.0f32; nr * hc];
        for t in 0..nr {
            let mut xn = res[t * w..(t + 1) * w].to_vec();
            for (s, xs) in xn.chunks_exact_mut(n).enumerate() {
                rms_inplace(xs, a.eps, Some(&gamma[s * n..(s + 1) * n]));
            }
            let xr: Vec<f32> = xn.iter().map(|&v| rnd(v)).collect();
            let mut lo = matvec(&down, &xr, rank);
            lo.iter_mut().for_each(|v| *v = rnd(silu(*v * inv)));
            let g = matvec(&up, &lo, w);
            let c = &mut cur[t * n..(t + 1) * n];
            for s in 0..hc {
                for i in 0..n {
                    c[i] += xn[s * n + i] * sigmoid(g[s * n + i]);
                }
            }
            c.iter_mut().for_each(|v| *v *= inv);
            if let Some(m) = &inject {
                for s in 0..hc {
                    inj[t * hc + s] = dot64(&m[s * w..(s + 1) * w], &xr) * inv;
                }
            }
        }
        self.wr(a.cur, &cur)?;
        if inject.is_some() {
            self.wr(a.inj, &inj)?;
        }
        Ok(())
    }

    fn q4_router_impl(&mut self, a: &Q4Router) -> Result<()> {
        if a.k == 0 || a.k > a.n_exp {
            return Err(Error::Shape(format!("q4_router: top {} of {}", a.k, a.n_exp)));
        }
        let (nr, cols, ne, k) = (a.n_rows, a.cols, a.n_exp, a.k);
        let w = self.rd_dense(a.w, a.dtype, ne * cols)?;
        let sh = self.rd_dense(a.shared, a.dtype, cols)?;
        let x = self.rd(a.x, nr * cols)?;
        let (mut ids, mut wts, mut sg) = (Vec::with_capacity(nr * k), Vec::with_capacity(nr * k), Vec::with_capacity(nr));
        for xr in x.chunks_exact(cols) {
            let l = matvec(&w, xr, ne);
            let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = l.iter().map(|&v| (v - max).exp()).collect();
            let inv = 1.0 / e.iter().sum::<f32>();
            let p: Vec<f32> = e.iter().map(|&v| v * inv).collect();
            let mut idx: Vec<usize> = (0..ne).collect();
            idx.sort_by(|&i, &j| p[j].total_cmp(&p[i]).then(i.cmp(&j)));
            idx.truncate(k);
            let sum = idx.iter().map(|&i| p[i]).sum::<f32>().max(6.103_515_6e-5);
            ids.extend(idx.iter().map(|&i| i as u32));
            wts.extend(idx.iter().map(|&i| p[i] / sum));
            sg.push(sigmoid(dot64(&sh, xr)));
        }
        self.wr_u32(a.ids, &ids)?;
        self.wr(a.wts, &wts)?;
        self.wr(a.sgate, &sg)
    }
}

impl Qwen4Ops for CpuBackend {
    fn q4_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        ops.iter().try_for_each(|o| self.small_impl(o, n_rows))
    }
    fn q4_mix(&mut self, a: &Q4Mix) -> Result<()> {
        self.q4_mix_impl(a)
    }
    fn q4_router(&mut self, a: &Q4Router) -> Result<()> {
        self.q4_router_impl(a)
    }
    fn q4_hc_pre(&mut self, a: &Q4HcPre) -> Result<()> {
        self.q4_hc_pre_impl(a)
    }
    fn q4_hc_lo(&mut self, a: &Q4HcLo) -> Result<()> {
        self.q4_hc_lo_impl(a)
    }
    fn q4_hc_post(&mut self, a: &Q4HcPost) -> Result<()> {
        self.q4_hc_post_impl(a)
    }
    fn q4_ple(&mut self, a: &Q4Ple) -> Result<()> {
        self.q4_ple_impl(a)
    }
    fn q4_gdn(&mut self, a: &Q4Gdn) -> Result<()> {
        self.q4_gdn_impl(a)
    }
    fn q4_attn_prep(&mut self, a: &Q4AttnPrep) -> Result<()> {
        self.q4_attn_prep_impl(a)
    }
    fn q4_select(&mut self, a: &Q4Select) -> Result<()> {
        self.q4_select_impl(a)
    }
    fn q4_attention(&mut self, a: &Q4Attn) -> Result<()> {
        self.q4_attention_impl(a)
    }
    fn dflash_rms_norm(&mut self, a: &DFlashRmsNorm) -> Result<()> {
        self.dflash_rms_norm_impl(a)
    }
    fn dflash_grouped_conv(&mut self, a: &DFlashConv) -> Result<()> {
        self.dflash_grouped_conv_impl(a)
    }
    fn dflash_kv_write(&mut self, a: &DFlashKvWrite) -> Result<()> {
        self.dflash_kv_write_impl(a)
    }
    fn dflash_qkv_prep(&mut self, a: &DFlashQkvPrep) -> Result<()> {
        self.dflash_qkv_prep_impl(a)
    }
    fn dflash_attn(&mut self, a: &DFlashAttn) -> Result<()> {
        self.dflash_attn_impl(a)
    }
    fn dflash_topk16_part(&mut self, a: &DFlashTopk16) -> Result<()> {
        self.dflash_topk16_part_impl(a)
    }
    fn dflash_cap_feat(&mut self, a: &DFlashCapFeat) -> Result<()> {
        self.dflash_cap_feat_impl(a)
    }
}
