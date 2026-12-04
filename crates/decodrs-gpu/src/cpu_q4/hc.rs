//! The glue ops of the mixer on quantized projections on the CPU backend:
//! the norm half and the gate / mean half of `q4_mix_impl`, and the scaling
//! between the products.

use super::super::ink::math::{rms_inplace, sigmoid};
use super::silu;
use crate::cpu::CpuBackend;
use crate::q4::{Q4HcLo, Q4HcPost, Q4HcPre};
use crate::Result;

impl CpuBackend {
    pub(crate) fn q4_hc_pre_impl(&mut self, a: &Q4HcPre) -> Result<()> {
        let (nr, n, hc) = (a.n_rows, a.n, a.hc);
        let w = hc * n;
        let mut res = self.rd(a.res, nr * w)?;
        if let Some(add) = &a.add {
            self.q4_combine(&mut res, add, nr, n, hc)?;
            self.wr(a.res, &res)?;
        }
        let gamma = self.rd(a.norm, w)?;
        for xr in res.chunks_exact_mut(w) {
            for (s, xs) in xr.chunks_exact_mut(n).enumerate() {
                rms_inplace(xs, a.eps, Some(&gamma[s * n..(s + 1) * n]));
            }
        }
        self.wr(a.xn, &res)
    }

    pub(crate) fn q4_hc_lo_impl(&mut self, a: &Q4HcLo) -> Result<()> {
        let inv = 1.0 / a.hc as f32;
        let mut lo = self.rd(a.lo, a.n_rows * a.rank)?;
        lo.iter_mut().for_each(|v| *v = silu(*v * inv));
        self.wr(a.lo, &lo)?;
        if let Some(v) = a.inj {
            let mut inj = self.rd(v, a.n_rows * a.hc)?;
            inj.iter_mut().for_each(|x| *x *= inv);
            self.wr(v, &inj)?;
        }
        Ok(())
    }

    pub(crate) fn q4_hc_post_impl(&mut self, a: &Q4HcPost) -> Result<()> {
        let (nr, n, hc) = (a.n_rows, a.n, a.hc);
        let (xn, g) = (self.rd(a.xn, nr * hc * n)?, self.rd(a.g, nr * hc * n)?);
        let inv = 1.0 / hc as f32;
        let mut cur = vec![0.0f32; nr * n];
        for (t, c) in cur.chunks_exact_mut(n).enumerate() {
            for s in 0..hc {
                let o = (t * hc + s) * n;
                for i in 0..n {
                    c[i] += xn[o + i] * sigmoid(g[o + i]);
                }
            }
            c.iter_mut().for_each(|v| *v *= inv);
        }
        self.wr(a.cur, &cur)
    }
}
