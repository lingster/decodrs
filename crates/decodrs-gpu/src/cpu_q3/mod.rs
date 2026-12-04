//! [`Qwen3Ops`] on [`CpuBackend`]: plain loops, the definition of correct
//! for the device kernels. [`attn`] holds the sequence-dependent ops.

mod attn;

use super::CpuBackend;
use crate::cpu::ink::math::{dot64, rms_inplace};
use crate::host::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use crate::q3::{HMat, Q3Attn, Q3Linear, Q3Mat, Q3Prep, Qwen3Ops};
use crate::{Backend, DType, Error, Result, View};

/// Round `x` to `dtype` and back (round to nearest even).
pub(crate) fn round_to(dtype: DType, x: f32) -> f32 {
    match dtype {
        DType::F16 => f16_to_f32(f32_to_f16(x)),
        DType::BF16 => bf16_to_f32(f32_to_bf16(x)),
        DType::F32 => x,
    }
}

impl CpuBackend {
    /// `n` values of a 16-bit matrix from element `at` on, as f32.
    fn half_vals(&self, h: &HMat, at: usize, n: usize) -> Result<Vec<f32>> {
        self.rd_dense(h.buf.at(at * 2), h.dtype, n)
    }

    /// `W x` of a plain 16-bit matrix (`rows` rows from row `r0`), the input
    /// rounded to the matrix's type, products summed in f64.
    fn half_product(&self, h: &HMat, r0: usize, rows: usize, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let c = h.cols;
        let w = self.half_vals(h, r0 * c, rows * c)?;
        let xr: Vec<f32> = x.iter().map(|&v| round_to(h.dtype, v)).collect();
        let mut y = vec![0.0f32; n * rows];
        for t in 0..n {
            for r in 0..rows {
                y[t * rows + r] = dot64(&w[r * c..(r + 1) * c], &xr[t * c..(t + 1) * c]);
            }
        }
        Ok(y)
    }

    fn q3_linear_impl(&mut self, a: &Q3Linear) -> Result<()> {
        let (n, c, out) = (a.n_rows, a.w.cols(), a.w.out());
        let mut x = self.rd(a.x, n * c)?;
        if let Some(w) = a.norm {
            let w = self.rd(w, c)?;
            x.chunks_exact_mut(c).for_each(|r| rms_inplace(r, a.eps, Some(&w)));
        }
        let silu = |g: f32| g / (1.0 + (-g).exp());
        let p: Vec<f32> = match a.w {
            Q3Mat::Half(h) if h.glu => {
                let (g, u) = (self.half_product(h, 0, out, &x, n)?, self.half_product(h, out, out, &x, n)?);
                g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect()
            }
            Q3Mat::Half(h) => self.half_product(h, 0, out, &x, n)?,
            Q3Mat::Q8(q) | Q3Mat::Q8Glu(q, _) => {
                // through the backend's own Q8_0 linear (qmat::arith), on a scratch copy of x'
                // the device's activation rounding (int8 per 32 columns), then the exact product
                let qa = crate::qmat::arith::quantize_act(&x, c);
                let xq: Vec<f32> = qa.q.iter().enumerate().map(|(i, &v)| v as f32 * qa.d[i / 32]).collect();
                let xb = self.alloc(n * c * 4)?;
                let yb = self.alloc(n * out * 4 * 2)?;
                self.wr(xb.into(), &xq)?;
                self.linear_q(q, xb.into(), yb.into(), n)?;
                let mut p = self.rd(yb.into(), n * out)?;
                if let Q3Mat::Q8Glu(_, u) = a.w {
                    self.linear_q(u, xb.into(), yb.at(n * out * 4), n)?;
                    let up = self.rd(yb.at(n * out * 4), n * out)?;
                    p.iter_mut().zip(&up).for_each(|(g, &u)| *g = silu(*g) * u);
                }
                self.free(xb)?;
                self.free(yb)?;
                p
            }
        };
        let y = if a.add { self.rd(a.y, n * out)?.iter().zip(&p).map(|(&r, &v)| r + v).collect() } else { p };
        self.wr(a.y, &y)
    }
}

impl Qwen3Ops for CpuBackend {
    fn q3_linear(&mut self, a: &Q3Linear) -> Result<()> {
        if a.n_rows == 0 {
            return Ok(());
        }
        self.q3_linear_impl(a)
    }

    fn q3_embed(&mut self, w: &Q3Mat, ids: &[u32], _ids_dev: View, y: View) -> Result<()> {
        match w {
            Q3Mat::Half(h) => {
                let mut out = Vec::with_capacity(ids.len() * h.cols);
                for &id in ids {
                    if id as usize >= h.rows {
                        return Err(Error::Shape(format!("q3_embed: id {id} past {} rows", h.rows)));
                    }
                    out.extend(self.half_vals(h, id as usize * h.cols, h.cols)?);
                }
                self.wr(y, &out)
            }
            Q3Mat::Q8(q) => self.embed_q(q, ids, y),
            Q3Mat::Q8Glu(..) => Err(Error::Shape("q3_embed: a GLU matrix".into())),
        }
    }

    fn q3_rms_rows(&mut self, x: View, idx: Option<View>, n_rows: usize, width: usize, w: View, eps: f32, y: View) -> Result<()> {
        let w = self.rd(w, width)?;
        let idx: Vec<usize> = match idx {
            Some(v) => self.rd_u32(v, n_rows)?.into_iter().map(|i| i as usize).collect(),
            None => (0..n_rows).collect(),
        };
        let mut out = Vec::with_capacity(n_rows * width);
        for i in idx {
            let mut r = self.rd(x.add_f32(i * width), width)?;
            rms_inplace(&mut r, eps, Some(&w));
            out.extend(r);
        }
        self.wr(y, &out)
    }

    fn q3_prep(&mut self, a: &Q3Prep) -> Result<()> {
        self.q3_prep_impl(a)
    }

    fn q3_attention(&mut self, a: &Q3Attn) -> Result<()> {
        self.q3_attention_impl(a)
    }
}
