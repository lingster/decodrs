//! The row-independent Inkling-2 ops on the CPU backend.

use super::math::{dot64, matvec, rms_inplace, sigmoid, softcap};
use crate::cpu::CpuBackend;
use crate::ink::{InkControl, InkDense, InkMix, InkRouter, MIX_MAX_STATES};
use crate::{Error, Result, View};

impl CpuBackend {
    pub(crate) fn router_impl(&mut self, a: &InkRouter) -> Result<()> {
        if a.k == 0 || a.k > a.n_exp {
            return Err(Error::Shape(format!("ink_router: top {} of {}", a.k, a.n_exp)));
        }
        let w = self.rd(a.w, a.n_exp * a.cols)?;
        let x = self.rd(a.x, a.n_rows * a.cols)?;
        let bias = match a.bias {
            Some(b) => Some(self.rd(b, a.n_exp)?),
            None => None,
        };
        let (mut ids, mut wts) = (Vec::with_capacity(a.n_rows * a.k), Vec::with_capacity(a.n_rows * a.k));
        for xr in x.chunks_exact(a.cols) {
            let p: Vec<f32> = matvec(&w, xr, a.n_exp).into_iter().map(sigmoid).collect();
            let score: Vec<f32> = match &bias {
                Some(b) => p.iter().zip(b).map(|(&p, &b)| p + b).collect(),
                None => p.clone(),
            };
            let mut idx: Vec<usize> = (0..a.n_exp).collect();
            idx.sort_by(|&i, &j| score[j].total_cmp(&score[i]).then(i.cmp(&j)));
            idx.truncate(a.k);
            let sum: f32 = idx.iter().map(|&e| p[e]).sum::<f32>() + 1e-20;
            for &e in &idx {
                ids.push(e as u32);
                wts.push(p[e] / sum * a.scale);
            }
        }
        self.wr_u32(a.ids, &ids)?;
        self.wr(a.wts, &wts)
    }

    pub(crate) fn situ_impl(&mut self, gu: View, y: View, n: usize, nff: usize, beta: f32, lbeta: f32) -> Result<()> {
        let x = self.rd(gu, n * 2 * nff)?;
        let out: Vec<f32> = x
            .chunks_exact(2 * nff)
            .flat_map(|r| (0..nff).map(move |j| (r[j], r[nff + j])))
            .map(|(g, u)| softcap(g, beta) * sigmoid(g) * if lbeta > 0.0 { softcap(u, lbeta) } else { u })
            .collect();
        self.wr(y, &out)
    }

    pub(crate) fn small_impl(&mut self, o: &InkDense, n_rows: usize) -> Result<()> {
        let w = self.rd_dense(o.w, o.dtype, o.rows * o.cols)?;
        let x = self.rd(o.x, n_rows * o.cols)?;
        let y: Vec<f32> = x.chunks_exact(o.cols).flat_map(|xr| matvec(&w, xr, o.rows)).collect();
        self.wr(o.y, &y)
    }

    pub(crate) fn mix_impl(&mut self, a: &InkMix) -> Result<()> {
        if a.states.is_empty() || a.states.len() > MIX_MAX_STATES {
            return Err(Error::Shape(format!("ink_mix: {} states", a.states.len())));
        }
        if a.post.is_some_and(|p| p.len() != a.n_q) {
            return Err(Error::Shape("ink_mix: one post-norm weight per query".into()));
        }
        let n = a.n;
        let mut states: Vec<Vec<f32>> = a.states.iter().map(|&v| self.rd(v, a.n_rows * n)).collect::<Result<_>>()?;
        for s in states.iter_mut() {
            s.chunks_exact_mut(n).for_each(|r| rms_inplace(r, a.eps, None));
        }
        let query = self.rd(a.query, a.n_q * n)?;
        let post: Option<Vec<Vec<f32>>> = match a.post {
            Some(p) => Some(p.iter().map(|&v| self.rd(v, n)).collect::<Result<_>>()?),
            None => None,
        };
        let scale = 1.0 / (n as f32).sqrt();
        let mut out = vec![0.0f32; a.n_rows * a.n_q * n];
        for t in 0..a.n_rows {
            for (q, qv) in query.chunks_exact(n).enumerate() {
                let mut p: Vec<f32> = states.iter().map(|s| dot64(&s[t * n..(t + 1) * n], qv)).collect();
                softmax_scaled(&mut p, scale);
                let o = &mut out[(q * a.n_rows + t) * n..][..n];
                for (i, ov) in o.iter_mut().enumerate() {
                    *ov = p.iter().zip(&states).fold(0.0f32, |acc, (pi, s)| acc + pi * s[t * n + i]);
                }
                if let Some(w) = &post {
                    rms_inplace(o, a.post_eps, Some(&w[q]));
                }
            }
        }
        self.wr(a.out, &out)
    }

    pub(crate) fn control_impl(&mut self, a: &InkControl) -> Result<()> {
        let n = a.n;
        let down = self.rd(a.down, a.rank * 2 * n)?;
        let gain = self.rd(a.gain, n * a.rank)?;
        let forget = self.rd(a.forget, n * a.rank)?;
        let post = match a.post {
            Some(p) => Some(self.rd(p, n)?),
            None => None,
        };
        let mut out = Vec::with_capacity(a.n_rows * n);
        for t in 0..a.n_rows {
            let cur = self.rd(a.cur.add_f32(t * a.cur_stride), n)?;
            let msg = self.rd(a.msg.add_f32(t * a.msg_stride), n)?;
            let mut pair = [cur.clone(), msg.clone()];
            pair.iter_mut().for_each(|v| rms_inplace(v, a.eps, None));
            let g = matvec(&down, &pair.concat(), a.rank);
            let (gn, fg) = (matvec(&gain, &g, n), matvec(&forget, &g, n));
            let mut y: Vec<f32> = (0..n).map(|i| (cur[i] - fg[i].tanh() * cur[i]) + gn[i].tanh() * msg[i]).collect();
            if let Some(w) = &post {
                rms_inplace(&mut y, a.post_eps, Some(w));
            }
            out.extend_from_slice(&y);
        }
        self.wr(a.out, &out)
    }

    pub(crate) fn softcap_impl(&mut self, x: View, x_stride: usize, y: View, n_rows: usize, n: usize, cap: f32) -> Result<()> {
        let mut out = Vec::with_capacity(n_rows * n);
        for t in 0..n_rows {
            out.extend(self.rd(x.add_f32(t * x_stride), n)?.into_iter().map(|v| softcap(v, cap)));
        }
        self.wr(y, &out)
    }
}

/// Softmax of `x * scale` in place (max-subtracted, sum in f64).
fn softmax_scaled(x: &mut [f32], scale: f32) {
    let max = x.iter().map(|&v| v * scale).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        *v = (*v * scale - max).exp();
        sum += *v as f64;
    }
    let inv = (1.0 / sum) as f32;
    x.iter_mut().for_each(|v| *v *= inv);
}
