//! The recurrent `qwen4exp` ops on the CPU backend: the n-gram block and
//! the gated delta net, one sequence span at a time, rows in order.

use super::super::ink::math::{dot64, rms_inplace, sigmoid};
use super::silu;
use crate::cpu::CpuBackend;
use crate::q4::{Q4Gdn, Q4Ple};
use crate::{Error, Result};

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Grouped RMS norm of one row `[groups][n]` with gamma `[groups * n]`.
fn gnorm(x: &[f32], gamma: &[f32], n: usize, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    y.chunks_exact_mut(n).zip(gamma.chunks_exact(n)).for_each(|(y, g)| rms_inplace(y, eps, Some(g)));
    y
}

impl CpuBackend {
    pub(crate) fn q4_ple_impl(&mut self, a: &Q4Ple) -> Result<()> {
        let (n, hc, k, dil) = (a.n, a.hc, a.n_conv, a.dil);
        let (w, nr, nh) = (hc * n, a.rows.n_rows, (k - 1) * dil);
        let rows = self.rows_host(a.rows)?;
        let blocks = self.rd_u32(a.hist.blocks, a.rows.n_seqs)?;
        let key_raw = self.rd(a.key_raw, nr * w)?;
        let value = self.rd(a.value, nr * n)?;
        let mut res = self.rd(a.res, nr * w)?;
        if let Some(add) = &a.add {
            self.q4_combine(&mut res, add, nr, n, hc)?;
        }
        let (nk, nq, nc) = (self.rd(a.norm_key, w)?, self.rd(a.norm_query, w)?, self.rd(a.norm_conv, w)?);
        let taps = self.rd(a.taps, w * k)?;
        let inv = 1.0 / (n as f32).sqrt();
        for (s, &(f, cnt)) in rows.span.iter().enumerate() {
            let hv = self.conv_view(&a.hist, &blocks, s);
            let mut win = self.rd(hv, nh * w)?;
            let mut gated = vec![0.0f32; cnt * w];
            for (i, t) in (f..f + cnt).enumerate() {
                let key = gnorm(&key_raw[t * w..(t + 1) * w], &nk, n, a.eps);
                let q = gnorm(&res[t * w..(t + 1) * w], &nq, n, a.eps);
                let g = &mut gated[i * w..(i + 1) * w];
                for st in 0..hc {
                    let d = dot64(&key[st * n..(st + 1) * n], &q[st * n..(st + 1) * n]) * inv;
                    let sgn = if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
                    let gate = sigmoid(sgn * d.abs().max(1e-6).sqrt());
                    g[st * n..(st + 1) * n].iter_mut().zip(&value[t * n..(t + 1) * n]).for_each(|(g, &v)| *g = v * gate);
                }
                win.extend(gnorm(g, &nc, n, a.eps));
            }
            for i in 0..cnt {
                let r = &mut res[(f + i) * w..(f + i + 1) * w];
                for ch in 0..w {
                    let mut sum = 0.0f32;
                    for tap in 0..k {
                        sum += taps[ch * k + tap] * win[(nh + i - (k - 1 - tap) * dil) * w + ch];
                    }
                    r[ch] += gated[i * w + ch] + silu(sum);
                }
            }
            self.wr(hv, &win[cnt * w..])?;
        }
        self.wr(a.res, &res)
    }

    pub(crate) fn q4_gdn_impl(&mut self, a: &Q4Gdn) -> Result<()> {
        let (hk, hv, d, kc) = (a.hk, a.hv, a.d, a.n_conv);
        if hk == 0 || hv % hk != 0 || kc == 0 {
            return Err(Error::Shape(format!("q4_gdn: {hk} key heads, {hv} value heads, conv {kc}")));
        }
        let (c, kd, nr, km1) = (2 * hk * d + hv * d, hk * d, a.rows.n_rows, kc - 1);
        let rows = self.rows_host(a.rows)?;
        let conv_blocks = self.rd_u32(a.conv.blocks, a.rows.n_seqs)?;
        let state_blocks = self.rd_u32(a.state.blocks, a.rows.n_seqs)?;
        let qkv = self.rd(a.qkv, nr * c)?;
        let (alpha, beta) = (self.rd(a.alpha, nr * hv)?, self.rd(a.beta, nr * hv)?);
        let z = self.rd(a.z, nr * hv * d)?;
        let taps = self.rd(a.taps, c * kc)?;
        let (dt, av, norm) = (self.rd(a.dt_bias, hv)?, self.rd(a.a, hv)?, self.rd(a.norm, d)?);
        let (ones, l2s, scale) = (vec![1.0f32; d], 1.0 / (d as f32).sqrt(), 1.0 / (d as f32).sqrt());
        let mut out = vec![0.0f32; nr * hv * d];
        for (s, &(f, cnt)) in rows.span.iter().enumerate() {
            let cv = self.conv_view(&a.conv, &conv_blocks, s);
            let sv = self.conv_view(&a.state, &state_blocks, s);
            let mut win = self.rd(cv, km1 * c)?;
            win.extend_from_slice(&qkv[f * c..(f + cnt) * c]);
            let mut st = self.rd(sv, hv * d * d)?;
            for i in 0..cnt {
                let t = f + i;
                let mut y: Vec<f32> = (0..c)
                    .map(|ch| {
                        let mut sum = 0.0f32;
                        for tap in 0..kc {
                            sum += win[(i + tap) * c + ch] * taps[ch * kc + tap];
                        }
                        silu(sum)
                    })
                    .collect();
                y[..2 * kd].chunks_exact_mut(d).for_each(|h| {
                    rms_inplace(h, a.l2_eps / d as f32, Some(&ones));
                    h.iter_mut().for_each(|x| *x *= l2s);
                });
                let (q, k, v) = (&y[..kd], &y[kd..2 * kd], &y[2 * kd..]);
                for h in 0..hv {
                    let (kh, qh, vh) = (&k[(h % hk) * d..][..d], &q[(h % hk) * d..][..d], &v[h * d..][..d]);
                    let b = sigmoid(beta[t * hv + h]);
                    let decay = (av[h] * softplus(alpha[t * hv + h] + dt[h])).exp();
                    let m = &mut st[h * d * d..(h + 1) * d * d];
                    m.iter_mut().for_each(|x| *x *= decay);
                    let delta: Vec<f32> = (0..d).map(|j| (vh[j] - dot64(&m[j * d..(j + 1) * d], kh)) * b).collect();
                    for (j, &dj) in delta.iter().enumerate() {
                        m[j * d..(j + 1) * d].iter_mut().zip(kh).for_each(|(m, &k)| *m += dj * k);
                    }
                    let o = &mut out[(t * hv + h) * d..][..d];
                    for j in 0..d {
                        o[j] = dot64(&m[j * d..(j + 1) * d], qh) * scale;
                    }
                    rms_inplace(o, a.eps, Some(&norm));
                    o.iter_mut().zip(&z[(t * hv + h) * d..][..d]).for_each(|(o, &z)| *o *= sigmoid(z));
                }
            }
            self.wr(cv, &win[cnt * c..])?;
            self.wr(sv, &st)?;
        }
        self.wr(a.out, &out)
    }
}
