//! The sequence-dependent Inkling-2 ops on the CPU backend: short conv,
//! attention prep (with the K/V append) and paged attention.

use super::math::{clip_inplace, conv_rows, dot64, rms_inplace, sigmoid, tau, Dyn};
use crate::cpu::CpuBackend;
use crate::ink::{ConvIn, InkAttn, InkAttnPrep, InkConv, InkRows, KvPages};
use crate::{Error, Result};

impl CpuBackend {
    fn conv_input(&self, x: &ConvIn, n_rows: usize, ch: usize) -> Result<Vec<f32>> {
        match *x {
            ConvIn::Plain(v) => self.rd(v, n_rows * ch),
            ConvIn::Weighted { src, w, k } => {
                let (src, w) = (self.rd(src, n_rows * k * ch)?, self.rd(w, n_rows * k)?);
                let mut x = vec![0.0f32; n_rows * ch];
                for (t, xr) in x.chunks_exact_mut(ch).enumerate() {
                    for j in 0..k {
                        let (wj, s) = (w[t * k + j], &src[(t * k + j) * ch..][..ch]);
                        xr.iter_mut().zip(s).for_each(|(a, &v)| *a += v * wj);
                    }
                }
                Ok(x)
            }
        }
    }

    pub(crate) fn conv_impl(&mut self, a: &InkConv) -> Result<()> {
        let (ch, nh) = (a.channels, a.n_conv - 1);
        let rows = self.rows_host(a.rows)?;
        let blocks = self.rd_u32(a.state.blocks, a.rows.n_seqs)?;
        let x = self.conv_input(&a.x, a.rows.n_rows, ch)?;
        let taps = self.rd(a.taps, ch * a.n_conv)?;
        let mut y = match a.res {
            Some(r) => self.rd(r, a.rows.n_rows * ch)?,
            None => vec![0.0f32; a.rows.n_rows * ch],
        };
        for (s, &(f, n)) in rows.span.iter().enumerate() {
            let sv = self.conv_view(&a.state, &blocks, s);
            let mut hist = self.rd(sv, nh * ch)?;
            let out = conv_rows(&x[f * ch..(f + n) * ch], ch, &taps, a.n_conv, None, &mut hist);
            self.wr(sv, &hist)?;
            y[f * ch..(f + n) * ch].iter_mut().zip(&out).for_each(|(d, &o)| *d += o);
        }
        self.wr(a.y, &y)
    }

    pub(crate) fn attn_prep_impl(&mut self, a: &InkAttnPrep) -> Result<()> {
        let (nr, hd, nrel) = (a.rows.n_rows, a.hd, a.n_rel);
        let (qw, rw, kvw, dw) = (a.n_head * hd, a.n_head * nrel, a.n_head_kv * hd, a.n_head_kv * a.n_conv);
        let rows = self.rows_host(a.rows)?;
        let (mut q, mut r) = (self.rd(a.q, nr * qw)?, self.rd(a.r, nr * rw)?);
        let (qs, rs) = (self.rd(a.q_scale, qw)?, self.rd(a.r_scale, rw)?);
        let mut kv_out = [Vec::new(), Vec::new()];
        for (i, (x, taps, dynv, st)) in [(a.k, a.k_taps, a.k_dyn, a.k_state), (a.v, a.v_taps, a.v_dyn, a.v_state)].into_iter().enumerate() {
            let x = self.rd(x, nr * kvw)?;
            let taps = self.rd(taps, kvw * a.n_conv)?;
            let dynv = match dynv {
                Some(d) => Some(self.rd(d, nr * dw)?),
                None => None,
            };
            let blocks = self.rd_u32(st.blocks, a.rows.n_seqs)?;
            let mut out = vec![0.0f32; nr * kvw];
            for (s, &(f, n)) in rows.span.iter().enumerate() {
                let sv = self.conv_view(&st, &blocks, s);
                let mut hist = self.rd(sv, (a.n_conv - 1) * kvw)?;
                let d = dynv.as_ref().map(|d| Dyn { taps: &d[f * dw..(f + n) * dw], n_heads: a.n_head_kv, head_ch: hd });
                let y = conv_rows(&x[f * kvw..(f + n) * kvw], kvw, &taps, a.n_conv, d, &mut hist);
                self.wr(sv, &hist)?;
                out[f * kvw..(f + n) * kvw].copy_from_slice(&y);
            }
            kv_out[i] = out;
        }
        let [mut k, mut v] = kv_out;
        k.chunks_exact_mut(hd).for_each(|h| clip_inplace(h, None, a.qk_clip));
        v.chunks_exact_mut(hd).for_each(|h| rms_inplace(h, a.eps, None));
        for t in 0..nr {
            let qt = &mut q[t * qw..(t + 1) * qw];
            qt.chunks_exact_mut(hd).zip(qs.chunks_exact(hd)).for_each(|(h, s)| clip_inplace(h, Some(s), a.qk_clip));
            let rt = &mut r[t * rw..(t + 1) * rw];
            rt.chunks_exact_mut(nrel).zip(rs.chunks_exact(nrel)).for_each(|(h, s)| clip_inplace(h, Some(s), a.rel_clip));
            if let Some((floor, alpha)) = a.tau {
                let ta = tau(rows.pos[t], floor, alpha);
                qt.iter_mut().chain(rt.iter_mut()).for_each(|x| *x *= ta);
            }
        }
        self.wr(a.q, &q)?;
        self.wr(a.r, &r)?;
        let table = self.kv_table(&a.kv, a.rows)?;
        for (s, &(f, n)) in rows.span.iter().enumerate() {
            for t in f..f + n {
                let (kr, vr) = Self::kv_rows(&a.kv, &table, s, rows.pos[t], kvw * 2);
                self.wr_f16(kr, &k[t * kvw..(t + 1) * kvw])?;
                self.wr_f16(vr, &v[t * kvw..(t + 1) * kvw])?;
            }
        }
        Ok(())
    }

    fn kv_table(&self, kv: &KvPages, rows: &InkRows) -> Result<Vec<u32>> {
        if kv.page_rows == 0 || kv.table_stride == 0 || (kv.wrap > 0 && kv.wrap > kv.table_stride) {
            return Err(Error::Shape("ink kv pages: page_rows, table_stride and wrap".into()));
        }
        self.rd_u32(kv.table, rows.n_seqs * kv.table_stride)
    }

    pub(crate) fn attention_impl(&mut self, a: &InkAttn) -> Result<()> {
        let (nr, hd, nrel, nh) = (a.rows.n_rows, a.hd, a.n_rel, a.n_head);
        let (qw, kvw, group) = (nh * hd, a.n_head_kv * hd, nh / a.n_head_kv);
        let rows = self.rows_host(a.rows)?;
        let table = self.kv_table(&a.kv, a.rows)?;
        let q = self.rd(a.q, nr * qw)?;
        let r = self.rd(a.r, nr * nh * nrel)?;
        let sink = self.rd(a.sink, nr * nh)?;
        let bias = self.rd(a.rel_bias, a.extent * nrel)?;
        let mut out = vec![0.0f32; nr * qw];
        for (s, &(f, n)) in rows.span.iter().enumerate() {
            if n == 0 {
                continue;
            }
            if a.kv.wrap > 0 && a.window > 0 && n + a.window > a.kv.wrap * a.kv.page_rows + 1 {
                return Err(Error::Shape(format!("ink_attention: {n} rows of one sequence overflow a ring of {} blocks", a.kv.wrap)));
            }
            let last = rows.pos[f + n - 1];
            let lo = |p: usize| if a.window > 0 { (p + 1).saturating_sub(a.window) } else { 0 };
            let first = lo(rows.pos[f]);
            let (mut ks, mut vs) = (Vec::with_capacity((last + 1 - first) * kvw), Vec::with_capacity((last + 1 - first) * kvw));
            for p in first..=last {
                let (kr, vr) = Self::kv_rows(&a.kv, &table, s, p, kvw * 2);
                ks.extend(self.rd_f16(kr, kvw)?);
                vs.extend(self.rd_f16(vr, kvw)?);
            }
            for t in f..f + n {
                let p = rows.pos[t];
                for h in 0..nh {
                    let (qh, rh) = (&q[(t * nh + h) * hd..][..hd], &r[(t * nh + h) * nrel..][..nrel]);
                    let (sk, kvh) = (sink[t * nh + h], (h / group) * hd);
                    let mut sc: Vec<f32> = (lo(p)..=p)
                        .map(|j| {
                            let d = p - j;
                            let rb = if d < a.extent { dot64(rh, &bias[d * nrel..(d + 1) * nrel]) } else { 0.0 };
                            dot64(qh, &ks[(j - first) * kvw + kvh..][..hd]) * a.scale + (rb - sk)
                        })
                        .collect();
                    let m = sc.iter().copied().fold(0.0f32, f32::max);
                    let mut sum = (-m).exp() as f64;
                    for x in sc.iter_mut() {
                        *x = (*x - m).exp();
                        sum += *x as f64;
                    }
                    let inv = (1.0 / sum) as f32;
                    let o = &mut out[(t * nh + h) * hd..][..hd];
                    for (j, &w) in (lo(p)..=p).zip(&sc) {
                        o.iter_mut().zip(&vs[(j - first) * kvw + kvh..][..hd]).for_each(|(o, &v)| *o += w * v);
                    }
                    o.iter_mut().for_each(|x| *x *= inv);
                }
            }
        }
        if let Some(g) = a.gate {
            let g = self.rd(g, nr * qw)?;
            out.iter_mut().zip(&g).for_each(|(o, &g)| *o *= sigmoid(g));
        }
        self.wr(a.out, &out)
    }
}
