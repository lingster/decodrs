//! The sequence-dependent `qwen3` ops on the CPU backend: the attention
//! prep (head norms, RoPE, K/V append) and paged causal attention.

use crate::cpu::CpuBackend;
use crate::cpu::ink::math::{dot64, rms_inplace};
use crate::q3::{Q3Attn, Q3Prep};
use crate::{Error, Result};

/// Rotate the pairs `(x[i], x[i + half])` of one head by `cs[i] = (cos, sin)`.
fn rope(x: &mut [f32], cs: &[f32]) {
    let half = x.len() / 2;
    for i in 0..half {
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        let (u, v) = (x[i], x[i + half]);
        x[i] = u * c - v * s;
        x[i + half] = u * s + v * c;
    }
}

impl CpuBackend {
    pub(crate) fn q3_prep_impl(&mut self, a: &Q3Prep) -> Result<()> {
        let (nr, hd) = (a.rows.n_rows, a.hd);
        let (qw, kvw) = (a.n_head * hd, a.n_head_kv * hd);
        let w = qw + 2 * kvw;
        let rows = self.rows_host(a.rows)?;
        let qkv = self.rd(a.qkv, nr * w)?;
        let (qn, kn) = (self.rd(a.q_norm, hd)?, self.rd(a.k_norm, hd)?);
        let table = self.rd_u32(a.kv.table, a.rows.n_seqs * a.kv.table_stride)?;
        let mut q = vec![0.0f32; nr * qw];
        for (s, &(f, n)) in rows.span.iter().enumerate() {
            for t in f..f + n {
                let p = rows.pos[t];
                if p >= a.n_pos {
                    return Err(Error::Shape(format!("q3_prep: position {p} past the rope table ({})", a.n_pos)));
                }
                let cs = self.rd(a.rope.add_f32(p * hd), hd)?;
                let src = &qkv[t * w..(t + 1) * w];
                let qt = &mut q[t * qw..(t + 1) * qw];
                qt.copy_from_slice(&src[..qw]);
                for h in qt.chunks_exact_mut(hd) {
                    rms_inplace(h, a.eps, Some(&qn));
                    rope(h, &cs);
                }
                let mut k = src[qw..qw + kvw].to_vec();
                for h in k.chunks_exact_mut(hd) {
                    rms_inplace(h, a.eps, Some(&kn));
                    rope(h, &cs);
                }
                let (kr, vr) = Self::kv_rows(&a.kv, &table, s, p, kvw * 2);
                self.wr_f16(kr, &k)?;
                self.wr_f16(vr, &src[qw + kvw..])?;
            }
        }
        self.wr(a.q, &q)
    }

    pub(crate) fn q3_attention_impl(&mut self, a: &Q3Attn) -> Result<()> {
        let (nr, hd, nh) = (a.rows.n_rows, a.hd, a.n_head);
        let (qw, kvw, group) = (nh * hd, a.n_head_kv * hd, nh / a.n_head_kv.max(1));
        let rows = self.rows_host(a.rows)?;
        let table = self.rd_u32(a.kv.table, a.rows.n_seqs * a.kv.table_stride)?;
        let q = self.rd(a.q, nr * qw)?;
        let mut out = vec![0.0f32; nr * qw];
        for (s, &(f, n)) in rows.span.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let last = rows.pos[f + n - 1];
            let (mut ks, mut vs) = (Vec::with_capacity((last + 1) * kvw), Vec::with_capacity((last + 1) * kvw));
            for p in 0..=last {
                let (kr, vr) = Self::kv_rows(&a.kv, &table, s, p, kvw * 2);
                ks.extend(self.rd_f16(kr, kvw)?);
                vs.extend(self.rd_f16(vr, kvw)?);
            }
            for t in f..f + n {
                let p = rows.pos[t];
                for h in 0..nh {
                    let (qh, g) = (&q[(t * nh + h) * hd..][..hd], (h / group) * hd);
                    let sc: Vec<f32> = (0..=p).map(|j| dot64(qh, &ks[j * kvw + g..][..hd]) * a.scale).collect();
                    let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f64> = sc.iter().map(|&x| ((x - m) as f64).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    let o = &mut out[(t * nh + h) * hd..][..hd];
                    for (d, od) in o.iter_mut().enumerate() {
                        *od = (e.iter().enumerate().map(|(j, &p)| p * vs[j * kvw + g + d] as f64).sum::<f64>() / sum) as f32;
                    }
                }
            }
        }
        self.wr(a.out, &out)
    }
}
