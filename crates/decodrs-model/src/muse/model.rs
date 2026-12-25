//! Plain-Rust CPU reference forward pass for `muse-glimmer`, transcribed from
//! upstream llama.cpp `src/models/muse-glimmer.cpp`.

use std::path::Path;
use std::sync::Arc;

use decodrs_gguf::GgufFile;
use rayon::prelude::*;

use super::hparams::MuseHparams;
use super::weights::{MuseLayerWeights, MuseWeights};
use crate::hparams::ModelError;
use crate::ops::{dot, rms_norm, rope_table, round_f16_inplace, sigmoid, silu};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MuseNumerics {
    /// Plain f32 everywhere: the specification.
    #[default]
    Exact,
    /// Keys and values rounded to f16 as the device cache stores them.
    F16Cache,
}

#[derive(Clone, Debug, Default)]
pub struct MuseState {
    pub n_past: usize,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl MuseState {
    pub fn truncate(&mut self, pos: usize, kv_width: usize) {
        let pos = pos.min(self.n_past);
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            c.truncate(pos * kv_width);
        }
        self.n_past = pos;
    }
}

/// RMS norm without a learned weight (`y = x / sqrt(mean(x^2) + eps)`).
pub fn rms_norm_plain(x: &[f32], n: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len() % n, 0);
    let mut y = vec![0.0f32; x.len()];
    for (xs, ys) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
        let sum: f64 = xs.iter().map(|&v| (v * v) as f64).sum();
        let mean = (sum / n as f64) as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for (o, &v) in ys.iter_mut().zip(xs) {
            *o = v * scale;
        }
    }
    y
}

/// Rotate one head vector in place using `LLAMA_ROPE_TYPE_NORM` (adjacent
/// pairs `(x[2*i], x[2*i + 1])`).
pub fn rope_norm_inplace(x: &mut [f32], table: &[(f32, f32)]) {
    for (i, &(c, s)) in table.iter().enumerate() {
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

pub struct MuseModel {
    hp: MuseHparams,
    w: MuseWeights,
    numerics: MuseNumerics,
}

impl MuseModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let g = Arc::new(GgufFile::open(path.as_ref())?);
        let hp = MuseHparams::from_gguf(&g)?;
        let w = MuseWeights::load(&g, &hp)?;
        Ok(MuseModel {
            hp,
            w,
            numerics: MuseNumerics::Exact,
        })
    }

    pub fn from_parts(hp: MuseHparams, w: MuseWeights) -> Self {
        MuseModel {
            hp,
            w,
            numerics: MuseNumerics::Exact,
        }
    }

    pub fn with_numerics(self, numerics: MuseNumerics) -> Self {
        MuseModel { numerics, ..self }
    }

    pub fn hparams(&self) -> &MuseHparams {
        &self.hp
    }

    pub fn weights(&self) -> &MuseWeights {
        &self.w
    }

    pub fn new_state(&self) -> MuseState {
        MuseState {
            n_past: 0,
            k: vec![Vec::new(); self.hp.n_layer],
            v: vec![Vec::new(); self.hp.n_layer],
        }
    }

    /// Evaluate `tokens` at positions `n_past..`; return the final logits after the last token.
    pub fn eval(&self, st: &mut MuseState, tokens: &[u32]) -> Vec<f32> {
        let h = self.hidden(st, tokens);
        let last = &h[(tokens.len() - 1) * self.hp.n_embd..];
        let mut logits = self.w.output.matmul(last, 1);
        let scale = self.hp.f_logit_scale;
        let sc = self.hp.f_final_logit_softcapping;
        if sc > 0.0 {
            let inv_sc = 1.0 / sc;
            for v in &mut logits {
                *v = sc * (*v * scale * inv_sc).tanh();
            }
        } else {
            for v in &mut logits {
                *v *= scale;
            }
        }
        logits
    }

    /// Final-normed hidden states `[T][n_embd]` of `tokens`.
    pub fn hidden(&self, st: &mut MuseState, tokens: &[u32]) -> Vec<f32> {
        let (hp, ne) = (&self.hp, self.hp.n_embd);
        let t = tokens.len();
        let mut raw_emb = vec![0.0f32; t * ne];
        for (row, &tok) in raw_emb.chunks_exact_mut(ne).zip(tokens) {
            self.w.tok_embd.decode_row(tok as usize, row);
        }
        // Embedding RMS norm without weight (muse-glimmer.cpp:70)
        let mut x = rms_norm_plain(&raw_emb, ne, hp.f_norm_rms_eps);

        for (il, lw) in self.w.layers.iter().enumerate() {
            let h = rms_norm(&x, &lw.attn_norm, hp.f_norm_rms_eps);
            let a = self.attention(il, lw, st, &h, t);
            let o = lw.wo.matmul(&a, t);
            let o = rms_norm(&o, &lw.attn_post_norm, hp.post_norm_eps);
            x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);

            let h = rms_norm(&x, &lw.ffn_norm, hp.f_norm_rms_eps);
            let (g, u) = (lw.gate.matmul(&h, t), lw.up.matmul(&h, t));
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
            let d = lw.down.matmul(&act, t);
            let d = rms_norm(&d, &lw.ffn_post_norm, hp.post_norm_eps);
            x.iter_mut().zip(&d).for_each(|(x, d)| *x += d);
        }
        st.n_past += t;
        rms_norm(&x, &self.w.output_norm, hp.f_norm_rms_eps)
    }

    fn attention(
        &self,
        il: usize,
        lw: &MuseLayerWeights,
        st: &mut MuseState,
        h: &[f32],
        t: usize,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let (hd, nh, nkv, eps) = (hp.head_dim, hp.n_head, hp.n_head_kv, hp.f_norm_rms_eps);
        let is_swa = hp.is_swa[il];
        let mut q = rms_norm(&lw.wq.matmul(h, t), &lw.q_norm, eps);
        let mut k = rms_norm(&lw.wk.matmul(h, t), &lw.k_norm, eps);
        let mut v = lw.wv.matmul(h, t);
        let gate = lw.wgate.matmul(h, t);

        // RoPE only on SWA layers; full-attention layers are NoPE.
        if is_swa {
            for r in 0..t {
                let cs = rope_table(st.n_past + r, hd, hp.rope_freq_base_swa);
                q[r * nh * hd..(r + 1) * nh * hd]
                    .chunks_exact_mut(hd)
                    .for_each(|x| rope_norm_inplace(x, &cs));
                k[r * nkv * hd..(r + 1) * nkv * hd]
                    .chunks_exact_mut(hd)
                    .for_each(|x| rope_norm_inplace(x, &cs));
            }
        }

        if self.numerics == MuseNumerics::F16Cache {
            round_f16_inplace(&mut k);
            round_f16_inplace(&mut v);
        }
        st.k[il].extend_from_slice(&k);
        st.v[il].extend_from_slice(&v);

        let (kc, vc) = (&st.k[il], &st.v[il]);
        let (w, group, p0) = (nkv * hd, nh / nkv, st.n_past);
        let scale = 1.0 / (hd as f32).sqrt();
        let swa = if is_swa { hp.n_swa } else { 0 };
        let mut out = vec![0.0f32; t * nh * hd];
        out.par_chunks_exact_mut(hd).enumerate().for_each(|(i, o)| {
            let (r, head) = (i / nh, i % nh);
            let g = head / group;
            let qv = &q[i * hd..(i + 1) * hd];
            let p = p0 + r;
            let j0 = if swa > 0 {
                (p + 1).saturating_sub(swa)
            } else {
                0
            };
            let n = p + 1;
            let s: Vec<f32> = (j0..n)
                .map(|j| dot(qv, &kc[j * w + g * hd..j * w + (g + 1) * hd]) * scale)
                .collect();
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|&x| (x - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            for (idx, &pr) in e.iter().enumerate() {
                let j = j0 + idx;
                let vr = &vc[j * w + g * hd..j * w + (g + 1) * hd];
                o.iter_mut().zip(vr).for_each(|(o, &v)| *o += pr * v);
            }
            let inv = 1.0 / sum;
            let gv = &gate[i * hd..(i + 1) * hd];
            for (o, &gv) in o.iter_mut().zip(gv) {
                *o = (*o * inv) * sigmoid(gv);
            }
        });
        out
    }
}
