//! The CPU reference: the `qwen3` graph (upstream `src/models/qwen3.cpp`)
//! in plain f32 over a growing key/value cache.

use std::path::Path;
use std::sync::Arc;

use decodrs_gguf::GgufFile;
use rayon::prelude::*;

use super::hparams::Qwen3Hparams;
use super::weights::{LayerWeights, Weights};
use crate::hparams::ModelError;
use crate::ops::{dot, rms_norm, rope_inplace, rope_table, round_f16_inplace, silu};

/// Which arithmetic the cache uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Q3Numerics {
    /// Plain f32 everywhere: the specification.
    #[default]
    Exact,
    /// Keys and values rounded to f16 as the device cache stores them.
    F16Cache,
}

/// What one sequence carries: the keys (normed, rotated) and values of
/// every layer, `[n_past][n_head_kv * hd]` each. Nothing else: the model is
/// prefix-pure, so truncating these vectors truncates the sequence.
#[derive(Clone, Debug, Default)]
pub struct Qwen3State {
    pub n_past: usize,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl Qwen3State {
    /// Forget everything from position `pos` on.
    pub fn truncate(&mut self, pos: usize, kv_width: usize) {
        let pos = pos.min(self.n_past);
        for c in self.k.iter_mut().chain(self.v.iter_mut()) {
            c.truncate(pos * kv_width);
        }
        self.n_past = pos;
    }
}

pub struct Qwen3Model {
    hp: Qwen3Hparams,
    w: Weights,
    numerics: Q3Numerics,
}

impl Qwen3Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let g = Arc::new(GgufFile::open(path.as_ref())?);
        let hp = Qwen3Hparams::from_gguf(&g)?;
        let w = Weights::load(&g, &hp)?;
        Ok(Qwen3Model { hp, w, numerics: Q3Numerics::Exact })
    }

    pub fn with_numerics(self, numerics: Q3Numerics) -> Self {
        Qwen3Model { numerics, ..self }
    }

    pub fn hparams(&self) -> &Qwen3Hparams {
        &self.hp
    }

    pub fn weights(&self) -> &Weights {
        &self.w
    }

    pub fn new_state(&self) -> Qwen3State {
        Qwen3State { n_past: 0, k: vec![Vec::new(); self.hp.n_layer], v: vec![Vec::new(); self.hp.n_layer] }
    }

    /// Evaluate `tokens` at positions `n_past..`; the logits after the last one.
    pub fn eval(&self, st: &mut Qwen3State, tokens: &[u32]) -> Vec<f32> {
        let h = self.hidden(st, tokens);
        let last = &h[(tokens.len() - 1) * self.hp.n_embd..];
        self.w.output.matmul(last, 1)
    }

    /// The final-normed hidden states `[T][n_embd]` of `tokens`.
    pub fn hidden(&self, st: &mut Qwen3State, tokens: &[u32]) -> Vec<f32> {
        let (hp, ne) = (&self.hp, self.hp.n_embd);
        let t = tokens.len();
        let mut x = vec![0.0f32; t * ne];
        for (row, &tok) in x.chunks_exact_mut(ne).zip(tokens) {
            self.w.tok_embd.decode_row(tok as usize, row);
        }
        for (il, lw) in self.w.layers.iter().enumerate() {
            let h = rms_norm(&x, &lw.attn_norm, hp.f_norm_rms_eps);
            let a = self.attention(il, lw, st, &h, t);
            let o = lw.wo.matmul(&a, t);
            x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
            let h = rms_norm(&x, &lw.ffn_norm, hp.f_norm_rms_eps);
            let (g, u) = (lw.gate.matmul(&h, t), lw.up.matmul(&h, t));
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
            let d = lw.down.matmul(&act, t);
            x.iter_mut().zip(&d).for_each(|(x, d)| *x += d);
        }
        st.n_past += t;
        rms_norm(&x, &self.w.output_norm, hp.f_norm_rms_eps)
    }

    /// The attention block of layer `il` for `t` rows of input `h`: appends
    /// the rows' keys and values to the cache and returns `[T][n_head * hd]`.
    fn attention(&self, il: usize, lw: &LayerWeights, st: &mut Qwen3State, h: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let (hd, nh, nkv, eps) = (hp.head_dim, hp.n_head, hp.n_head_kv, hp.f_norm_rms_eps);
        let mut q = rms_norm(&lw.wq.matmul(h, t), &lw.q_norm, eps);
        let mut k = rms_norm(&lw.wk.matmul(h, t), &lw.k_norm, eps);
        let mut v = lw.wv.matmul(h, t);
        for r in 0..t {
            let cs = rope_table(st.n_past + r, hd, hp.rope_freq_base);
            q[r * nh * hd..(r + 1) * nh * hd].chunks_exact_mut(hd).for_each(|x| rope_inplace(x, &cs));
            k[r * nkv * hd..(r + 1) * nkv * hd].chunks_exact_mut(hd).for_each(|x| rope_inplace(x, &cs));
        }
        if self.numerics == Q3Numerics::F16Cache {
            round_f16_inplace(&mut k);
            round_f16_inplace(&mut v);
        }
        st.k[il].extend_from_slice(&k);
        st.v[il].extend_from_slice(&v);
        let (kc, vc) = (&st.k[il], &st.v[il]);
        let (w, group, p0) = (nkv * hd, nh / nkv, st.n_past);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0.0f32; t * nh * hd];
        out.par_chunks_exact_mut(hd).enumerate().for_each(|(i, o)| {
            let (r, head) = (i / nh, i % nh);
            let g = head / group;
            let qv = &q[i * hd..(i + 1) * hd];
            let n = p0 + r + 1;
            let s: Vec<f32> = (0..n).map(|j| dot(qv, &kc[j * w + g * hd..j * w + (g + 1) * hd]) * scale).collect();
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|&x| (x - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            for (j, &p) in e.iter().enumerate() {
                let vr = &vc[j * w + g * hd..j * w + (g + 1) * hd];
                o.iter_mut().zip(vr).for_each(|(o, &v)| *o += p * v);
            }
            o.iter_mut().for_each(|o| *o /= sum);
        });
        out
    }
}
