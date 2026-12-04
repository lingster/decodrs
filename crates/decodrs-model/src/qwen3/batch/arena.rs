//! Activation buffers of a pass, sized once for `max_rows` rows and
//! `logit_rows` rows wanting logits.

use decodrs_gpu::q3::Q3Mat;
use decodrs_gpu::{Backend, Buf, View};

use super::super::hparams::Qwen3Hparams;
use super::weights::{dev, DevWeights};

pub struct Arena {
    /// The residual stream `[R][n_embd]`.
    pub x: View,
    /// `[R][nq + 2 nkv]`, `[R][nq]` (rotated queries), `[R][nq]` (attention out).
    pub qkv: View,
    pub q: View,
    pub o: View,
    /// `[R][n_ff]`.
    pub act: View,
    /// Linear scratch (`Q3Mat::tmp_floats`).
    pub tmp: View,
    /// Head: final-normed rows `[L][n_embd]`, logits `[L][n_vocab]`.
    pub h: View,
    pub logits: View,
    pub logit_rows: usize,
    bufs: Vec<Buf>,
}

impl Arena {
    pub fn new<B: Backend>(be: &mut B, hp: &Qwen3Hparams, w: &DevWeights, rows: usize, logit_rows: usize) -> Result<Arena, String> {
        let mut bufs = Vec::new();
        let mut take = |n: usize| -> Result<View, String> {
            let b = be.alloc((n * 4).max(16)).map_err(dev)?;
            bufs.push(b);
            Ok(b.into())
        };
        let l0 = &w.layers[0];
        let tmp = [(&l0.qkv, true, false), (&l0.wo, false, true), (&l0.gate_up, true, false), (&l0.down, false, true)].iter().map(|&(m, n, a): &(&Q3Mat, bool, bool)| m.tmp_floats(rows, n, a)).max().unwrap_or(0);
        let (nq, nkv) = (hp.n_embd_q(), hp.n_embd_kv());
        Ok(Arena {
            x: take(rows * hp.n_embd)?,
            qkv: take(rows * (nq + 2 * nkv))?,
            q: take(rows * nq)?,
            o: take(rows * nq)?,
            act: take(rows * hp.n_ff)?,
            tmp: take(tmp)?,
            h: take(logit_rows * hp.n_embd)?,
            logits: take(logit_rows * hp.n_vocab)?,
            logit_rows,
            bufs,
        })
    }

    pub fn free<B: Backend>(self, be: &mut B) {
        for b in self.bufs {
            let _ = be.free(b);
        }
    }
}
