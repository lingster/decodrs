//! Activation buffers of a pass, sized once for `max_rows` rows.
//!
//! The residual stream and the completed residual blocks live in a small
//! set of `[R][n_embd]` **streams**; a stream is free when no live name
//! (the current state, a block, the prelude, the loop bank) refers to it.

use decodrs_gpu::{Backend, Buf, View};

use super::super::hparams::InklingHparams;
use super::memory::dev;

/// Scratch of a layer visit and the output head.
pub struct Arena {
    /// The residual streams.
    pub streams: Vec<View>,
    /// Embedding before its norm `[R][n_embd]`.
    pub emb: View,
    /// Normed attention inputs `[R][3][n_embd]` and per-input control outputs.
    pub att_in: View,
    pub mixed: View,
    /// Loop messages `[R][4][n_embd]`.
    pub msg: View,
    pub q: View,
    pub k: View,
    pub v: View,
    pub r: View,
    pub gate: View,
    pub sink: View,
    pub k_dyn: View,
    pub v_dyn: View,
    pub o: View,
    pub proj: View,
    /// Normed FFN input `[R][n_embd]` and a control scratch.
    pub h: View,
    pub h2: View,
    pub ids: View,
    pub wts: View,
    pub gu: View,
    pub act: View,
    pub dn: View,
    /// Output head: rows that want logits `[L][n_embd]`, padded logits, capped logits.
    pub head_in: View,
    pub logits_pad: View,
    pub logits: View,
    pub logit_rows: usize,
    bufs: Vec<Buf>,
}

/// Residual streams a pass needs at most: x, blocks of the prelude, of a
/// pass and of the coda, the previous pass's blocks, cur, bank_out, prelude.
pub fn n_streams(hp: &InklingHparams) -> usize {
    2 * hp.n_layer.div_ceil(hp.attn_res_block) + 4
}

impl Arena {
    pub fn new<B: Backend>(be: &mut B, hp: &InklingHparams, rows: usize, logit_rows: usize) -> Result<Arena, String> {
        let (ne, k) = (hp.n_embd, hp.n_expert_used);
        let mut bufs = Vec::new();
        let mut take = |n: usize| -> Result<View, String> {
            let b = be.alloc((n * 4).max(16)).map_err(dev)?;
            bufs.push(b);
            Ok(b.into())
        };
        let streams = (0..n_streams(hp)).map(|_| take(rows * ne)).collect::<Result<Vec<_>, _>>()?;
        let qw = hp.n_embd_attn();
        let dyn_w = hp.n_head_kv * hp.n_conv;
        Ok(Arena {
            streams,
            emb: take(rows * ne)?,
            att_in: take(rows * 3 * ne)?,
            mixed: take(rows * 3 * ne)?,
            msg: take(rows * 4 * ne)?,
            q: take(rows * qw)?,
            k: take(rows * hp.n_embd_kv())?,
            v: take(rows * hp.n_embd_kv())?,
            r: take(rows * hp.n_head * hp.n_relative)?,
            gate: take(rows * qw)?,
            sink: take(rows * hp.n_head)?,
            k_dyn: take(rows * dyn_w)?,
            v_dyn: take(rows * dyn_w)?,
            o: take(rows * qw)?,
            proj: take(rows * ne)?,
            h: take(rows * ne)?,
            h2: take(rows * ne)?,
            ids: take(rows * k)?,
            wts: take(rows * k)?,
            gu: take(rows * k * 2 * hp.n_ff_exp)?,
            act: take(rows * k * hp.n_ff_exp)?,
            dn: take(rows * k * ne)?,
            head_in: take(logit_rows * ne)?,
            logits_pad: take(logit_rows * hp.n_vocab_padded)?,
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

/// A stream of `all` that is not in `in_use`.
pub fn fresh(all: &[View], in_use: &[View]) -> Result<View, String> {
    all.iter().copied().find(|s| !in_use.contains(s)).ok_or_else(|| "inkling batch: out of residual streams".to_string())
}
