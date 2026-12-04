//! Activation buffers of a pass, sized once for `max_rows` rows and
//! `logit_rows` rows of logits.

use decodrs_gpu::{Backend, Buf, View};

use super::super::hparams::Qwen4Hparams;
use super::memory::dev;

pub struct Arena {
    /// The streams `[R][hc][n_embd]`.
    pub res: View,
    /// Mixer output `[R][n_embd]` and the combine logits of two mixers in turn `[R][hc]`.
    pub cur: View,
    pub inj: [View; 2],
    /// Scratch of a mixer on quantized projections: normed streams, low-rank
    /// activations, gate logits (untouched, so never allocated on a device,
    /// by models with dense mixers).
    pub hc_xn: View,
    pub hc_lo: View,
    pub hc_g: View,
    /// n-gram embedding `[R][n_embd]`, its key `[R][hc n_embd]` and value `[R][n_embd]`.
    pub emb: View,
    pub ple_key: View,
    pub ple_value: View,
    /// GDN: conv input, output gate, decay and write-gate logits.
    pub qkv: View,
    pub z: View,
    pub alpha: View,
    pub beta: View,
    /// Attention: `[q | gate]`, k, v, queries, indexer raw key / raw queries / queries, pools.
    pub qg: View,
    pub k: View,
    pub v: View,
    pub q: View,
    pub idx_raw: View,
    pub idx_qraw: View,
    pub idx_q: View,
    pub sel: View,
    /// Mixer output before its projection `[R][max(hv d, n_head hd)]`, block output `[R][n_embd]`.
    pub o: View,
    pub out: View,
    /// MoE: ids, weights, shared gate, activations, an up product when gate
    /// and up are separate, routed products, the shared expert's scratch and product.
    pub ids: View,
    pub wts: View,
    pub sgate: View,
    pub act: View,
    pub act_up: View,
    pub src: View,
    /// Shared expert scratch `[2][R][nff]`.
    pub sh_gu: View,
    pub shared: View,
    /// Output head: gathered rows `[L][n_embd]`, logits `[L][n_vocab]`.
    pub head_in: View,
    pub logits: View,
    pub logit_rows: usize,
    bufs: Vec<Buf>,
}

impl Arena {
    pub fn new<B: Backend>(be: &mut B, hp: &Qwen4Hparams, rows: usize, logit_rows: usize) -> Result<Arena, String> {
        let (ne, hd, k) = (hp.n_embd, hp.hc_dim(), hp.n_expert_used);
        let gdn_o = hp.gdn_v_heads() * hp.gdn_head_dim();
        let att_o = hp.n_head * hp.head_dim;
        let n_top = (hp.idx_top_k / hp.kpool().max(1)).max(1);
        let nff = hp.n_ff_exp.max(hp.n_ff_shexp);
        let mut bufs = Vec::new();
        let mut take = |n: usize| -> Result<View, String> {
            let b = be.alloc((n * 4).max(16)).map_err(dev)?;
            bufs.push(b);
            Ok(b.into())
        };
        Ok(Arena {
            res: take(rows * hd)?,
            cur: take(rows * ne)?,
            inj: [take(rows * hp.hc)?, take(rows * hp.hc)?],
            hc_xn: take(rows * hd)?,
            hc_lo: take(rows * (hp.hc_low_rank + hp.hc))?,
            hc_g: take(rows * hd)?,
            emb: take(rows * ne)?,
            ple_key: take(rows * hd)?,
            ple_value: take(rows * ne)?,
            qkv: take(rows * hp.gdn_conv_dim())?,
            z: take(rows * gdn_o)?,
            alpha: take(rows * hp.gdn_v_heads())?,
            beta: take(rows * hp.gdn_v_heads())?,
            qg: take(rows * 2 * att_o)?,
            k: take(rows * hp.n_head_kv * hp.head_dim)?,
            v: take(rows * hp.n_head_kv * hp.head_dim)?,
            q: take(rows * att_o)?,
            idx_raw: take(rows * hp.idx_head_dim)?,
            idx_qraw: take(rows * hp.idx_n_head * hp.idx_head_dim)?,
            idx_q: take(rows * hp.idx_n_head * hp.idx_head_dim)?,
            sel: take(rows * n_top)?,
            o: take(rows * gdn_o.max(att_o))?,
            out: take(rows * ne)?,
            ids: take(rows * k)?,
            wts: take(rows * k)?,
            sgate: take(rows)?,
            act: take(rows * k * nff)?,
            act_up: take(rows * k * nff)?,
            src: take(rows * k * ne)?,
            sh_gu: take(2 * rows * hp.n_ff_shexp)?,
            shared: take(rows * ne)?,
            head_in: take(logit_rows * ne)?,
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
