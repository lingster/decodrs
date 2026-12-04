//! Full-attention block (upstream `build_layer_attn` / `build_attn_qsa`).
//!
//! ```text
//! [q_h | gate_h] = attn_q(x) per head (24 x 2 x 256)
//! q = rope(rms_norm(q_h) * q_norm);  k = rope(rms_norm(attn_k(x)_g) * k_norm);  v = attn_v(x)_g   (g = 2 kv heads)
//! o_h = softmax(q_h . k_{h/12, S} / 16) v_{h/12, S}    S = positions selected by the indexer (qsa.rs),
//!                                                       all of 0..=p on blocks without one
//! out = attn_output(o * sigmoid(gate))
//! ```
//! RoPE: NeoX pairing on the first `n_rot` (64) dims, base 1e7. The model's
//! interleaved M-RoPE sections give every pair the text position (all four
//! position components are `p` for text), i.e. plain RoPE.

use rayon::prelude::*;

use crate::inkling::Tracer;
use crate::ops::{dot, rms_norm, rope_inplace, rope_table, round_f16_inplace, sigmoid};

use super::hparams::Qwen4Hparams;
use super::qsa;
use super::state::AttnState;
use super::weights::AttnWeights;

/// One full-attention block on a chunk at positions `pos0..pos0 + T`.
#[allow(clippy::too_many_arguments)]
pub fn attn_block(
    hp: &Qwen4Hparams,
    w: &AttnWeights,
    x: &[f32],
    n_tok: usize,
    pos0: usize,
    st: &mut AttnState,
    f16: bool,
    tr: &mut Tracer<'_>,
) -> Vec<f32> {
    let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
    let q_full = w.wq.matmul(x, n_tok);
    let mut q = Vec::with_capacity(n_tok * nh * hd);
    let mut gate = Vec::with_capacity(n_tok * nh * hd);
    for head in q_full.chunks_exact(2 * hd) {
        q.extend_from_slice(&head[..hd]);
        gate.extend_from_slice(&head[hd..]);
    }
    let mut q = rms_norm(&q, &w.q_norm, hp.eps);
    let mut k = rms_norm(&w.wk.matmul(x, n_tok), &w.k_norm, hp.eps);
    let mut v = w.wv.matmul(x, n_tok);
    for t in 0..n_tok {
        let tab = rope_table(pos0 + t, hp.n_rot, hp.rope_freq_base);
        q[t * nh * hd..][..nh * hd].chunks_exact_mut(hd).for_each(|h| rope_inplace(h, &tab));
        k[t * nkv * hd..][..nkv * hd].chunks_exact_mut(hd).for_each(|h| rope_inplace(h, &tab));
    }
    if f16 {
        round_f16_inplace(&mut k);
        round_f16_inplace(&mut v);
    }
    st.k.extend_from_slice(&k);
    st.v.extend_from_slice(&v);

    // positions each token attends to
    let sel: Vec<Vec<usize>> = match &w.indexer {
        Some(iw) => {
            qsa::update_keys(hp, iw, x, n_tok, st, f16);
            let iq = qsa::queries(hp, iw, x, n_tok, pos0);
            let w = hp.idx_n_head * hp.idx_head_dim;
            let st = &*st;
            if tr.on() {
                // per token: best excluded score, last included score (0, 0 while dense)
                let m: Vec<f32> = (0..n_tok)
                    .flat_map(|t| {
                        let (a, b) = qsa::edge_margin(hp, st, &iq[t * w..][..w], pos0 + t).unwrap_or((0.0, 0.0));
                        [b, a]
                    })
                    .collect();
                tr.emit("qsa_edge", &m);
                // per token: the scores of pools 0, 1, 2 and of the chunk's last two
                // pools (-inf where not visible), the columns upstream's `indexer_score`
                // dump shows (for llama-eval-callback comparisons)
                let n_pool = st.idx_pooled.len() / hp.idx_head_dim;
                let cols = [0, 1, 2, n_pool.saturating_sub(2), n_pool.saturating_sub(1)];
                let s5: Vec<f32> = (0..n_tok)
                    .flat_map(|t| {
                        let s = qsa::scores(hp, st, &iq[t * w..][..w], pos0 + t);
                        cols.map(|j| s.get(j).copied().unwrap_or(f32::NEG_INFINITY))
                    })
                    .collect();
                tr.emit("indexer_score5", &s5);
                // the chunk's last token: the score of every pool it sees (one row of
                // `n_visible` values, not `[n_tokens][width]`), for comparing selections
                tr.emit("indexer_scores_last", &qsa::scores(hp, st, &iq[(n_tok - 1) * w..][..w], pos0 + n_tok - 1));
            }
            (0..n_tok).into_par_iter().map(|t| qsa::select(hp, st, &iq[t * w..][..w], pos0 + t)).collect()
        }
        None => (0..n_tok).map(|t| (0..=pos0 + t).collect()).collect(),
    };

    let (kc, vc) = (&st.k, &st.v);
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    let mut o = vec![0.0f32; n_tok * nh * hd];
    o.par_chunks_mut(hd).enumerate().for_each(|(idx, o)| {
        let (t, head) = (idx / nh, idx % nh);
        let g = head / group;
        let qv = &q[idx * hd..][..hd];
        let s: Vec<f32> = sel[t].iter().map(|&j| dot(qv, &kc[(j * nkv + g) * hd..][..hd]) * scale).collect();
        let max = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = s.iter().map(|&x| (x - max).exp()).collect();
        let inv = 1.0 / e.iter().sum::<f32>();
        for (&j, &e) in sel[t].iter().zip(&e) {
            let p = e * inv;
            o.iter_mut().zip(&vc[(j * nkv + g) * hd..][..hd]).for_each(|(o, &v)| *o += p * v);
        }
    });
    o.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= sigmoid(g));
    w.wo.matmul(&o, n_tok)
}
