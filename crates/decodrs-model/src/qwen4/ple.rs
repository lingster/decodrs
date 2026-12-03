//! The n-gram hash embedding ("PLE", upstream `build_inp_ple` /
//! `llm_graph_input_qwen4exp_ple::set_input` / `build_ple`).
//!
//! Rows (host side, per token at position p):
//! ```text
//! ctx[0] = tok[p];  for s in 1..n: ctx[s] = tok[p-s], or EOS once an EOS or the
//!          sequence start has been crossed (the token's own EOS does not cut)
//! mixed_n = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])   (u64, wrapping), n = 2..=N
//! row[h]  = mixed_n % vocab[h] + offset[h]       heads h = (n-2)*per_gram .. (n-1)*per_gram
//! emb     = concat_h table[row[h]]               [n_heads * head_dim] = [n_embd]
//! ```
//! Block (before the token mixer of the PLE layer), per token, `x` = streams:
//! ```text
//! key   = grouped_norm(ple_key(emb)) ;  q = grouped_norm(x)          [hc][n_embd]
//! d_s   = <key_s, q_s> / sqrt(n_embd);  gate_s = sigmoid(sgn(d_s) sqrt(max(|d_s|, 1e-6)))
//! g_s   = ple_value(emb) * gate_s                                    [hc][n_embd]
//! c     = grouped_norm(g)                                            conv input
//! conv  = sum_k w[ch][k] c[ch][p - (K-1-k)*N]                         depthwise, dilation N
//! x_s  += g_s + silu(conv_s)
//! ```

use crate::inkling::mat::Mat;
use crate::ops::{sigmoid, silu};

use super::hparams::{PleParams, Qwen4Hparams};
use super::norm::grouped_rms_norm;
use super::weights::PleWeights;

/// Table rows of one token: `tok` and its predecessors `prev` (nearest
/// first, `prev[0]` = the previous token; shorter at the sequence start).
pub fn ngram_rows(p: &PleParams, tok: u32, prev: &[u32]) -> Vec<u32> {
    let n = p.ngram_size;
    let eos = p.eos as u64;
    let mut ctx = vec![tok as u64; n];
    let mut cut = false;
    for s in 1..n {
        let t = if cut { None } else { prev.get(s - 1).copied() };
        cut = cut || t.is_none() || t == Some(p.eos);
        ctx[s] = if cut { eos } else { t.unwrap() as u64 };
    }
    let mut rows = Vec::with_capacity(p.n_heads());
    for len in 2..=n {
        let mut mixed = ctx[0].wrapping_mul(p.multipliers[0]);
        for j in 1..len {
            mixed ^= ctx[j].wrapping_mul(p.multipliers[j]);
        }
        let base = (len - 2) * p.heads_per_ngram;
        for h in base..base + p.heads_per_ngram {
            rows.push((mixed % p.head_vocab_sizes[h] + p.head_offsets[h]) as u32);
        }
    }
    rows
}

/// The embeddings `[T][n_embd]` of `tokens`, following `recent` (the
/// sequence's tokens before them, oldest first). Rows are decoded from the
/// mapped table one at a time.
pub fn embed(p: &PleParams, table: &Mat, recent: &[u32], tokens: &[u32]) -> Vec<f32> {
    let hd = p.head_dim;
    let all: Vec<u32> = recent.iter().chain(tokens).copied().collect();
    let mut out = vec![0.0f32; tokens.len() * p.n_heads() * hd];
    for (i, &tok) in tokens.iter().enumerate() {
        let at = recent.len() + i;
        let prev: Vec<u32> = all[..at].iter().rev().take(p.ngram_size - 1).copied().collect();
        for (h, &r) in ngram_rows(p, tok, &prev).iter().enumerate() {
            table.decode_row(r as usize, &mut out[(i * p.n_heads() + h) * hd..][..hd]);
        }
    }
    out
}

/// Apply the block to the streams `res` (`[T][hc][n_embd]`) in place;
/// `hist` is the conv input of the previous `conv_hist()` tokens (updated).
pub fn ple_block(hp: &Qwen4Hparams, w: &PleWeights, emb: &[f32], res: &mut [f32], hist: &mut Vec<f32>) {
    let p = hp.ple.as_ref().expect("PLE parameters");
    let (ne, hc, hd) = (hp.n_embd, hp.hc, hp.hc_dim());
    let n_tok = res.len() / hd;
    let key = grouped_rms_norm(&w.key.matmul(emb, n_tok), &w.norm_key, ne, hp.eps);
    let value = w.value.matmul(emb, n_tok);
    let query = grouped_rms_norm(res, &w.norm_query, ne, hp.eps);
    let mut gated = vec![0.0f32; n_tok * hd];
    for t in 0..n_tok {
        for s in 0..hc {
            let o = t * hd + s * ne;
            let d = crate::ops::dot(&key[o..o + ne], &query[o..o + ne]) / (ne as f32).sqrt();
            let sgn = if d > 0.0 { 1.0 } else if d < 0.0 { -1.0 } else { 0.0 };
            let gate = sigmoid(sgn * d.abs().max(1e-6).sqrt());
            gated[o..o + ne].iter_mut().zip(&value[t * ne..][..ne]).for_each(|(g, &v)| *g = v * gate);
        }
    }
    let normed = grouped_rms_norm(&gated, &w.norm_conv, ne, hp.eps);

    // depthwise causal conv with dilation N over [history | this chunk]
    let (k, dil, nh) = (p.conv_kernel, p.ngram_size, p.conv_hist());
    let window: Vec<f32> = hist.iter().chain(&normed).copied().collect();
    for t in 0..n_tok {
        for ch in 0..hd {
            let mut sum = 0.0f32;
            for tap in 0..k {
                let at = nh + t - (k - 1 - tap) * dil;
                sum += w.conv[ch * k + tap] * window[at * hd + ch];
            }
            let r = &mut res[t * hd + ch];
            *r += gated[t * hd + ch] + silu(sum);
        }
    }
    *hist = window[n_tok * hd..].to_vec();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> PleParams {
        PleParams {
            layer: 1,
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            eos: 7,
            image_token: 0,
            head_dim: 4,
            multipliers: vec![3, 5, 11],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![97, 89, 83, 79],
        }
    }

    #[test]
    fn hash_window_and_eos_cut() {
        let p = params();
        // tokens 2 <- 4 <- 9: mixed2 = 9*3 ^ 4*5, mixed3 = mixed2 ^ 2*11
        let m2 = 27u64 ^ 20;
        let m3 = m2 ^ 22;
        assert_eq!(ngram_rows(&p, 9, &[4, 2]), vec![(m2 % 97) as u32, (m2 % 89 + 100) as u32, (m3 % 83 + 200) as u32, (m3 % 79 + 300) as u32]);
        // sequence start: missing predecessors read as EOS
        assert_eq!(ngram_rows(&p, 9, &[4]), ngram_rows(&p, 9, &[4, 7]));
        assert_eq!(ngram_rows(&p, 9, &[]), ngram_rows(&p, 9, &[7, 7]));
        // an EOS predecessor cuts everything before it
        assert_eq!(ngram_rows(&p, 9, &[7, 2]), ngram_rows(&p, 9, &[7, 7]));
        // the token's own EOS does not cut
        assert_ne!(ngram_rows(&p, 7, &[4, 2]), ngram_rows(&p, 7, &[7, 7]));
    }
}
