//! The attention indexer of the compressed blocks (upstream `build_qsa_sel`
//! with `llama_memory_hybrid_idx`'s k-pool layout, "QSA").
//!
//! Positions of a sequence are grouped in order into pools of `R` (the
//! compress ratio, 4): pool `j` = positions `R j .. R j + R - 1`. A pool is
//! complete once its last position is cached; its key is computed once then:
//! ```text
//! raw_p      = indexer.k_proj(x_p)                                   [128], cached per position
//! pooled_j   = rope(rms_norm(mean(raw_{Rj..Rj+R-1})) * k_norm, pos R j)
//! ```
//! A token at position p sees the complete pools `j < (p+1)/R` and the tail
//! `p - (p+1)%R + 1 ..= p`. It scores the visible pools
//! ```text
//! q_h        = rope(rms_norm(indexer.q_proj(x_p)_h) * q_norm, pos p)  h = 0..4
//! score_j    = sum_h relu(<q_h, pooled_j>) / sqrt(128)
//! ```
//! and attends to the positions of its `top_k / R` best pools (all of them
//! while there are no more) plus the tail. Below `top_k + R` positions the
//! attention is therefore exactly dense and causal. Ties at the budget edge
//! go to the lower pool index here (upstream's order is unspecified).

use crate::ops::{dot, rms_norm, rope_inplace, rope_table, round_f16_inplace};

use super::hparams::Qwen4Hparams;
use super::state::AttnState;
use super::weights::IndexerWeights;

/// Append the raw keys of a chunk and complete the pools they finish.
/// `f16`: round raw and pooled keys to f16 as they are stored (upstream's cache).
pub fn update_keys(hp: &Qwen4Hparams, w: &IndexerWeights, x: &[f32], n_tok: usize, st: &mut AttnState, f16: bool) {
    let (id, r) = (hp.idx_head_dim, hp.kpool());
    let mut raw = w.k_proj.matmul(x, n_tok);
    if f16 {
        round_f16_inplace(&mut raw);
    }
    st.idx_raw.extend_from_slice(&raw);
    let n_pos = st.idx_raw.len() / id;
    let mut j = st.idx_pooled.len() / id;
    while (j + 1) * r <= n_pos {
        let mut mean = vec![0.0f32; id];
        for p in j * r..(j + 1) * r {
            mean.iter_mut().zip(&st.idx_raw[p * id..][..id]).for_each(|(m, &k)| *m += k);
        }
        mean.iter_mut().for_each(|m| *m /= r as f32);
        let mut k = rms_norm(&mean, &w.k_norm, hp.eps);
        rope_inplace(&mut k, &rope_table(j * r, hp.n_rot, hp.rope_freq_base));
        if f16 {
            round_f16_inplace(&mut k);
        }
        st.idx_pooled.extend_from_slice(&k);
        j += 1;
    }
}

/// Indexer queries `[T][n_head][head_dim]`, normed and rotated, for a chunk at `pos0..`.
pub fn queries(hp: &Qwen4Hparams, w: &IndexerWeights, x: &[f32], n_tok: usize, pos0: usize) -> Vec<f32> {
    let id = hp.idx_head_dim;
    let mut q = rms_norm(&w.q_proj.matmul(x, n_tok), &w.q_norm, hp.eps);
    for (t, qt) in q.chunks_exact_mut(hp.idx_n_head * id).enumerate() {
        let tab = rope_table(pos0 + t, hp.n_rot, hp.rope_freq_base);
        qt.chunks_exact_mut(id).for_each(|h| rope_inplace(h, &tab));
    }
    q
}

/// Scores of the pools visible at position `p` for one query `q` (`[n_head][head_dim]`).
pub fn scores(hp: &Qwen4Hparams, st: &AttnState, q: &[f32], p: usize) -> Vec<f32> {
    let (id, r) = (hp.idx_head_dim, hp.kpool());
    let n_vis = (p + 1) / r;
    let inv = 1.0 / (id as f32).sqrt();
    (0..n_vis)
        .map(|j| {
            let k = &st.idx_pooled[j * id..][..id];
            q.chunks_exact(id).map(|qh| dot(qh, k).max(0.0)).sum::<f32>() * inv
        })
        .collect()
}

/// The positions a token at `p` attends to, ascending.
pub fn select(hp: &Qwen4Hparams, st: &AttnState, q: &[f32], p: usize) -> Vec<usize> {
    let r = hp.kpool();
    let n_top = hp.idx_top_k / r;
    let n_vis = (p + 1) / r;
    if n_vis <= n_top {
        return (0..=p).collect();
    }
    let s = scores(hp, st, q, p);
    let mut idx: Vec<usize> = (0..n_vis).collect();
    idx.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    idx.truncate(n_top);
    idx.sort_unstable();
    let mut pos: Vec<usize> = idx.iter().flat_map(|&j| j * r..(j + 1) * r).collect();
    pos.extend(n_vis * r..=p);
    pos
}

/// The selection's `(n_top-th best score, (n_top+1)-th best score)` at `p`
/// when there are more pools than the budget: the margin that decides the
/// last pool in. For measuring how close the selection is to a tie.
pub fn edge_margin(hp: &Qwen4Hparams, st: &AttnState, q: &[f32], p: usize) -> Option<(f32, f32)> {
    let n_top = hp.idx_top_k / hp.kpool();
    let mut s = scores(hp, st, q, p);
    if s.len() <= n_top {
        return None;
    }
    s.sort_by(|a, b| b.total_cmp(a));
    Some((s[n_top - 1], s[n_top]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// tiny(): R = 4, top_k = 8 -> 2 pools; indexer keys of 4 dims, 2 heads.
    fn state_with_pools(pooled: &[[f32; 4]]) -> AttnState {
        AttnState { idx_pooled: pooled.iter().flatten().copied().collect(), ..Default::default() }
    }

    #[test]
    fn dense_until_the_budget_is_exceeded() {
        let hp = Qwen4Hparams::tiny();
        let st = state_with_pools(&[[1.0, 0.0, 0.0, 0.0]; 3]);
        let q = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        // p = 10: 2 complete pools (<= budget of 2), tail 8..=10
        assert_eq!(select(&hp, &st, &q, 10), (0..=10).collect::<Vec<_>>());
        // p = 11: 3 complete pools, budget 2, no tail
        assert_eq!(select(&hp, &st, &q, 11).len(), 8);
    }

    #[test]
    fn best_pools_plus_tail_and_ties_to_the_lower_index() {
        let hp = Qwen4Hparams::tiny();
        // pool 0 scores 0 (negative dots are rectified), pool 1 scores 2, pools 2 and 3 tie at 1
        let st = state_with_pools(&[[-1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
        let q = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        // p = 17: 4 complete pools, tail 16..=17; pools 1 and 2 win (2 beats 3 on the tie)
        let want: Vec<usize> = (4..12).chain(16..18).collect();
        assert_eq!(select(&hp, &st, &q, 17), want);
        assert_eq!(edge_margin(&hp, &st, &q, 17), Some((0.5, 0.5)));
        // p = 15: the token's own pool (3) competes and loses the tie: it does not see itself
        assert!(!select(&hp, &st, &q, 15).contains(&15));
    }
}
