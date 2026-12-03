//! Attention over depth ("attention residuals", upstream `graph::mix`) and
//! the loop controllers (`graph::control`).

use super::kernels::{rms_norm_plain, softmax_scaled_inplace};
use super::weights::Ctrl;

/// eps of the un-weighted norms inside `mix` and `control` (hard-coded upstream).
const MIX_EPS: f32 = 1e-6;

/// Mix the earlier block outputs and `cur` with learned queries.
///
/// `blocks` are `[T][n]` each (oldest first), `cur` is `[T][n]`, `query` is
/// `[n_q][n]`. For each token, with states `s_0..s_m` = `norm(blocks..), norm(cur)`
/// (`norm` = RMS norm without weight, eps 1e-6):
///
/// ```text
/// p     = softmax_i( <query_q, s_i> / sqrt(n) )
/// out_q = sum_i p_i s_i
/// ```
///
/// Returns `[T][n_q][n]`.
pub fn mix(blocks: &[&[f32]], cur: &[f32], query: &[f32], n: usize) -> Vec<f32> {
    let n_tok = cur.len() / n;
    let n_q = query.len() / n;
    // upstream order: [norm(b_last), .., norm(b_0), norm(cur)]
    let mut states: Vec<Vec<f32>> = blocks.iter().rev().map(|b| rms_norm_plain(b, n, MIX_EPS)).collect();
    states.push(rms_norm_plain(cur, n, MIX_EPS));
    let scale = 1.0 / (n as f32).sqrt();
    let mut out = vec![0.0f32; n_tok * n_q * n];
    let mut p = vec![0.0f32; states.len()];
    for t in 0..n_tok {
        for (q, qv) in query.chunks_exact(n).enumerate() {
            for (pi, s) in p.iter_mut().zip(&states) {
                *pi = crate::ops::dot(&s[t * n..(t + 1) * n], qv);
            }
            softmax_scaled_inplace(&mut p, scale);
            let o = &mut out[(t * n_q + q) * n..][..n];
            for (i, ov) in o.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (pi, s) in p.iter().zip(&states) {
                    acc += pi * s[t * n + i];
                }
                *ov = acc;
            }
        }
    }
    out
}

/// Column `q` of a `[T][n_q][n]` mix result, as `[T][n]`.
pub fn column(mixed: &[f32], n_q: usize, q: usize, n: usize) -> Vec<f32> {
    mixed.chunks_exact(n_q * n).flat_map(|row| row[q * n..(q + 1) * n].iter().copied()).collect()
}

/// Blend a cross-pass message into a looped layer input:
///
/// ```text
/// g      = down([norm(cur); norm(msg)])          (rank)
/// gain   = tanh(gain(g)), forget = tanh(forget(g))
/// out    = (cur - forget * cur) + gain * msg
/// ```
pub fn control(cur: &[f32], msg: &[f32], ctrl: &Ctrl, n: usize) -> Vec<f32> {
    let n_tok = cur.len() / n;
    let (cn, mn) = (rms_norm_plain(cur, n, MIX_EPS), rms_norm_plain(msg, n, MIX_EPS));
    let mut pair = Vec::with_capacity(2 * n * n_tok);
    for t in 0..n_tok {
        pair.extend_from_slice(&cn[t * n..(t + 1) * n]);
        pair.extend_from_slice(&mn[t * n..(t + 1) * n]);
    }
    let g = ctrl.down.matmul(&pair, n_tok);
    let gain = ctrl.gain.matmul(&g, n_tok);
    let forget = ctrl.forget.matmul(&g, n_tok);
    (0..cur.len())
        .map(|i| (cur[i] - forget[i].tanh() * cur[i]) + gain[i].tanh() * msg[i])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_state_is_its_norm() {
        let cur = [3.0f32, 4.0];
        let out = mix(&[], &cur, &[0.5, -0.5], 2);
        let r = (12.5f32 + 1e-6).sqrt();
        assert!((out[0] - 3.0 / r).abs() < 1e-6 && (out[1] - 4.0 / r).abs() < 1e-6);
    }

    #[test]
    fn query_picks_the_aligned_state() {
        // a large query along +x prefers the block [1, 0] over cur [0, 1]
        let out = mix(&[&[1.0, 0.0]], &[0.0, 1.0], &[100.0, 0.0], 2);
        assert!(out[0] > 0.99 * 2f32.sqrt() && out[1] < 0.02);
    }
}
