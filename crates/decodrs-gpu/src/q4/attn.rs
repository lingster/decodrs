//! Argument structs of the sequence-dependent `qwen4exp` ops: the gated
//! delta net, the attention prep with the indexer keys, the indexer's pool
//! selection and attention over a position list.

use super::{ConvState, InkRows, Q4Pages};
use crate::View;

/// [`super::Qwen4Ops::q4_gdn`]: a whole GDN block between its projections and
/// `ssm_out` (spec 5.3), per row `t` of sequence `s` at position `p`
/// (`C = 2 hk d + hv d` conv channels, `d` = head size):
///
/// ```text
/// y      = silu( sum_{i < n_conv} taps[ch][i] * qkv_{p - n_conv + 1 + i}[ch] )     [C]
/// q, k   = per key head: x * (1 / sqrt(mean(x^2) + l2_eps / d)) * (1 / sqrt(d))   (= x / sqrt(|x|^2 + l2_eps))
/// beta   = sigmoid(beta_raw[t][h]);  g = a[h] * softplus(alpha_raw[t][h] + dt_bias[h])
/// per value head h, key head h % hk:
///     S_h = exp(g) S_h;  S_h += beta (v_h - S_h k) k^T;  o_h = (S_h q) / sqrt(d)
/// out[t] = per head rms(o_h, eps) * norm * sigmoid(z[t])                           [hv d]
/// ```
/// `softplus(x) = x > 20 ? x : ln(1 + e^x)`. Earlier `qkv` rows come from the
/// sequence's earlier rows in the call, then from `conv`
/// (`[n_conv - 1][C]` f32, oldest first); the update is applied row by row
/// in position order. Afterwards `conv` holds the raw `qkv` of the last
/// `n_conv - 1` positions and `state` the recurrent state after the last row.
#[derive(Clone, Copy, Debug)]
pub struct Q4Gdn<'a> {
    pub rows: &'a InkRows,
    /// `[R][C]` raw `attn_qkv` output (`q[hk][d] | k[hk][d] | v[hv][d]`).
    pub qkv: View,
    /// `[R][hv]` raw `ssm_alpha` / `ssm_beta` outputs.
    pub alpha: View,
    pub beta: View,
    /// `[R][hv * d]` raw `attn_gate` output.
    pub z: View,
    /// f32 `[C][n_conv]`, tap `n_conv - 1` = the current position.
    pub taps: View,
    /// f32 `[hv]`: `ssm_dt.bias`, `ssm_a`.
    pub dt_bias: View,
    pub a: View,
    /// f32 `[d]` `ssm_norm`.
    pub norm: View,
    pub conv: ConvState,
    /// Recurrent state per sequence, f32 `[hv][d][d]`: element `(h, j, i)`
    /// at `(h * d + j) * d + i` is `S_h[j][i]` (value `j`, key `i`; row `j`
    /// contiguous, as [`crate::GdnArgs::state`]).
    pub state: ConvState,
    /// Out: `[R][hv * d]`, the input of `ssm_out`.
    pub out: View,
    pub hk: usize,
    pub hv: usize,
    pub d: usize,
    pub n_conv: usize,
    pub l2_eps: f32,
    pub eps: f32,
}

/// The indexer part of [`Q4AttnPrep`] (spec 5.4, "Indexer"), per row `t`
/// at position `p`:
///
/// ```text
/// append raw[t] (f16) as the raw key of p
/// if (p + 1) % ratio == 0:  pool j = p / ratio is complete:
///     pooled_j = rope_{ratio j}( rms(mean_{i < ratio} raw_{ratio j + i}, eps) * k_norm )   (f16)
/// q_out[t][h] = rope_p( rms(q_raw[t][h], eps) * q_norm )        h < idx_heads
/// ```
/// The mean is `(sum_{i in order} raw_i) / ratio` over the stored (f16)
/// raw keys. Raw keys of the pool's earlier positions come from earlier
/// rows of the call or the cache.
#[derive(Clone, Copy, Debug)]
pub struct Q4IdxPrep {
    /// `[R][idx_hd]` = `indexer.k_proj(cur)`, `[R][idx_heads * idx_hd]` = `indexer.q_proj(cur)`.
    pub raw: View,
    pub q_raw: View,
    /// f32 `[idx_hd]` each.
    pub k_norm: View,
    pub q_norm: View,
    /// Out: `[R][idx_heads][idx_hd]` indexer queries.
    pub q: View,
    pub idx_heads: usize,
    pub idx_hd: usize,
    pub ratio: usize,
}

/// [`super::Qwen4Ops::q4_attn_prep`]: everything between an attention block's
/// projections and the indexer / attention, per row `t` at position `p`:
///
/// ```text
/// q[t][h]  = rope_p( rms(qg[t][h][0..hd], eps) * q_norm )        h < n_head
/// k_g      = rope_p( rms(k[t][g], eps) * k_norm );  v_g = v[t][g]  g < n_head_kv
/// append k, v (f16) at p in `cache.kv`;  then the indexer part (if any)
/// ```
/// `rope_p` rotates NeoX pairs `(x[i], x[i + n_rot/2])`, `i < n_rot/2`,
/// with row `p` of `rope` ([`super::rope_table`]); dims `>= n_rot` unchanged.
#[derive(Clone, Copy, Debug)]
pub struct Q4AttnPrep<'a> {
    pub rows: &'a InkRows,
    /// `[R][n_head][2 hd]` raw `attn_q` output (`query | gate` per head), read only.
    pub qg: View,
    /// `[R][n_head_kv * hd]` raw `attn_k` / `attn_v` outputs.
    pub k: View,
    pub v: View,
    /// f32 `[hd]` each.
    pub q_norm: View,
    pub k_norm: View,
    /// f32 `[n_pos][n_rot / 2][2]`, `n_pos > max position`.
    pub rope: View,
    /// Out: `[R][n_head][hd]` queries.
    pub q: View,
    pub idx: Option<Q4IdxPrep>,
    pub cache: Q4Pages,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub n_rot: usize,
    pub eps: f32,
}

/// [`super::Qwen4Ops::q4_select`]: the indexer's choice of pools, per row
/// `t` at position `p` with `n_vis = (p + 1) / ratio` complete pools:
///
/// ```text
/// score_j = ( sum_{h < idx_heads in order} max(<q[t][h], pooled_j>, 0) ) * (1 / sqrt(idx_hd))   j < n_vis
/// sel[t]  = the n_top pools of highest score, ties to the lower index, ascending
/// ```
/// Rows with `n_vis <= n_top` (dense) leave `sel[t]` untouched. The pooled
/// keys of pools completed by earlier rows of the call are visible (the
/// prep of the same call stored them).
#[derive(Clone, Copy, Debug)]
pub struct Q4Select<'a> {
    pub rows: &'a InkRows,
    /// `[R][idx_heads][idx_hd]` from [`Q4IdxPrep::q`].
    pub q: View,
    pub cache: Q4Pages,
    /// Out: u32 `[R][n_top]` pool indices.
    pub sel: View,
    pub idx_heads: usize,
    pub idx_hd: usize,
    pub ratio: usize,
    pub n_top: usize,
}

/// [`super::Qwen4Ops::q4_attention`] (spec 5.4), per row `t` at position
/// `p`, head `h`, kv head `g = h / (n_head / n_head_kv)`, over the positions
/// `S` of the row's own sequence, ascending:
///
/// ```text
/// S       = 0..=p                                    if sel is None or n_vis <= n_top
///         = {ratio j .. ratio j + ratio - 1 : j in sel[t]} ∪ (n_vis ratio ..= p)   otherwise
/// o[t][h] = sum_{j in S} softmax_j(<q[t][h], K_j[g]> * scale) V_j[g]
/// out     = o * sigmoid(gate)          gate element (t, h, i) at gate + (t n_head + h) gate_stride + i
/// ```
/// `n_vis = (p + 1) / ratio`. K/V of the row's own position and of earlier
/// rows of the call were appended by the prep.
#[derive(Clone, Copy, Debug)]
pub struct Q4Attn<'a> {
    pub rows: &'a InkRows,
    /// `[R][n_head][hd]` from [`Q4AttnPrep::q`].
    pub q: View,
    /// f32, `gate_stride` apart per (row, head): `qg + hd` with stride `2 hd`.
    pub gate: View,
    pub gate_stride: usize,
    pub cache: Q4Pages,
    /// u32 `[R][n_top]` from [`Q4Select`], or `None`: dense causal.
    pub sel: Option<View>,
    pub ratio: usize,
    pub n_top: usize,
    /// Out: `[R][n_head * hd]`, the input of `attn_output`.
    pub out: View,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub scale: f32,
    /// Leading positions (a multiple of `cache.kv.page_rows`) whose blocks
    /// are the same for every sequence of the call: a hint, results are
    /// bitwise the same for any valid value (the CPU ignores it).
    pub shared_keys: usize,
}
