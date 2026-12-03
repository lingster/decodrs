//! Device operations of the `inkling2_loop` forward pass (Inkling-2-Mini)
//! beyond the Q8_0 / NVFP4 linears, for **many sequences per call**
//! (`docs/inkling2-architecture.md`, section 8, items 3-11).
//!
//! # The row model
//!
//! Every op works on the `R` rows of a pass ([`InkRows`]). A row is one
//! token of one sequence at one position; the rows of a sequence are
//! contiguous and in position order; a single-sequence evaluation is the
//! special case of one span. **Row `t`'s results depend only on row `t`'s
//! inputs and its own sequence's state** (and, for the sequence-dependent
//! ops, on the rows of its own sequence at lower positions in the same
//! call), never on which other sequences are in the call or where the call
//! was cut. The CPU implementation in `cpu_ink/` is the definition of
//! correct; device kernels may differ in rounding only.
//!
//! # Memory a sequence owns
//!
//! * **Keys and values** in blocks of a pool ([`KvPages`]): f16 rows of
//!   `n_head_kv * hd`, `page_rows` positions per block, addressed through a
//!   per-sequence table of u32 block ids. Full-attention slots use the
//!   sequence's page table directly; sliding slots use a ring of `wrap`
//!   blocks (position `p` lives in entry `(p / page_rows) % wrap`), so a
//!   sliding cache costs a constant amount per sequence.
//! * **Conv history** ([`ConvState`]): the raw inputs of the last `n_conv - 1`
//!   positions, `[n_conv - 1][channels]` f32, oldest first, one block per
//!   sequence.
//!
//! # Launch budget
//!
//! A token makes 48 layer visits, so the ops are cut where a fused kernel
//! is natural: one op for the depth mix and its norms, one for everything
//! between the projections and attention ([`InkAttnPrep`]: conv, clips, RMS,
//! tau, K/V append), attention with its gate, one conv that also forms the
//! MoE weighted sum and adds the residual, the router, SiLU-free `situ`.

mod ops;

pub use ops::{unimplemented_on_device, InklingOps};

use crate::{DType, View};

/// The rows of a pass, uploaded once per pass and shared by all its ops.
#[derive(Clone, Copy, Debug)]
pub struct InkRows {
    pub n_rows: usize,
    pub n_seqs: usize,
    /// u32 `[n_rows]`: absolute position of each row.
    pub pos: View,
    /// u32 `[n_rows]`: the row's sequence, an index `< n_seqs` into every
    /// per-sequence table of the call.
    pub seq: View,
    /// u32 `[n_seqs][2]`: (first row, number of rows) of each sequence.
    pub span: View,
    /// Host hints for launch planning: the largest `pos + 1` and the
    /// largest number of rows of one sequence.
    pub max_kv: usize,
    pub max_seq_rows: usize,
}

/// Where the key/value rows of one cache slot (layer visit) live.
///
/// Row of position `p` of sequence `s`: block
/// `b = table[s * table_stride + e]` with `e = p / page_rows` (or
/// `(p / page_rows) % wrap` when `wrap > 0`); key row at
/// `pool + b * block_bytes + k_off + (p % page_rows) * row_bytes`, value
/// row likewise at `v_off`, `row_bytes = n_head_kv * hd * 2` (f16).
/// With a ring (`wrap > 0`) a call may hold at most
/// `wrap * page_rows - window + 1` rows of one sequence.
#[derive(Clone, Copy, Debug)]
pub struct KvPages {
    pub pool: View,
    /// u32 `[n_seqs][table_stride]` block ids.
    pub table: View,
    pub table_stride: usize,
    /// 0: a plain page table; otherwise the ring length in blocks.
    pub wrap: usize,
    pub page_rows: usize,
    pub block_bytes: usize,
    pub k_off: usize,
    pub v_off: usize,
}

/// The conv history of one conv of one slot: for sequence `s`,
/// `[n_conv - 1][channels]` f32, oldest first, at
/// `pool + blocks[s] * block_bytes + off`.
#[derive(Clone, Copy, Debug)]
pub struct ConvState {
    pub pool: View,
    /// u32 `[n_seqs]`: each sequence's state block.
    pub blocks: View,
    pub block_bytes: usize,
    pub off: usize,
}

/// The input of [`InklingOps::ink_conv`].
#[derive(Clone, Copy, Debug)]
pub enum ConvIn {
    /// `[R][channels]`.
    Plain(View),
    /// The MoE output: `x[t] = sum_{j < k} w[t][j] * src[t][j]`, summed in
    /// slot order from 0, `src: [R][k][channels]`, `w: [R][k]`.
    Weighted { src: View, w: View, k: usize },
}

/// [`InklingOps::ink_conv`]: `y[t][c] = [res[t][c] +] (x[t][c] + s[t][c]) / sqrt(n_conv + 1)`,
/// `s[t][c] = sum_{i < n_conv} taps[c][i] * x[t - n_conv + 1 + i][c]` (tap
/// `n_conv - 1` = the row itself), earlier positions from the row's own
/// sequence: rows before it in the call, then the state. Afterwards every
/// sequence's state holds the raw inputs of its last `n_conv - 1` positions.
#[derive(Clone, Copy, Debug)]
pub struct InkConv<'a> {
    pub rows: &'a InkRows,
    pub x: ConvIn,
    /// f32 `[channels][n_conv]`.
    pub taps: View,
    pub state: ConvState,
    /// `[R][channels]` residual, or `None`. May equal `y`.
    pub res: Option<View>,
    /// `[R][channels]`.
    pub y: View,
    pub channels: usize,
    pub n_conv: usize,
}

/// [`InklingOps::ink_attn_prep`]: everything between an attention layer's
/// projections and its attention, per row `t` at position `p` (spec 5.4):
///
/// ```text
/// k = conv(k_raw, k_taps, dyn = k_dyn)        v = conv(v_raw, v_taps, dyn = v_dyn)
/// k = clip_qk(k) per head                     v = rms(v) per head, eps
/// q = clip_qk(q * q_scale) per head           r = clip_rel(r * r_scale) per head
/// tau = Some: q *= tau(p), r *= tau(p),  tau(p) = 1 + alpha ln(max(1, (p + 1) / floor))
/// append k, v (f16) at p in `kv`
/// ```
///
/// `conv` is [`InkConv`]'s without residual; with dynamic taps
/// `s += sum_{lag < n_conv} dyn[t][c / hd][lag] * x[t - lag][c]` and the
/// divisor is `sqrt(2 n_conv + 1)`. `clip_c(x) = x / max(|x|_2, c) * c`.
#[derive(Clone, Copy, Debug)]
pub struct InkAttnPrep<'a> {
    pub rows: &'a InkRows,
    /// In: raw `[R][n_head * hd]`; out: the attention queries (in place).
    pub q: View,
    /// In: raw `[R][n_head * n_rel]`; out: the relative queries (in place).
    pub r: View,
    /// Raw `[R][n_head_kv * hd]` projections, read only.
    pub k: View,
    pub v: View,
    /// Dynamic taps `[R][n_head_kv * n_conv]`, element `head * n_conv + lag`
    /// (full-attention slots), or `None`.
    pub k_dyn: Option<View>,
    pub v_dyn: Option<View>,
    /// f32 `[n_head * hd]` and `[n_head * n_rel]` per-channel pre-scales.
    pub q_scale: View,
    pub r_scale: View,
    /// f32 `[n_head_kv * hd][n_conv]` static taps.
    pub k_taps: View,
    pub v_taps: View,
    pub k_state: ConvState,
    pub v_state: ConvState,
    pub kv: KvPages,
    /// `(floor, alpha)` on full-attention slots.
    pub tau: Option<(usize, f32)>,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub n_rel: usize,
    pub n_conv: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub eps: f32,
}

/// [`InklingOps::ink_attention`] (spec 5.4), per row `t` at `p`, head `h`,
/// kv head `g = h / (n_head / n_head_kv)`, over the visible positions `j`
/// of the row's sequence (`j <= p`, and `p - j < window` if `window > 0`):
///
/// ```text
/// bias(d) = (d < extent ? <r[t][h], rel_bias[d]> : 0) - sink[t][h]
/// s_j     = <q[t][h], K_j[g]> * scale + bias(p - j)
/// o[t][h] = sum_j exp(s_j) V_j[g] / (1 + sum_j exp(s_j))       (a zero sink logit)
/// out     = gate ? o * sigmoid(gate[t]) : o
/// ```
#[derive(Clone, Copy, Debug)]
pub struct InkAttn<'a> {
    pub rows: &'a InkRows,
    /// `[R][n_head][hd]` f32.
    pub q: View,
    /// `[R][n_head][n_rel]` f32.
    pub r: View,
    /// `[R][n_head]` f32.
    pub sink: View,
    /// f32 `[extent][n_rel]`.
    pub rel_bias: View,
    pub extent: usize,
    /// 0 = full attention.
    pub window: usize,
    pub kv: KvPages,
    /// `[R][n_head * hd]` f32, or `None`.
    pub gate: Option<View>,
    /// `[R][n_head * hd]` f32.
    pub out: View,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub n_rel: usize,
    pub scale: f32,
    /// Leading positions (a multiple of `kv.page_rows`) whose pages are the
    /// same blocks for every sequence of the call, so their keys and values
    /// may be read once for all rows; 0 = no sharing. A hint only: results
    /// are bitwise the same for any valid value (the CPU ignores it). Used on
    /// full-attention slots (`window == 0`).
    pub shared_keys: usize,
}

/// [`InklingOps::ink_mix`]: attention over depth (spec 5.1), per row:
/// `s_i = rms(states[i][t])` (eps `eps`, no weight),
/// `p = softmax_i(<query[q], s_i> / sqrt(n))`, `m_q = sum_i p_i s_i` (in the
/// order of `states`), then `out[q][t] = post ? norm_{post[q]}(m_q) : m_q`
/// (weighted RMS norm, eps `post_eps`). The output is **query-major**: one
/// contiguous `[R][n]` plane per query, ready to feed a linear.
#[derive(Clone, Copy, Debug)]
pub struct InkMix<'a> {
    pub n_rows: usize,
    pub n: usize,
    /// Each `[R][n]` f32; at most [`MIX_MAX_STATES`].
    pub states: &'a [View],
    /// f32 `[n_q][n]`.
    pub query: View,
    pub n_q: usize,
    /// `[n_q][R][n]`.
    pub out: View,
    pub eps: f32,
    /// One `[n]` weight per query, or `None`.
    pub post: Option<&'a [View]>,
    pub post_eps: f32,
}

/// States one [`InkMix`] may take (4 residual blocks and the current one).
pub const MIX_MAX_STATES: usize = 8;

/// [`InklingOps::ink_control`]: the loop controller (spec 5.2), per row:
///
/// ```text
/// g   = down([rms(cur); rms(msg)])                   rank
/// y   = (cur - tanh(forget(g)) * cur) + tanh(gain(g)) * msg
/// out = post ? norm_post(y) : y
/// ```
#[derive(Clone, Copy, Debug)]
pub struct InkControl {
    pub n_rows: usize,
    pub n: usize,
    pub rank: usize,
    /// Row `t` at `cur + t * cur_stride` (f32 units), `[n]`.
    pub cur: View,
    pub cur_stride: usize,
    pub msg: View,
    pub msg_stride: usize,
    /// f32 `[rank][2n]`, `[n][rank]`, `[n][rank]`.
    pub down: View,
    pub gain: View,
    pub forget: View,
    /// `[R][n]`; must not overlap the inputs.
    pub out: View,
    pub eps: f32,
    pub post: Option<View>,
    pub post_eps: f32,
}

/// One product of [`InklingOps::ink_linear_small`]: `y[t] = W x[t]`,
/// `W: [rows][cols]` F32 or BF16, accumulated in at least f32.
#[derive(Clone, Copy, Debug)]
pub struct InkDense {
    pub w: View,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    /// `[R][cols]`, `[R][rows]`.
    pub x: View,
    pub y: View,
}

/// [`InklingOps::ink_router`] (spec 5.6): per row,
/// `p = sigmoid(W x)` (`W: [n_exp][cols]` f32), the `k` best of
/// `p + bias` (ties to the lower id) in descending order, and
/// `w_j = p_{e_j} / (sum_j p_{e_j} + 1e-20) * scale`.
#[derive(Clone, Copy, Debug)]
pub struct InkRouter {
    pub n_rows: usize,
    pub x: View,
    pub w: View,
    pub bias: Option<View>,
    pub cols: usize,
    pub n_exp: usize,
    pub k: usize,
    pub scale: f32,
    /// Out: u32 `[R][k]` expert ids (for `linear_q_experts`), f32 `[R][k]` weights.
    pub ids: View,
    pub wts: View,
}
