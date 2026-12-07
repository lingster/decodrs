//! Device operations of the `qwen4exp` forward pass (Qwen3.8-Flash-Next)
//! beyond the quantized linears, for **many sequences per call**
//! (`docs/qwen4exp-architecture.md`, sections 4-8).
//!
//! # Reused from the Inkling ops
//!
//! * The row model: [`InkRows`] (a pass is a list of rows (sequence,
//!   position); a row's result depends only on its own inputs and its own
//!   sequence's state and earlier rows of that sequence in the call).
//! * [`KvPages`] (plain page tables, `wrap = 0`) inside [`Q4Pages`], and
//!   [`ConvState`] as the generic "one block of state per sequence" handle
//!   (GDN conv history, GDN recurrent state, PLE conv history).
//! * [`InkDense`] for the BF16 small linears (`ssm_alpha`, `ssm_beta`,
//!   `ple_value`, indexer `q_proj` / `k_proj`): [`Qwen4Ops::q4_linear_small`].
//! * `linear_q*` of [`crate::Backend`] for every quantized matrix, including
//!   `linear_q_experts_glu` (routed gate/up), `linear_q_experts`
//!   (`x_per_slot`, routed down), `linear_q_glu` (shared gate/up);
//!   `top_candidates_rows` for sampling.
//!
//! Not reused: `gdn_delta` (its q/k L2 norm is `x / max(|x|, eps)`, here
//! `x / sqrt(|x|^2 + eps)`; its gate is silu, here sigmoid), `ink_router`
//! (sigmoid + bias, here softmax), `ink_attention` (relative bias, sink,
//! no position list), `attention_paged` (one sequence, contiguous range).
//!
//! # Launch budget
//!
//! 48 blocks with two mixers each. Every mixer except block 0's first is
//! preceded by a combine, so [`Q4Mix`] takes the combine (and the MoE
//! weighted sum with the shared expert) as its input stage. A GDN block is
//! then `mix, projections, q4_gdn, ssm_out`; an attention block
//! `mix, projections, q4_attn_prep, [q4_select], q4_attention, attn_output`;
//! an FFN `mix, q4_router, experts glu, experts down, shared glu, shared down`.
//! A backend may run one op as several launches.

mod attn;
mod dflash;
mod hc;
mod ops;

pub use attn::{Q4Attn, Q4AttnPrep, Q4Gdn, Q4IdxPrep, Q4Select};
pub use dflash::{DFlashAttn, DFlashCapFeat, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16};
pub use hc::{mix_q_composed, Q4HcLo, Q4HcPost, Q4HcPre, Q4MixQ};
pub use ops::Qwen4Ops;

pub use crate::ink::{ConvState, InkDense, InkRows, KvPages};
use crate::{DType, View};

/// Bytes per 256-dim KV head in planar Q4_0 format: 128 bytes of packed
/// 4-bit unsigned-biased codes (`q = clamp(rni(x / d), -7, 7) + 8`, 2 per byte)
/// followed by 16 bytes of 8 f16 scales (one per 32 dims).
pub const Q4_KV_HEAD_BYTES: usize = 144;

/// The full-attention cache of one block: K/V rows ([`KvPages`]) and, in
/// the same blocks of the same pool, the indexer's raw and pooled keys.
///
/// For position `p` of sequence `s` in block `b` (as [`KvPages`] finds it):
/// raw key (f16 `[idx_hd]`) at `pool + b * block_bytes + raw_off +
/// (p % page_rows) * idx_hd * 2`; the pooled key of the pool holding `p`
/// (pool `j = p / ratio`, f16 `[idx_hd]`) at `pool + b * block_bytes +
/// pooled_off + ((p % page_rows) / ratio) * idx_hd * 2`. `page_rows` is a
/// multiple of `ratio`, so a pool never straddles two blocks.
/// When `kv_q4` is true, K and V rows are stored in planar Q4_0 (`144 B` per
/// 256-dim head) while indexer raw and pooled keys remain f16.
#[derive(Clone, Copy, Debug)]
pub struct Q4Pages {
    pub kv: KvPages,
    pub raw_off: usize,
    pub pooled_off: usize,
    pub kv_q4: bool,
}

/// What a [`Q4Mix`] adds to the streams before mixing them.
#[derive(Clone, Copy, Debug)]
pub enum Q4Out {
    /// A block output `[R][n]` (`ssm_out` / `attn_output`).
    Plain(View),
    /// The FFN output, per row and element in this order:
    /// `o = 0; o += src[t][j] * wts[t][j]` for `j = 0..k`; `o += shared[t] * sgate[t]`.
    /// `src: [R][k][n]` (routed down products), `wts: [R][k]`,
    /// `shared: [R][n]`, `sgate: [R]` (already through the sigmoid).
    Moe { src: View, wts: View, k: usize, shared: View, sgate: View },
}

/// The combine before a mixer: `res[t][s] += out[t] * (2 * sigmoid(inj[t][s]))`
/// for `s = 0..hc` (spec 5.1), `inj: [R][hc]` from the previous mixer.
#[derive(Clone, Copy, Debug)]
pub struct Q4Add {
    pub out: Q4Out,
    pub inj: View,
}

/// [`Qwen4Ops::q4_mix`]: combine (optional), then the hyper-connection
/// mixer (spec 5.1), per row `t`:
///
/// ```text
/// add:     res[t][s] += out[t] * 2 sigmoid(inj_prev[t][s])           (written back to res)
/// xn_s     = res[t][s] / sqrt(mean(res[t][s]^2) + eps) * norm[s]      s = 0..hc, n each
/// lo       = silu( (down xn) * (1/hc) )                               [rank]
/// g        = up lo                                                    [hc][n]
/// cur[t]   = ( sum_{s = 0..hc in order} xn_s * sigmoid(g_s) ) * (1/hc) [n]
/// inj[t]   = (inject xn) * (1/hc)                                     [hc]   (if `inject`)
/// ```
///
/// The three projections (down, inject, up) take their weights rounded to
/// f16 (`f16(w)`) and their activations (`xn`, `silu(..)`) as two f16 parts
/// `f16(x) + f16(x - f16(x))` (round to nearest even, subnormals kept) and
/// sum exact products: the tensor-core definition, the same for every row
/// count (`cpu_q4::mix_tc_round2`; the device sums in f32 mma in a fixed
/// order, each chunk's high part then its low part). `DECODRS_Q4_MIX_P1=0`
/// selects single f16 activations (device and CPU), `DECODRS_Q4_MIX_F32=1`
/// the earlier unrounded f32 definition on the CPU backend, for comparison.
#[derive(Clone, Copy, Debug)]
pub struct Q4Mix {
    pub n_rows: usize,
    /// Stream width (2560).
    pub n: usize,
    /// Streams (4).
    pub hc: usize,
    /// Low rank (320).
    pub rank: usize,
    /// `[R][hc][n]` f32 streams; written only when `add` is given.
    pub res: View,
    pub add: Option<Q4Add>,
    /// f32 `[hc * n]` grouped-norm gamma.
    pub norm: View,
    /// `[rank][hc * n]`, `[hc * n][rank]`, `[hc][hc * n]` of `dtype` (BF16).
    pub down: View,
    pub up: View,
    pub inject: Option<View>,
    pub dtype: DType,
    /// Out: `[R][n]` block input.
    pub cur: View,
    /// Out: `[R][hc]` combine logits of the next combine (when `inject`).
    /// May be the same memory as `add.inj`.
    pub inj: View,
    pub eps: f32,
}

/// [`Qwen4Ops::q4_router`] (spec 5.5), per row `t`:
///
/// ```text
/// p       = softmax(W x[t])                            W: [n_exp][cols] of dtype
/// e_0..k  = the k largest p, descending, ties to the lower id
/// wts[j]  = p_{e_j} / max(sum_j p_{e_j}, 6.1035156e-5)
/// sgate   = sigmoid(<shared, x[t]>)                    shared: [cols] of dtype
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Q4Router {
    pub n_rows: usize,
    pub x: View,
    pub w: View,
    pub shared: View,
    pub dtype: DType,
    pub cols: usize,
    pub n_exp: usize,
    pub k: usize,
    /// Out: u32 `[R][k]` expert ids (for `linear_q_experts*`), f32 `[R][k]`
    /// weights, f32 `[R]` shared-expert gate.
    pub ids: View,
    pub wts: View,
    pub sgate: View,
}

/// [`Qwen4Ops::q4_ple`]: the n-gram block (spec 5.2) applied to the streams
/// arriving at block 1, per row `t` at position `p` (`N = hc * n`):
///
/// ```text
/// add:  res[t][s] += out[t] * 2 sigmoid(inj[t][s])   (the pending combine, as in Q4Mix)
/// key   = gnorm_{norm_key}(key_raw[t])          q = gnorm_{norm_query}(res[t])      [hc][n]
/// d_s   = <key_s, q_s> / sqrt(n);  gate_s = sigmoid(sgn(d_s) sqrt(max(|d_s|, 1e-6)))   sgn(0) = 0
/// g_s   = value[t] * gate_s                     c = gnorm_{norm_conv}(g)              [N]
/// conv  = sum_{i < n_conv} taps[ch][i] * c_{p - (n_conv - 1 - i) * dil}[ch]
/// res[t][ch] += g[ch] + silu(conv[ch])
/// ```
/// `c` of earlier positions comes from earlier rows of the row's sequence
/// in the call, then from `hist`; positions before 0 read as 0 (a new
/// sequence's `hist` is zeroed by its owner). Afterwards `hist` holds `c`
/// of the sequence's last `(n_conv - 1) * dil` positions,
/// `[(n_conv - 1) * dil][N]` f32, oldest first.
#[derive(Clone, Copy, Debug)]
pub struct Q4Ple<'a> {
    pub rows: &'a InkRows,
    /// `[R][N]` = `ple_key(emb)`, `[R][n]` = `ple_value(emb)`.
    pub key_raw: View,
    pub value: View,
    /// `[R][hc][n]` streams, updated in place.
    pub res: View,
    /// The combine of the previous block's FFN, applied first (block 1's
    /// streams are not complete before it).
    pub add: Option<Q4Add>,
    /// f32 `[N]` each.
    pub norm_key: View,
    pub norm_query: View,
    pub norm_conv: View,
    /// f32 `[N][n_conv]`, tap `n_conv - 1` = the current position.
    pub taps: View,
    pub hist: ConvState,
    pub n: usize,
    pub hc: usize,
    pub n_conv: usize,
    pub dil: usize,
    pub eps: f32,
}

/// The RoPE table the ops read: `[n_pos][n_rot / 2][2]` f32 (cos, sin) of
/// `pos * theta_i`, `theta_i` by repeated f32 multiplication with
/// `base^(-2 / n_rot)` exactly as ggml (and `decodrs_model::ops::rope_table`).
pub fn rope_table(n_pos: usize, n_rot: usize, base: f32) -> Vec<f32> {
    let scale = base.powf(-2.0 / n_rot as f32);
    let mut out = Vec::with_capacity(n_pos * n_rot);
    for p in 0..n_pos {
        let mut theta = p as f32;
        for _ in 0..n_rot / 2 {
            out.push(theta.cos());
            out.push(theta.sin());
            theta *= scale;
        }
    }
    out
}
