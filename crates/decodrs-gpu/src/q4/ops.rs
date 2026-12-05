//! [`Qwen4Ops`]: the `qwen4exp` ops a backend provides on top of
//! [`Backend`]. Semantics are on the argument types in [`super`]; the CPU
//! backend implements them plainly (`cpu_q4/`), the NVIDIA backend runs
//! them as PTX kernels, the two-card backend forwards each to the card that
//! holds its data.

use super::{
    mix_q_composed, DFlashAttn, DFlashCapFeat, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16, InkDense, Q4Attn, Q4AttnPrep, Q4Gdn, Q4HcLo, Q4HcPost, Q4HcPre, Q4Mix, Q4MixQ,
    Q4Ple, Q4Router, Q4Select,
};
use crate::{Backend, Buf, QLinear, Result};

/// Ops of the Qwen3.8-Flash-Next pass. Every op takes the rows of a pass;
/// a row's result never depends on the other rows of the call except, for
/// the sequence-dependent ops (`q4_ple`, `q4_gdn`, `q4_attn_prep`,
/// `q4_select`, `q4_attention`), on earlier rows of its own sequence.
pub trait Qwen4Ops: Backend {
    /// A small dense parameter (norm gammas, BF16 mixer / router / indexer /
    /// small-linear weights, conv taps) belonging to the part announced by
    /// the last [`Backend::place_hint`]: a two-card backend keeps it on that
    /// part's card only (it is read there only). Uploaded with
    /// [`Backend::upload_verified`]. Free with [`Backend::free`].
    fn q4_load_dense(&mut self, data: &[u8]) -> Result<Buf> {
        let b = self.alloc(data.len())?;
        self.upload_verified(b.into(), data, "q4 dense")?;
        Ok(b)
    }

    /// `bytes` of device memory for the part announced by the last
    /// [`Backend::place_hint`] (a part's cache and state pool): a two-card
    /// backend allocates it on that part's card only, and copies and zeros
    /// of it run there. Contents undefined until written. Free with
    /// [`Backend::free`].
    fn q4_alloc_placed(&mut self, bytes: usize) -> Result<Buf> {
        self.alloc(bytes)
    }

    /// Several small F32 / BF16 products of the same `n_rows` rows
    /// ([`InkDense`]), possibly in one launch. Each equals `linear_dense`
    /// up to rounding.
    fn q4_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        ops.iter().try_for_each(|o| self.linear_dense(o.w, o.dtype, o.rows, o.cols, o.x, o.y, n_rows))
    }

    /// `linear_q_many(ops)` then `q4_linear_small(small)` of the same rows
    /// (a block's projections), possibly in one launch.
    fn q4_linear_q_many_small(&mut self, ops: &[QLinear], small: &[InkDense], n_rows: usize) -> Result<()> {
        self.linear_q_many(ops, n_rows)?;
        self.q4_linear_small(small, n_rows)
    }

    /// Combine (optional) and hyper-connection mixer ([`Q4Mix`]).
    fn q4_mix(&mut self, a: &Q4Mix) -> Result<()>;

    /// The mixer on quantized projections ([`Q4MixQ`]): by default the
    /// composition of `q4_hc_pre`, `linear_q_many`, `q4_hc_lo`, `linear_q`,
    /// `q4_hc_post` ([`mix_q_composed`]); a backend may fuse it.
    fn q4_mix_q(&mut self, a: &Q4MixQ) -> Result<()> {
        mix_q_composed(self, a)
    }

    /// Combine (optional) and grouped norm of a quantized mixer ([`Q4HcPre`]).
    fn q4_hc_pre(&mut self, a: &Q4HcPre) -> Result<()>;

    /// `silu(lo / hc)` and `inj / hc` in place ([`Q4HcLo`]).
    fn q4_hc_lo(&mut self, a: &Q4HcLo) -> Result<()>;

    /// Gated stream mean of a quantized mixer ([`Q4HcPost`]).
    fn q4_hc_post(&mut self, a: &Q4HcPost) -> Result<()>;

    /// Softmax router with top-`k` and the shared-expert gate ([`Q4Router`]).
    /// The ids stay on the device.
    fn q4_router(&mut self, a: &Q4Router) -> Result<()>;

    /// The n-gram block on the streams of block 1 ([`Q4Ple`]).
    fn q4_ple(&mut self, a: &Q4Ple) -> Result<()>;

    /// A GDN block from its projections to the input of `ssm_out` ([`Q4Gdn`]).
    fn q4_gdn(&mut self, a: &Q4Gdn) -> Result<()>;

    /// Norms, RoPE, the K/V append and the indexer keys and queries of an
    /// attention block ([`Q4AttnPrep`]).
    fn q4_attn_prep(&mut self, a: &Q4AttnPrep) -> Result<()>;

    /// The indexer's top pools per row ([`Q4Select`]). The pass may skip
    /// the call when no row has more than `n_top` complete pools.
    fn q4_select(&mut self, a: &Q4Select) -> Result<()>;

    /// Hint that a pass of `rows` rows is starting: a backend with pass
    /// replay may pause it for large prompt passes and resume it for small
    /// decode passes (`DECODRS_Q4_REPLAY_ROWS`, default 16).
    fn q4_begin_pass(&mut self, _rows: usize) -> Result<()> {
        Ok(())
    }

    /// Gated attention over the selected (or all causal) positions ([`Q4Attn`]).
    fn q4_attention(&mut self, a: &Q4Attn) -> Result<()>;

    // ---- DFlash2 speculative drafter ops ----
    fn dflash_rms_norm(&mut self, _a: &DFlashRmsNorm) -> Result<()> {
        Err(crate::Error::Unavailable("dflash_rms_norm not implemented".into()))
    }
    fn dflash_grouped_conv(&mut self, _a: &DFlashConv) -> Result<()> {
        Err(crate::Error::Unavailable("dflash_grouped_conv not implemented".into()))
    }
    fn dflash_kv_write(&mut self, _a: &DFlashKvWrite) -> Result<()> {
        Err(crate::Error::Unavailable("dflash_kv_write not implemented".into()))
    }
    fn dflash_qkv_prep(&mut self, _a: &DFlashQkvPrep) -> Result<()> {
        Err(crate::Error::Unavailable("dflash_qkv_prep not implemented".into()))
    }
    fn dflash_attn(&mut self, _a: &DFlashAttn) -> Result<()> {
        Err(crate::Error::Unavailable("dflash_attn not implemented".into()))
    }
    fn dflash_topk16_part(&mut self, _a: &DFlashTopk16) -> Result<()> {
        Err(crate::Error::Unavailable("dflash_topk16_part not implemented".into()))
    }
    fn dflash_cap_feat(&mut self, _a: &DFlashCapFeat) -> Result<()> {
        Err(crate::Error::Unavailable("dflash_cap_feat not implemented".into()))
    }
}
