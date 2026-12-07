//! [`Qwen4Ops`] on the NVIDIA backend. The small linears run the Inkling
//! dense kernels; mix, router and n-gram block are in `q4_glue*.rs`, the gated
//! delta net in `q4_gdn.rs`, the attention ops in `q4_attn*.rs`, `q4_select.rs`,
//! `q4_attention.rs`. Every op makes this device's context current first:
//! on a two-card backend the previous op may have run on the other card
//! (`Nv2Backend` forwards straight to these).

use super::NvBackend;
use crate::q4::{
    DFlashAttn, DFlashCapFeat, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16, InkDense, Q4Attn, Q4AttnPrep, Q4Gdn, Q4HcLo, Q4HcPost, Q4HcPre, Q4Mix, Q4MixQ, Q4Ple,
    Q4Router, Q4Select, Qwen4Ops,
};
use crate::{Backend, Buf, QLinear, Result};

/// Row limit up to which `q4_begin_pass` keeps pass replay active.
pub(crate) fn q4_replay_rows() -> usize {
    static LIM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIM.get_or_init(|| std::env::var("DECODRS_Q4_REPLAY_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}

impl Qwen4Ops for NvBackend {
    fn q4_load_dense(&mut self, data: &[u8]) -> Result<Buf> {
        self.enter()?;
        let b = self.alloc_weights(data.len())?;
        self.upload_verified(b.into(), data, "q4 dense")?;
        Ok(b)
    }
    fn q4_begin_pass(&mut self, rows: usize) -> Result<()> {
        self.set_pass_replay_paused(rows > q4_replay_rows())
    }
    fn q4_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        self.enter()?;
        self.ink_linear_small_impl(ops, n_rows)
    }
    fn q4_linear_q_many_small(&mut self, ops: &[QLinear], small: &[InkDense], n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_many_small_impl(ops, small, n_rows)
    }
    fn q4_mix(&mut self, a: &Q4Mix) -> Result<()> {
        self.enter()?;
        self.q4_mix_impl(a)
    }
    // the quantized mixer (q4_hc_epi.rs: its glue in the products'
    // epilogues where it can) and its glue ops (q4_hc.rs)
    fn q4_mix_q(&mut self, a: &Q4MixQ) -> Result<()> {
        self.enter()?;
        self.q4_mix_q_nv(a)
    }
    fn q4_hc_pre(&mut self, a: &Q4HcPre) -> Result<()> {
        self.enter()?;
        self.q4_hc_pre_nv(a)
    }
    fn q4_hc_lo(&mut self, a: &Q4HcLo) -> Result<()> {
        self.enter()?;
        self.q4_hc_lo_nv(a)
    }
    fn q4_hc_post(&mut self, a: &Q4HcPost) -> Result<()> {
        self.enter()?;
        self.q4_hc_post_nv(a)
    }
    fn q4_router(&mut self, a: &Q4Router) -> Result<()> {
        self.enter()?;
        self.q4_router_impl(a)
    }
    fn q4_ple(&mut self, a: &Q4Ple) -> Result<()> {
        self.enter()?;
        self.q4_ple_impl(a)
    }
    fn q4_gdn(&mut self, a: &Q4Gdn) -> Result<()> {
        self.enter()?;
        self.q4_gdn_impl(a)
    }
    fn q4_attn_prep(&mut self, a: &Q4AttnPrep) -> Result<()> {
        self.enter()?;
        self.q4_attn_prep_nv(a)
    }
    fn q4_select(&mut self, a: &Q4Select) -> Result<()> {
        self.enter()?;
        self.q4_select_nv(a)
    }
    fn q4_attention(&mut self, a: &Q4Attn) -> Result<()> {
        self.enter()?;
        self.q4_attention_nv(a)
    }
    fn dflash_rms_norm(&mut self, a: &DFlashRmsNorm) -> Result<()> {
        self.enter()?;
        self.dflash_rms_norm_nv(a)
    }
    fn dflash_grouped_conv(&mut self, a: &DFlashConv) -> Result<()> {
        self.enter()?;
        self.dflash_grouped_conv_nv(a)
    }
    fn dflash_kv_write(&mut self, a: &DFlashKvWrite) -> Result<()> {
        self.enter()?;
        self.dflash_kv_write_nv(a)
    }
    fn dflash_qkv_prep(&mut self, a: &DFlashQkvPrep) -> Result<()> {
        self.enter()?;
        self.dflash_qkv_prep_nv(a)
    }
    fn dflash_attn(&mut self, a: &DFlashAttn) -> Result<()> {
        self.enter()?;
        self.dflash_attn_nv(a)
    }
    fn dflash_topk16_part(&mut self, a: &DFlashTopk16) -> Result<()> {
        self.enter()?;
        self.dflash_topk16_part_nv(a)
    }
    fn dflash_cap_feat(&mut self, a: &DFlashCapFeat) -> Result<()> {
        self.enter()?;
        self.dflash_cap_feat_nv(a)
    }
}
