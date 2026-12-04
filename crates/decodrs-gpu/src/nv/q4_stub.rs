//! [`Qwen4Ops`] on the NVIDIA backend. The small linears run the Inkling
//! dense kernels; mix, router and n-gram block are in `q4_glue*.rs`, the gated
//! delta net in `q4_gdn.rs`, the attention ops in `q4_attn*.rs`, `q4_select.rs`,
//! `q4_attention.rs`. Every op makes this device's context current first:
//! on a two-card backend the previous op may have run on the other card
//! (`Nv2Backend` forwards straight to these).

use super::NvBackend;
use crate::q4::{InkDense, Q4Attn, Q4AttnPrep, Q4Gdn, Q4Mix, Q4Ple, Q4Router, Q4Select, Qwen4Ops};
use crate::{QLinear, Result};

impl Qwen4Ops for NvBackend {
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
}
