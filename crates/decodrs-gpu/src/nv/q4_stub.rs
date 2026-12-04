//! [`Qwen4Ops`] on the NVIDIA backend. The small linears run the Inkling
//! dense kernels; mix, router and n-gram block are in `q4_glue*.rs`; the other ops are not written yet and return
//! [`crate::Error::Unavailable`] (kernel agents replace these bodies).

use super::NvBackend;
use crate::ink::unimplemented_on_device as missing;
use crate::q4::{InkDense, Q4Attn, Q4AttnPrep, Q4Gdn, Q4Mix, Q4Ple, Q4Router, Q4Select, Qwen4Ops};
use crate::{QLinear, Result};

impl Qwen4Ops for NvBackend {
    fn q4_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        self.ink_linear_small_impl(ops, n_rows)
    }
    fn q4_linear_q_many_small(&mut self, ops: &[QLinear], small: &[InkDense], n_rows: usize) -> Result<()> {
        self.linear_q_many_small_impl(ops, small, n_rows)
    }
    fn q4_mix(&mut self, a: &Q4Mix) -> Result<()> {
        self.q4_mix_impl(a)
    }
    fn q4_router(&mut self, a: &Q4Router) -> Result<()> {
        self.q4_router_impl(a)
    }
    fn q4_ple(&mut self, a: &Q4Ple) -> Result<()> {
        self.q4_ple_impl(a)
    }
    fn q4_gdn(&mut self, _a: &Q4Gdn) -> Result<()> {
        Err(missing("q4_gdn"))
    }
    fn q4_attn_prep(&mut self, _a: &Q4AttnPrep) -> Result<()> {
        Err(missing("q4_attn_prep"))
    }
    fn q4_select(&mut self, _a: &Q4Select) -> Result<()> {
        Err(missing("q4_select"))
    }
    fn q4_attention(&mut self, _a: &Q4Attn) -> Result<()> {
        Err(missing("q4_attention"))
    }
}
