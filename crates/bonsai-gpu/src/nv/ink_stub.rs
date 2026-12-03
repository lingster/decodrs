//! [`InklingOps`] on the NVIDIA backend. The glue ops run the kernels of
//! `ink_glue*.rs`; the attention ops are placeholders returning
//! [`unimplemented_on_device`] until their kernels land.

use super::NvBackend;
use crate::ink::unimplemented_on_device as u;
use crate::ink::{InkAttn, InkAttnPrep, InkControl, InkConv, InkDense, InkMix, InkRouter, InklingOps};
use crate::{Result, View};

impl InklingOps for NvBackend {
    fn ink_router(&mut self, a: &InkRouter) -> Result<()> {
        self.ink_router_impl(a)
    }
    fn ink_situ(&mut self, gu: View, y: View, n: usize, nff: usize, beta: f32, lbeta: f32) -> Result<()> {
        self.ink_situ_impl(gu, y, n, nff, beta, lbeta)
    }
    fn ink_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        self.ink_linear_small_impl(ops, n_rows)
    }
    fn ink_mix(&mut self, a: &InkMix) -> Result<()> {
        self.ink_mix_impl(a)
    }
    fn ink_control(&mut self, a: &[InkControl]) -> Result<()> {
        self.ink_control_impl(a)
    }
    fn ink_conv(&mut self, a: &InkConv) -> Result<()> {
        self.ink_conv_impl(a)
    }
    fn ink_attn_prep(&mut self, _a: &InkAttnPrep) -> Result<()> {
        Err(u("ink_attn_prep"))
    }
    fn ink_attention(&mut self, _a: &InkAttn) -> Result<()> {
        Err(u("ink_attention"))
    }
    fn ink_softcap(&mut self, x: View, x_stride: usize, y: View, n_rows: usize, n: usize, cap: f32) -> Result<()> {
        self.ink_softcap_impl(x, x_stride, y, n_rows, n, cap)
    }
}
