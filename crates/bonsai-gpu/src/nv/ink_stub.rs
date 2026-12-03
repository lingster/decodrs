//! [`InklingOps`] on the NVIDIA backend: placeholders until the PTX kernels
//! land. Every op returns [`unimplemented_on_device`].

use super::NvBackend;
use crate::ink::unimplemented_on_device as u;
use crate::ink::{InkAttn, InkAttnPrep, InkControl, InkConv, InkDense, InkMix, InkRouter, InklingOps};
use crate::{Result, View};

impl InklingOps for NvBackend {
    fn ink_router(&mut self, _a: &InkRouter) -> Result<()> {
        Err(u("ink_router"))
    }
    fn ink_situ(&mut self, _gu: View, _y: View, _n: usize, _nff: usize, _beta: f32, _lbeta: f32) -> Result<()> {
        Err(u("ink_situ"))
    }
    fn ink_linear_small(&mut self, _ops: &[InkDense], _n_rows: usize) -> Result<()> {
        Err(u("ink_linear_small"))
    }
    fn ink_mix(&mut self, _a: &InkMix) -> Result<()> {
        Err(u("ink_mix"))
    }
    fn ink_control(&mut self, _a: &InkControl) -> Result<()> {
        Err(u("ink_control"))
    }
    fn ink_conv(&mut self, _a: &InkConv) -> Result<()> {
        Err(u("ink_conv"))
    }
    fn ink_attn_prep(&mut self, _a: &InkAttnPrep) -> Result<()> {
        Err(u("ink_attn_prep"))
    }
    fn ink_attention(&mut self, _a: &InkAttn) -> Result<()> {
        Err(u("ink_attention"))
    }
    fn ink_softcap(&mut self, _x: View, _x_stride: usize, _y: View, _n_rows: usize, _n: usize, _cap: f32) -> Result<()> {
        Err(u("ink_softcap"))
    }
}
