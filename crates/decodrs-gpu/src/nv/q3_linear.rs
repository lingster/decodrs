//! [`Qwen3Ops::q3_linear`](crate::q3::Qwen3Ops) on the NVIDIA backend.
//! First version: composed of the existing ops (`q3_linear_composed`).

use super::NvBackend;
use crate::q3::ops::q3_linear_composed;
use crate::q3::Q3Linear;
use crate::Result;

impl NvBackend {
    pub(crate) fn q3_linear_nv(&mut self, a: &Q3Linear) -> Result<()> {
        q3_linear_composed(self, a)
    }
}
