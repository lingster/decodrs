//! PTQ1_0 linear: launch logic (stub, filled in below).
use super::NvBackend;
use crate::{Error, PtqMat, Result, View};

impl NvBackend {
    pub(crate) fn linear_ptq1_0_impl(&mut self, _w: &PtqMat, _x: View, _y: View, _n_tok: usize) -> Result<()> {
        Err(Error::Unavailable("linear_ptq1_0 not implemented".into()))
    }
}
