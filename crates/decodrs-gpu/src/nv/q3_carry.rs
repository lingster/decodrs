//! A GLU product handed to the next linear already rounded
//! (`Q3Linear::y_carried` / `x_carried`, `nv/q3_linear.rs`): the state the
//! backend keeps between the two calls.

use super::NvBackend;
use crate::q3::Q3Linear;
use crate::{Error, Result};

/// Where the f32 result would have been, its shape and type, the rounded
/// copy, and the launch count right after it (nothing may run in between).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Q3Carry {
    pub y: u64,
    pub rows: usize,
    pub cols: usize,
    pub bf: bool,
    pub half: u64,
    pub launches: u64,
}

/// `DECODRS_Q3_CARRY=0`: never hand a product on rounded (timing, tests).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("DECODRS_Q3_CARRY").is_ok_and(|v| v == "0"))
}

impl NvBackend {
    /// The rounded input the previous product left for this call (`x` at
    /// `px`, `m` rows of `k` columns, a matrix of type `bf`), if any. A
    /// carried product that is not this call's input is an error: its f32
    /// values were never written.
    pub(crate) fn q3_take_carry(&mut self, a: &Q3Linear, px: u64, m: usize, k: usize, bf: bool) -> Result<Option<u64>> {
        match self.q3_carry.take() {
            Some(c) if a.x_carried && a.norm.is_none() && (c.y, c.rows, c.cols, c.bf, c.launches) == (px, m, k, bf, self.launches) => Ok(Some(c.half)),
            Some(c) => Err(Error::Shape(format!("q3_linear: the product carried from the previous call ({} x {}) is not this call's input", c.rows, c.cols))),
            None => Ok(None),
        }
    }
}
