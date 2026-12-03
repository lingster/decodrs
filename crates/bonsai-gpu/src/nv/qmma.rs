//! The many-row path of the Q8_0 / NVFP4 products (`kernels/q_mma.ptx`,
//! `kernels/moe_sort.ptx`): integer tensor cores on 64-row x 32-pair
//! tiles; for an expert call the pairs are first grouped by expert on the
//! device (a stable counting sort and a tile table), so each expert's
//! weights are read once per call however many rows it serves. Same bits
//! as every other kernel of [`crate::qmat::arith`].

use super::qmat::Pairs;
use super::{Arg, NvBackend};
use crate::{QMat, Result};

/// Pairs per tile of the many-row kernel.
pub(crate) const MMA_TN: usize = 32;
/// Most pairs one sort handles (64 chunks of 32); larger expert calls are
/// cut into slices of rows.
pub(crate) const SORT_MAX: usize = 2048;

impl NvBackend {
    /// `y[p] = scale[m_p] * W[m_p] x[p / xdiv]` on the tensor cores, from
    /// int8 activations `xq` / `xd` (`q8_act`). `pairs.n <= SORT_MAX` for
    /// expert calls.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q_mma(&mut self, w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64) -> Result<()> {
        let n = pairs.n;
        let (plist, ptiles, grid_y) = if pairs.ids == 0 {
            (0, 0, n.div_ceil(MMA_TN))
        } else {
            let max_tiles = n.div_ceil(MMA_TN) + n.min(w.n_mat);
            let bl = self.scratch("q_sort_list", n * 4)?;
            let bt = self.scratch("q_sort_tiles", (1 + 3 * max_tiles) * 4)?;
            let (pl, pt) = (self.ptr(bl.into(), n * 4)?, self.ptr(bt.into(), (1 + 3 * max_tiles) * 4)?);
            let nch = n.div_ceil(32);
            let smem = (nch * w.n_mat * 2).div_ceil(16) * 16 + 12 * w.n_mat;
            self.launch(
                "moe_sort",
                (1, 1),
                1024,
                smem as u32,
                &[Arg::Ptr(pairs.ids), Arg::U32(n as u32), Arg::U32(w.n_mat as u32), Arg::U32(MMA_TN as u32), Arg::Ptr(pl), Arg::Ptr(pt)],
            )?;
            (pl, pt, max_tiles)
        };
        let name = match w.fmt {
            crate::qmat::QFmt::Q8_0 => "q8_mma",
            crate::qmat::QFmt::Nvfp4 => "fp4_mma",
        };
        // two stages of (two weight cells, 32 x 144 activation bytes), the
        // pair ids and x offsets
        let smem = 2 * (2 * w.fmt.cell_bytes() + MMA_TN * 144) + 256;
        self.launch(
            name,
            (w.rows.div_ceil(64) as u32, grid_y as u32),
            128,
            smem as u32,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(mb as u64),
                Arg::U32(w.n_mat as u32),
                Arg::Ptr(xq),
                Arg::Ptr(xd),
                Arg::U32(pairs.xdiv as u32),
                Arg::Ptr(psc),
                Arg::Ptr(py),
                Arg::U32(w.rows as u32),
                Arg::U32(w.cols as u32),
                Arg::U32(n as u32),
                Arg::Ptr(plist),
                Arg::Ptr(ptiles),
            ],
        )
    }
}
