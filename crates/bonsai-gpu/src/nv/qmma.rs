//! The many-row path of the Q8_0 / NVFP4 products (`kernels/q_mma.ptx`,
//! `kernels/moe_sort.ptx`): integer tensor cores on 64-row x 8/16/32-pair
//! tiles; for an expert call the pairs are first grouped by expert on the
//! device (a stable counting sort and a tile table), so each expert's
//! weights are read once per call however many rows it serves. Same bits
//! as every other kernel of [`crate::qmat::arith`].

use super::qmat::Pairs;
use super::{Arg, NvBackend};
use crate::{QMat, Result};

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
        // 8-pair sub-tiles per tile: an expert's tiles mostly full, and
        // (counts scatter around the mean) rarely more than one per expert,
        // since every tile reads the expert's weights
        let per = if pairs.ids == 0 { n } else { n.div_ceil(n.min(w.n_mat)) };
        let nj = match per {
            0..=6 => 1,
            7..=12 => 2,
            13..=18 => 3,
            _ => 4,
        };
        let tn = 8 * nj;
        let (plist, ptiles, grid_y) = if pairs.ids == 0 {
            (0, 0, n.div_ceil(tn))
        } else {
            let max_tiles = n.div_ceil(tn) + n.min(w.n_mat);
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
                &[Arg::Ptr(pairs.ids), Arg::U32(n as u32), Arg::U32(w.n_mat as u32), Arg::U32(tn as u32), Arg::Ptr(pl), Arg::Ptr(pt)],
            )?;
            (pl, pt, max_tiles)
        };
        let name = match (w.fmt, nj) {
            (crate::qmat::QFmt::Q8_0, 1) => "q8_mma_j1",
            (crate::qmat::QFmt::Q8_0, 2) => "q8_mma_j2",
            (crate::qmat::QFmt::Q8_0, 3) => "q8_mma_j3",
            (crate::qmat::QFmt::Q8_0, _) => "q8_mma_j4",
            (crate::qmat::QFmt::Nvfp4, 1) => "fp4_mma_j1",
            (crate::qmat::QFmt::Nvfp4, 2) => "fp4_mma_j2",
            (crate::qmat::QFmt::Nvfp4, 3) => "fp4_mma_j3",
            (crate::qmat::QFmt::Nvfp4, _) => "fp4_mma_j4",
        };
        // two stages of (two weight cells, tn x 144 activation bytes), the
        // pair ids and x offsets
        // (NVFP4: + the 256-entry ue4m3 table)
        let smem = 2 * (2 * w.fmt.cell_bytes() + tn * 144) + 256 + if w.fmt == crate::qmat::QFmt::Nvfp4 { 1024 } else { 0 };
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
