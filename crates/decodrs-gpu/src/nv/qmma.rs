//! The many-row path of the Q8_0 / NVFP4 products (`kernels/q_mma.ptx`,
//! `kernels/moe_sort.ptx`): integer tensor cores on 64-row x 8/16/32-pair
//! tiles; for an expert call the pairs are first grouped by expert on the
//! device (a stable counting sort and a tile table), so each expert's
//! weights are read once per call however many rows it serves. Same bits
//! as every other kernel of [`crate::qmat::arith`].

use super::qmat::Pairs;
use super::qnames::{kernel, table_bytes, QVar};
use super::{Arg, NvBackend};
use crate::{QMat, Result};

/// Most pairs one sort handles (64 chunks of 32); larger expert calls are
/// cut into slices of rows.
pub(crate) const SORT_MAX: usize = 2048;

/// Most pairs one sort of an `n_mat`-expert stack takes: Q8_0 / NVFP4
/// keep [`SORT_MAX`]; the qwen4exp formats take as many 32-pair chunks as
/// the sort's histogram (2 bytes per chunk and expert) fits in 96 KiB of
/// shared memory, so that a 256-row prompt chunk of 10 of 512 experts is
/// one sort and one pass over the experts' weights, not two.
pub(crate) fn sort_max(fmt: crate::qmat::QFmt, n_mat: usize) -> usize {
    if matches!(fmt.image(), crate::qmat::QFmt::Q8_0 | crate::qmat::QFmt::Nvfp4) {
        return SORT_MAX;
    }
    ((96 * 1024 - 12 * n_mat - 16) / (2 * n_mat) * 32).max(32)
}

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
        // a wide dense call (a prompt chunk's projections) takes 64-pair
        // tiles where the format has them: each weight tile decoded for
        // twice the pairs
        let nj = if pairs.ids == 0 && n >= 64 && kernel(w.fmt, QVar::Mma(8)).is_some() { 8 } else { nj };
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
            if smem > 48 * 1024 && !self.q_sort_smem_set {
                self.set_max_smem("moe_sort", 96 * 1024)?;
                self.q_sort_smem_set = true;
            }
            self.launch(
                "moe_sort",
                (1, 1),
                1024,
                smem as u32,
                &[Arg::Ptr(pairs.ids), Arg::U32(n as u32), Arg::U32(w.n_mat as u32), Arg::U32(tn as u32), Arg::Ptr(pl), Arg::Ptr(pt)],
            )?;
            (pl, pt, max_tiles)
        };
        let name = kernel(w.fmt, QVar::Mma(nj)).ok_or_else(|| crate::Error::Unavailable(format!("{:?}: no tensor-core kernel", w.fmt)))?;
        // two stages of (two weight cells, tn x 144 activation bytes), the
        // pair ids and x offsets
        // (NVFP4: + the 256-entry ue4m3 table)
        let smem = 2 * (2 * w.fmt.cell_bytes() + tn * 144) + 256.max(8 * tn) + if w.fmt.image() == crate::qmat::QFmt::Nvfp4 { 1024 } else { 0 } + table_bytes(w.fmt);
        if smem > 48 * 1024 {
            self.set_max_smem(name, 96 * 1024)?;
        }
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
