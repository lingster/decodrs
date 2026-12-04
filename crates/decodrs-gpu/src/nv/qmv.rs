//! [`NvBackend`]'s launch of the few-row kernels (`kernels/q_mv.ptx`,
//! `q2_mv.ptx`, `kq_mv.ptx`, `kg_mv.ptx`): CTA shape, chunk of pairs and
//! shared memory per call. The kernels compute [`crate::qmat::arith`].

use super::qmat::{Epi, Pairs, MV_CHUNK, MV_GROUPS_PER_WARP};
use super::qnames::{kernel, mv_entries, table_bytes, QVar};
use super::{Arg, NvBackend};
use crate::qmat::{self, QFmt};
use crate::{Error, QMat, Result};

/// Pairs per pass of an expert call (more pairs on one expert: more passes).
const MV_CHUNK_EXPERT: usize = 4;

/// Dynamic shared memory a few-row CTA may use.
pub(crate) const MV_SMEM_MAX: usize = 96 * 1024;

/// The largest chunk of pairs whose staging and group sums fit
/// [`MV_SMEM_MAX`] for a CTA of `warps` warps over `ngl` groups with a grid
/// table of `table` bytes (the chunk size does not change any result: pairs
/// are independent).
pub(crate) fn mv_chunk_fit(warps: usize, ngl: usize, table: usize) -> usize {
    ((MV_SMEM_MAX - table - 256 * warps) / (144 * warps + 128 * ngl)).max(1)
}

impl NvBackend {
    /// The few-row kernel (`kernels/q_mv.ptx`): a CTA per (tile, matrix),
    /// the groups split over its warps, up to [`MV_CHUNK`] pairs per pass
    /// over the weights.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q_mv(&mut self, w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64) -> Result<()> {
        let ng = w.cols / qmat::GROUP;
        // SITU / GLU: a CTA computes the gate tile and the up tile (2 ng groups)
        let gated = pairs.epi != Epi::None;
        let ngl = if gated { 2 * ng } else { ng };
        // (SITU: three groups per warp, so that two 12-warp CTAs fit an SM)
        let per_warp = if gated { gated_groups_per_warp(w.fmt) } else { MV_GROUPS_PER_WARP };
        let warps = ngl.div_ceil(per_warp).clamp(1, 16);
        // an expert rarely gets more than a few of the rows: a small chunk
        // keeps the shared memory (and so the CTAs per SM) of expert calls
        let nt = if pairs.ids == 0 { pairs.n.min(MV_CHUNK) } else { pairs.rows.clamp(1, MV_CHUNK_EXPERT) };
        let tbl = table_bytes(w.fmt);
        let nt = nt.min(mv_chunk_fit(warps, ngl, tbl));
        let smem = warps * (256 + nt * 144) + ngl * nt * 128 + tbl;
        let var = match pairs.epi {
            Epi::None if pairs.gin => QVar::MvGin,
            Epi::None => QVar::Mv,
            Epi::Situ(..) => QVar::MvSitu,
            Epi::Glu => QVar::MvGlu,
        };
        let name = kernel(w.fmt, var).ok_or_else(|| Error::Unavailable(format!("{:?}: no few-row kernel {:?}", w.fmt, var)))?;
        if !self.q_mv_smem_set {
            for n in mv_entries() {
                self.set_max_smem(n, 96 * 1024)?;
            }
            self.q_mv_smem_set = true;
        }
        let grid_y = if pairs.ids == 0 { 1 } else { pairs.n };
        let tiles = if gated { w.rows / 2 / qmat::TILE } else { w.rows.div_ceil(qmat::TILE) };
        let mut args = vec![
                Arg::Ptr(pw),
                Arg::Ptr(mb as u64),
                Arg::Ptr(pairs.ids),
                Arg::U32(w.n_mat as u32),
                Arg::Ptr(xq),
                Arg::Ptr(xd),
                Arg::U32(pairs.xdiv as u32),
                Arg::Ptr(psc),
                Arg::Ptr(py),
                Arg::U32(w.rows as u32),
                Arg::U32(w.cols as u32),
                Arg::U32(pairs.n as u32),
                Arg::U32(nt as u32),
            ];
        if let Epi::Situ(beta, lbeta) = pairs.epi {
            // the parameters inkg_situ gets
            args.extend([Arg::F32(beta), Arg::F32(1.0 / beta), Arg::F32(lbeta), Arg::F32(if lbeta > 0.0 { 1.0 / lbeta } else { 0.0 })]);
        }
        self.launch(name, (tiles as u32, grid_y as u32), (warps * 32) as u32, smem as u32, &args)
    }

}

impl NvBackend {
    /// The few-row kernel in tile-table mode (`*_mv_t`): CTA (tile, entry)
    /// computes the entry's pairs (at most 8) of one expert, entries from
    /// moe_sort2's light table; pre-rounded int8 activations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q_mv_table(&mut self, name: &'static str, w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64, plist: u64, ptiles: u64, entries: usize) -> Result<()> {
        let ngl = w.cols / qmat::GROUP;
        let warps = ngl.div_ceil(MV_GROUPS_PER_WARP).clamp(1, 16);
        let nt = 8usize;
        let tbl = table_bytes(w.fmt);
        let smem = warps * (256 + nt * 144) + ngl * nt * 128 + tbl;
        if smem > 48 * 1024 {
            self.set_max_smem(name, 96 * 1024)?;
        }
        let args = [
            Arg::Ptr(pw),
            Arg::Ptr(mb as u64),
            Arg::Ptr(pairs.ids),
            Arg::U32(w.n_mat as u32),
            Arg::Ptr(xq),
            Arg::Ptr(xd),
            Arg::U32(pairs.xdiv as u32),
            Arg::Ptr(psc),
            Arg::Ptr(py),
            Arg::U32(w.rows as u32),
            Arg::U32(w.cols as u32),
            Arg::U32(pairs.n as u32),
            Arg::U32(nt as u32),
            Arg::Ptr(plist),
            Arg::Ptr(ptiles),
        ];
        self.launch(name, (w.rows.div_ceil(qmat::TILE) as u32, entries as u32), (warps * 32) as u32, smem as u32, &args)
    }
}

/// Groups per warp of the gate/up (SITU, GLU) few-row kernels: fewer warps
/// per CTA let more CTAs share an SM, so that a one-row expert call (10
/// experts x 20 tiles) runs in one wave.
fn gated_groups_per_warp(fmt: QFmt) -> usize {
    match fmt {
        QFmt::Q2_0 | QFmt::Iq3Xxs | QFmt::Iq2S | QFmt::Iq3S => 5,
        _ => 3,
    }
}
