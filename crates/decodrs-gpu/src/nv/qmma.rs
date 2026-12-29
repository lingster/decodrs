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

/// A wide (64-pair) dense call needs at least one CTA per SM to fill the card;
/// smaller grids keep 32-pair tiles.

/// Most pairs one sort of an `n_mat`-expert stack takes with `smem_max` bytes
/// of shared memory (96 KiB on 100 KiB SMs, up to 160 KiB on A100 sm_80).
pub(crate) fn sort_max_with(fmt: crate::qmat::QFmt, n_mat: usize, smem_max: usize) -> usize {
    if matches!(fmt.image(), crate::qmat::QFmt::Q8_0 | crate::qmat::QFmt::Nvfp4) {
        return SORT_MAX;
    }
    ((smem_max.saturating_sub(12 * n_mat + 16)) / (2 * n_mat) * 32).max(32)
}

/// [`sort_max_with`] with the default 96 KiB ceiling.
#[allow(dead_code)]
pub(crate) fn sort_max(fmt: crate::qmat::QFmt, n_mat: usize) -> usize {
    sort_max_with(fmt, n_mat, 96 * 1024)
}

impl NvBackend {
    /// `y[p] = scale[m_p] * W[m_p] x[p / xdiv]` on the tensor cores, from
    /// int8 activations `xq` / `xd` (`q8_act`). `pairs.n <= sort_max` for
    /// expert calls.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q_mma(&mut self, w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64) -> Result<()> {
        let n = pairs.n;
        let old = matches!(w.fmt.image(), crate::qmat::QFmt::Q8_0) || (w.fmt.image() == crate::qmat::QFmt::Nvfp4 && w.n_mat <= 128);
        if pairs.ids != 0 && !old {
            return self.q_mma_two_tables(w, pw, mb, psc, xq, xd, pairs, py);
        }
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
        // tiles where the format has them and the grid still fills the card
        // (each weight tile decoded for twice the pairs)
        let min_wide = (self.info.sm_count as usize).max(1);
        let wide = pairs.ids == 0 && n >= 64 && w.rows.div_ceil(64) * n.div_ceil(64) >= min_wide && kernel(w.fmt, QVar::Mma(8)).is_some();
        let nj = if wide { 8 } else { nj };
        let tn = 8 * nj;
        let (plist, ptiles, grid_y) = if pairs.ids == 0 {
            (0, 0, n.div_ceil(tn))
        } else {
            let max_tiles = n.div_ceil(tn) + n.min(w.n_mat);
            let (pl, pt) = self.sort_buffers(n, max_tiles, 0)?;
            self.sort_launch("moe_sort", w.n_mat, pairs.ids, n, &[Arg::U32(tn as u32), Arg::Ptr(pl), Arg::Ptr(pt)])?;
            (pl, pt, max_tiles)
        };
        self.mma_launch(w, pw, mb, psc, xq, xd, pairs, py, nj, plist, ptiles, grid_y)
    }

    /// An expert call of the new formats: experts of at most 8 pairs take
    /// one 8-pair tile, heavier ones 32-pair tiles (moe_sort2's two tables,
    /// two launches), so that an expert most rows route to is read once per
    /// 32 of its pairs, not per 8.
    #[allow(clippy::too_many_arguments)]
    fn q_mma_two_tables(&mut self, w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64) -> Result<()> {
        let n = pairs.n;
        let light = n.min(w.n_mat);
        let heavy = n.div_ceil(32) + n / 9 + 1;
        let (pl, pt) = self.sort_buffers(n, light, heavy)?;
        let pth = pt + (4 + 12 * light) as u64;
        self.sort_launch("moe_sort2", w.n_mat, pairs.ids, n, &[Arg::U32(8), Arg::Ptr(pl), Arg::Ptr(pt), Arg::U32(32), Arg::Ptr(pth)])?;
        self.mma_launch(w, pw, mb, psc, xq, xd, pairs, py, 1, pl, pt, light)?;
        self.mma_launch(w, pw, mb, psc, xq, xd, pairs, py, 4, pl, pth, heavy)
    }

    /// Scratch for the sorted pair list and the tile tables (one of
    /// `tiles` entries, a second of `tiles2`).
    fn sort_buffers(&mut self, n: usize, tiles: usize, tiles2: usize) -> Result<(u64, u64)> {
        let tb = (2 + 3 * (tiles + tiles2)) * 4;
        let bl = self.scratch("q_sort_list", n * 4)?;
        let bt = self.scratch("q_sort_tiles", tb)?;
        Ok((self.ptr(bl.into(), n * 4)?, self.ptr(bt.into(), tb)?))
    }

    /// Dynamic shared-memory ceiling for MoE sort (`moe_sort`/`moe_sort2`):
    /// 96 KiB on 100 KiB SMs, up to 160 KiB on A100 (`sm_80`).
    pub(crate) fn sort_smem_max(&self) -> usize {
        (self.info.max_smem_optin as usize).saturating_sub(4096).clamp(96 * 1024, 160 * 1024)
    }

    /// The device counting sort of the pairs by expert (`moe_sort` /
    /// `moe_sort2`; `rest` are its arguments after `p_nmat`).
    fn sort_launch(&mut self, name: &'static str, n_mat: usize, ids: u64, n: usize, rest: &[Arg]) -> Result<()> {
        let nch = n.div_ceil(32);
        let smem = (nch * n_mat * 2).div_ceil(16) * 16 + 12 * n_mat;
        if smem > 48 * 1024 && !self.q_sort_smem_set {
            let lim = self.sort_smem_max() as u32;
            self.set_max_smem("moe_sort", lim)?;
            self.set_max_smem("moe_sort2", lim)?;
            self.q_sort_smem_set = true;
        }
        let mut args = vec![Arg::Ptr(ids), Arg::U32(n as u32), Arg::U32(n_mat as u32)];
        args.extend_from_slice(rest);
        self.launch(name, (1, 1), 1024, smem as u32, &args)
    }

    /// Dense batch-1 Q4_K matvec (or fused GLU) using pre-quantized Q8_1 `(q, d, s)`.
    /// Reuses `self.q8_carry` when the immediately preceding kernel (`muse_rms_add_norm`
    /// or `q4k_mv1_glu_s`) already produced exact Q8_1 for `x`, and for GLU emits
    /// Q8_1 of `act` into a second scratch bank so `ffn_down` skips `q8_act_s` too.
    pub(crate) fn q4k_mv1_fast(&mut self, w: &QMat, x: crate::View, py: u64, glu: bool) -> Result<()> {
        let mb = w.fmt.device_mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.into(), w.n_mat * mb)?;
        let px = self.ptr_f32(x, w.cols)?;
        let (xq, xd, xs) = match self.q8_carry.take() {
            Some((cpx, ccols, pq, pd, ps)) if cpx == px && ccols == w.cols => (pq, pd, ps),
            _ => self.q_act_s(x, 1, w.cols, false)?,
        };
        let ng = w.cols / crate::qmat::GROUP;
        let tiles = if glu { w.rows / 64 } else { w.rows.div_ceil(32) };
        let warps = if tiles <= (self.info.sm_count as usize * 3).max(256) && ng >= 32 { 16 } else { 8 }.min(ng).max(1);
        let smem = (if glu { 2 * ng } else { ng } * 128) as u32;
        if glu {
            let nff = w.rows / 2;
            let (oq, od, os) = if nff % 32 == 0 {
                let bq = self.scratch("q_act_q2", nff)?;
                let bd = self.scratch("q_act_d2", nff / 8)?;
                let bs = self.scratch("q_act_s2", nff / 8)?;
                (self.ptr(bq.into(), nff)?, self.ptr(bd.into(), nff / 8)?, self.ptr(bs.into(), nff / 8)?)
            } else {
                (0, 0, 0)
            };
            if smem > 48 * 1024 {
                self.set_max_smem("q4k_mv1_glu_s", smem)?;
            }
            self.launch(
                "q4k_mv1_glu_s",
                (tiles as u32, 1),
                (warps * 32) as u32,
                smem,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(xq),
                    Arg::Ptr(xd),
                    Arg::Ptr(xs),
                    Arg::Ptr(py),
                    Arg::U32(w.rows as u32),
                    Arg::U32(w.cols as u32),
                    Arg::Ptr(oq),
                    Arg::Ptr(od),
                    Arg::Ptr(os),
                ],
            )?;
            if oq != 0 {
                self.q8_carry = Some((py, nff, oq, od, os));
            }
            Ok(())
        } else {
            if smem > 48 * 1024 {
                self.set_max_smem("q4k_mv1_s", smem)?;
            }
            self.launch(
                "q4k_mv1_s",
                (tiles as u32, 1),
                (warps * 32) as u32,
                smem,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(xq),
                    Arg::Ptr(xd),
                    Arg::Ptr(xs),
                    Arg::Ptr(py),
                    Arg::U32(w.rows as u32),
                    Arg::U32(w.cols as u32),
                ],
            )
        }
    }

    pub(crate) fn q4k_use_128x128(&self, w: &QMat, n: usize, glu: bool) -> bool {
        let gx = if glu { w.rows / 128 } else { w.rows.div_ceil(128) };
        let ctas = gx * n.div_ceil(128);
        let sm = (self.info.sm_count as usize).max(1);
        // Only take 128x128 (1 CTA/SM) when wave efficiency >= 75% (e.g. avoids
        // 104-CTA / 1.27-wave stalls on M=6656 at N=256 while taking it on
        // qkvg/ffn_glu and wide 512/768 chunks).
        let waves = ctas.div_ceil(sm);
        n >= 80 && ctas >= sm && ctas * 4 >= waves * sm * 3
    }

    /// Dense Q4_K fast tensor-core kernels (`q4k_fast.ptx`, and 4-stage `q4k_a100.ptx`
    /// on A100 `sm_80`): 128x128 for wide chunks (`n >= 80`, half the weight DRAM
    /// traffic + ntx=2 + Q8_1 `sx`) and 128x64 otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q4k_mma_fast(&mut self, w: &QMat, pw: u64, xq: u64, xd: u64, xs: u64, py: u64, n: usize, glu: bool, wide128: bool) -> Result<()> {
        let gx = if glu { w.rows / 128 } else { w.rows.div_ceil(128) } as u32;
        let use_a100_s4 = wide128
            && super::CUDA_ARCH == "sm_80"
            && self.info.max_smem_optin >= 122_880
            && !std::env::var("DECODRS_A100_Q4K_S4").is_ok_and(|v| v == "0");
        let (name, block, smem, gy) = if use_a100_s4 {
            (
                if glu { "q4k_mma_128x128_glu_s4" } else { "q4k_mma_128x128_s4" },
                256u32,
                4 * 30_208u32,
                n.div_ceil(128) as u32,
            )
        } else if wide128 {
            (
                if glu { "q4k_mma_128x128_glu" } else { "q4k_mma_128x128" },
                256u32,
                2 * 30_208u32,
                n.div_ceil(128) as u32,
            )
        } else {
            (
                if glu { "q4k_mma_128x64_glu" } else { "q4k_mma_128x64" },
                256u32,
                2 * 19_968u32,
                n.div_ceil(64) as u32,
            )
        };
        if smem > 48 * 1024 {
            self.set_max_smem(name, smem)?;
        }
        self.set_smem_carveout(name, 100)?;
        self.launch(
            name,
            (gx, gy),
            block,
            smem,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(xq),
                Arg::Ptr(xd),
                Arg::Ptr(xs),
                Arg::Ptr(py),
                Arg::U32(w.rows as u32),
                Arg::U32(w.cols as u32),
                Arg::U32(n as u32),
            ],
        )
    }

    /// Native Blackwell (`sm_120a`) block-scaled FP4 Tensor Core path
    /// (`fp4_sm120.ptx`): `act_nvfp4_sm120`/`act_mxfp4_sm120` +
    /// `nvfp4_omma_sm120`/`mxfp4_omma_sm120` (`OMMA.SF.16864`).
    /// Works for both dense projections and sorted MoE expert calls with zero
    /// weight repacking.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q_mma_fp4_sm120(&mut self, w: &QMat, x: crate::View, n_x: usize, pairs: &Pairs, py: u64) -> Result<()> {
        let is_mx = w.fmt.image() == crate::qmat::QFmt::Mxfp4;
        let px = self.ptr_f32(x, n_x * w.cols)?;
        let q_bytes = n_x * (w.cols / 2);
        let s_bytes = n_x * (w.cols / if is_mx { 32 } else { 16 });
        let bq = self.scratch("fp4_act_q", q_bytes)?;
        let bs = self.scratch("fp4_act_s", s_bytes)?;
        let pq = self.ptr(bq.into(), q_bytes)?;
        let ps = self.ptr(bs.into(), s_bytes)?;
        let (act_name, gemm_name, cell_b) = if is_mx {
            ("act_mxfp4_sm120", "mxfp4_omma_sm120", 2304usize)
        } else {
            ("act_nvfp4_sm120", "nvfp4_omma_sm120", 2304usize)
        };
        let n_threads = if is_mx { n_x * (w.cols / 32) * 16 } else { n_x * (w.cols / 16) * 8 };
        self.launch_1d(act_name, n_threads, 256, &[Arg::Ptr(px), Arg::Ptr(pq), Arg::Ptr(ps), Arg::U32(n_x as u32), Arg::U32(w.cols as u32)])?;

        let mb = w.fmt.device_mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.into(), w.n_mat * mb)?;
        let psc = match w.scale {
            Some(b) => self.ptr(b.into(), w.n_mat * 4)?,
            None => 0,
        };
        // 2 stages * (2 weight cells + 32 * 80 activation bytes) + 256 B tok/xo tables
        let smem = (2 * (2 * cell_b + 32 * 80) + 256) as u32;
        let k = pairs.n / pairs.rows;
        let per = if pairs.ids == 0 { pairs.rows } else { (sort_max_with(w.fmt, w.n_mat, self.sort_smem_max()) / k).max(1) };
        let mut r0 = 0;
        while r0 < pairs.rows {
            let r = per.min(pairs.rows - r0);
            let n = r * k;
            let x_row0 = r0 * k / pairs.xdiv;
            let ids_slice = if pairs.ids == 0 { 0 } else { pairs.ids + (r0 * k * 4) as u64 };
            let (plist, ptiles, grid_y) = if pairs.ids == 0 {
                (0, 0, n.div_ceil(32))
            } else {
                let max_tiles = n.div_ceil(32) + n.min(w.n_mat);
                let (pl, pt) = self.sort_buffers(n, max_tiles, 0)?;
                self.sort_launch("moe_sort", w.n_mat, ids_slice, n, &[Arg::U32(32), Arg::Ptr(pl), Arg::Ptr(pt)])?;
                (pl, pt, max_tiles)
            };
            let pq_slice = pq + (x_row0 * (w.cols / 2)) as u64;
            let ps_slice = ps + (x_row0 * (w.cols / if is_mx { 32 } else { 16 })) as u64;
            let py_slice = py + (r0 * k * w.rows * 4) as u64;
            self.launch(
                gemm_name,
                (w.rows.div_ceil(64) as u32, grid_y as u32),
                128,
                smem,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(mb as u64),
                    Arg::Ptr(ids_slice),
                    Arg::U32(w.n_mat as u32),
                    Arg::Ptr(pq_slice),
                    Arg::Ptr(ps_slice),
                    Arg::U32(pairs.xdiv as u32),
                    Arg::Ptr(psc),
                    Arg::Ptr(py_slice),
                    Arg::U32(w.rows as u32),
                    Arg::U32(w.cols as u32),
                    Arg::U32(n as u32),
                    Arg::Ptr(plist),
                    Arg::Ptr(ptiles),
                ],
            )?;
            r0 += r;
        }
        Ok(())
    }

    /// Native Ada Lovelace (`sm_89`: L40 / L40S / L4) FP8 (`E4M3`) Tensor Core
    /// path (`fp8_sm89.ptx`): `act_e4m3_{nvfp4,mxfp4}_sm89` + `{nvfp4,mxfp4}_fp8_sm89`
    /// (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`).
    /// Works for both dense projections and sorted MoE expert calls with zero
    /// weight repacking.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q_mma_fp8_sm89(&mut self, w: &QMat, x: crate::View, n_x: usize, pairs: &Pairs, py: u64) -> Result<()> {
        let is_mx = w.fmt.image() == crate::qmat::QFmt::Mxfp4;
        let px = self.ptr_f32(x, n_x * w.cols)?;
        let q_bytes = n_x * w.cols;
        let d_bytes = n_x * (w.cols / 32) * 4;
        let bq = self.scratch("fp8_act_q", q_bytes)?;
        let bd = self.scratch("fp8_act_d", d_bytes)?;
        let pq = self.ptr(bq.into(), q_bytes)?;
        let pd = self.ptr(bd.into(), d_bytes)?;
        let (act_name, gemm_name) = if is_mx {
            ("act_e4m3_mxfp4_sm89", "mxfp4_fp8_sm89")
        } else {
            ("act_e4m3_nvfp4_sm89", "nvfp4_fp8_sm89")
        };
        let nblk = n_x * (w.cols / 32);
        self.launch_1d(act_name, nblk * 8, 256, &[Arg::Ptr(px), Arg::Ptr(pq), Arg::Ptr(pd), Arg::U32(nblk as u32)])?;

        let mb = w.fmt.device_mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.into(), w.n_mat * mb)?;
        let psc = match w.scale {
            Some(b) => self.ptr(b.into(), w.n_mat * 4)?,
            None => 0,
        };
        // 2 stages * (2 weight cells [4608 B] + 32 * 144 B activations) + 256 B tok/xo tables = 18,688 B
        let smem = (2 * (2 * 2304 + 32 * 144) + 256) as u32;
        let k = pairs.n / pairs.rows;
        let per = if pairs.ids == 0 { pairs.rows } else { (sort_max_with(w.fmt, w.n_mat, self.sort_smem_max()) / k).max(1) };
        let mut r0 = 0;
        while r0 < pairs.rows {
            let r = per.min(pairs.rows - r0);
            let n = r * k;
            let x_row0 = r0 * k / pairs.xdiv;
            let ids_slice = if pairs.ids == 0 { 0 } else { pairs.ids + (r0 * k * 4) as u64 };
            let (plist, ptiles, grid_y) = if pairs.ids == 0 {
                (0, 0, n.div_ceil(32))
            } else {
                let max_tiles = n.div_ceil(32) + n.min(w.n_mat);
                let (pl, pt) = self.sort_buffers(n, max_tiles, 0)?;
                self.sort_launch("moe_sort", w.n_mat, ids_slice, n, &[Arg::U32(32), Arg::Ptr(pl), Arg::Ptr(pt)])?;
                (pl, pt, max_tiles)
            };
            let pq_slice = pq + (x_row0 * w.cols) as u64;
            let pd_slice = pd + (x_row0 * (w.cols / 32) * 4) as u64;
            let py_slice = py + (r0 * k * w.rows * 4) as u64;
            self.launch(
                gemm_name,
                (w.rows.div_ceil(64) as u32, grid_y as u32),
                128,
                smem,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(mb as u64),
                    Arg::Ptr(ids_slice),
                    Arg::U32(w.n_mat as u32),
                    Arg::Ptr(pq_slice),
                    Arg::Ptr(pd_slice),
                    Arg::U32(pairs.xdiv as u32),
                    Arg::Ptr(psc),
                    Arg::Ptr(py_slice),
                    Arg::U32(w.rows as u32),
                    Arg::U32(w.cols as u32),
                    Arg::U32(n as u32),
                    Arg::Ptr(plist),
                    Arg::Ptr(ptiles),
                ],
            )?;
            r0 += r;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mma_launch(&mut self, w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64, nj: usize, plist: u64, ptiles: u64, grid_y: usize) -> Result<()> {
        let tn = 8 * nj;
        let name = kernel(w.fmt, QVar::Mma(nj)).ok_or_else(|| crate::Error::Unavailable(format!("{:?}: no tensor-core kernel", w.fmt)))?;
        // two stages of (two weight cells, tn x 144 activation bytes), the
        // pair ids and x offsets, plus tn x 4 f32 activation sums for MIN formats
        // (NVFP4: + the 256-entry ue4m3 table)
        let min_smem = if nj >= 3 && matches!(w.fmt.image(), crate::qmat::QFmt::Q4K | crate::qmat::QFmt::Q5K) { 16 * tn } else { 0 };
        let smem = 2 * (2 * w.fmt.cell_bytes() + tn * 144) + 256.max(8 * tn) + min_smem + if w.fmt.image() == crate::qmat::QFmt::Nvfp4 { 1024 } else { 0 } + table_bytes(w.fmt);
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
                Arg::U32(pairs.n as u32),
                Arg::Ptr(plist),
                Arg::Ptr(ptiles),
            ],
        )
    }
}
