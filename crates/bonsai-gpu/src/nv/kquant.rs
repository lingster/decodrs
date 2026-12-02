//! K-quant matrices (`Q4_K`, `Q5_K`, `Q6_K`): loading, launch planning of the
//! exact mat-vec (`kernels/kq.ptx`) and of the tensor-core batch kernel
//! (`kernels/kq_mma.ptx`), and the embedding gather.

use super::{Arg, NvBackend};
use crate::kq::{self, KqFormat, QK};
use crate::{Error, KqMat, Result, View};

/// Launch geometry of the K-quant mat-vec for one matrix shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KqPlan {
    /// threads per CTA: a multiple of 32, at most 256; one row per thread
    pub threads: u32,
    /// k-blocks (of 256 columns) per CTA, walked sequentially
    pub kc: u32,
}

/// Optional overrides for the planner (0 = automatic); bench / tuning only.
#[derive(Clone, Copy, Debug, Default)]
pub struct KqTune {
    pub threads: u32,
    pub kc: u32,
    /// bench only: 1 = every warp reads the first cell (the kernel's
    /// instruction cost with the weights served from cache, results wrong),
    /// 2 = skip the reduce launch (results wrong)
    pub probe: u32,
    /// one-token products through `kq_rows` (rows finished inside the CTA):
    /// k-blocks per warp; 0 = automatic, `u32::MAX` = never use `kq_rows`
    /// (the column-chunk kernels plus the reduce launch instead)
    pub rows_kc: u32,
}

/// Optional overrides for the integer tensor-core batch kernel (0 =
/// automatic); bench / tuning only.
#[derive(Clone, Copy, Debug, Default)]
pub struct KqI8Tune {
    /// compute warps (16 rows each) per CTA
    pub warps: usize,
    /// 8-token fragments per CTA (1..=8)
    pub nfrag: usize,
    /// bench only: 1 = only the activation kernel, 2 = only the matrix
    /// kernel (on whatever records the scratch buffer holds)
    pub probe: u32,
    /// also write the rounded activations back to `x` (what the default
    /// body of `linear_kquant_q8` does; tests compare them with the oracle)
    pub write_back: bool,
}

/// Copier warps of `kq*_i8` (`KQI_NCOP` in `kernels/kq_i8.ptx`).
const KQI_NCOP: usize = 2;
/// Record bytes per 8-token fragment and 256-column block (`KQI_FREC`).
const KQI_FREC: usize = 2592;
/// Most compute warps per CTA.
const KQI_WMAX: usize = 16;
/// Launch geometry of `kq_rows`: `splits` warps per row chunk, each walking
/// `kc` k-blocks (`splits * kc >= nb`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KqRowsPlan {
    pub splits: u32,
    pub kc: u32,
}

/// Most rows a matrix may have for the one-launch `kq_rows` path: the LM
/// head (262144 rows, one k-chunk, no reduce launch anyway) stays on the
/// column-chunk kernel.
const KQ_ROWS_MAX_ROWS: usize = 65536;

fn kernel_matvec(fmt: KqFormat, nt: usize) -> &'static str {
    match (fmt, nt) {
        (KqFormat::Q4K, 1) => "kq4_matvec1",
        (KqFormat::Q4K, 2) => "kq4_matvec2",
        (KqFormat::Q4K, _) => "kq4_matvec8",
        (KqFormat::Q5K, 1) => "kq5_matvec1",
        (KqFormat::Q5K, 2) => "kq5_matvec2",
        (KqFormat::Q5K, _) => "kq5_matvec8",
        (KqFormat::Q6K, 1) => "kq6_matvec1",
        (KqFormat::Q6K, 2) => "kq6_matvec2",
        (KqFormat::Q6K, _) => "kq6_matvec8",
    }
}

impl NvBackend {
    /// Override the K-quant mat-vec geometry (bench / tuning only).
    pub fn set_kq_tune(&mut self, t: KqTune) {
        self.kq_tune = t;
    }

    /// Launch geometry of the mat-vec for a `rows x (256*nb)` matrix.
    pub fn plan_kq(&self, fmt: KqFormat, rows: usize, nb: usize) -> KqPlan {
        let _ = fmt;
        let tune = self.kq_tune;
        let threads = if tune.threads != 0 { tune.threads.clamp(32, 256) / 32 * 32 } else { 256 };
        let kc = if tune.kc != 0 {
            tune.kc as usize
        } else {
            // about three CTAs per SM
            let n_rcta = rows.div_ceil(threads as usize);
            let target = self.info.sm_count as usize * 3;
            (n_rcta * nb + target / 2) / target
        };
        KqPlan { threads, kc: kc.clamp(1, nb) as u32 }
    }

    /// Geometry of `kq_rows` for matrices of `nb` k-blocks with `nrc` row
    /// chunks in all; `pair`: the GEGLU mode (two row chunks per CTA).
    pub fn plan_kq_rows(&self, nb: usize, nrc: usize, pair: bool) -> KqRowsPlan {
        // at most 512 threads per CTA (the kernel may use up to 128 registers)
        let max_splits = if pair { 8 } else { 16 };
        let kc = match self.kq_tune.rows_kc {
            // About 1920 warps in the launch (28 per SM): measured optimum of
            // every Gemma 4 12B shape (`bench kqrows`): fewer, longer-lived
            // warps leave the card short of loads in flight, more of them
            // only add CTA starts. `sm_count * 28` scales it to another card.
            0 | u32::MAX => {
                let target = self.info.sm_count as usize * 28;
                ((nrc * nb + target / 2) / target).max(1)
            }
            kc => kc as usize,
        };
        let kc = kc.clamp(nb.div_ceil(max_splits), nb);
        KqRowsPlan { splits: nb.div_ceil(kc) as u32, kc: kc as u32 }
    }

    /// Whether a one-token product of these matrices takes the `kq_rows` path.
    pub(crate) fn kq_rows_ok(&self, mats: &[&KqMat]) -> bool {
        // BONSAI_KQ_ROWS=0: the column-chunk kernels plus reduce launch (A/B runs)
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| std::env::var("BONSAI_KQ_ROWS").map_or(true, |v| v != "0")) {
            return false;
        }
        // (a batch threshold of one token sends even those to the tensor cores)
        self.opts.kq_mma_min_tokens.max(self.opts.mma_min_tokens) > 1 && self.kq_tune.rows_kc != u32::MAX && self.kq_tune.probe == 0 && !mats.is_empty() && mats.len() <= 3 && mats.iter().all(|w| w.rows <= KQ_ROWS_MAX_ROWS && w.cols == mats[0].cols)
    }

    /// One launch of `kq_rows`: `y_i = W_i * x` for up to three matrices of
    /// the same width and one activation column, `x` rounded to 8 bits per
    /// 32 when `q8`. `pair`: one row-stacked `gate ++ up` matrix whose
    /// output is `gelu(gate) * up` (`rows / 2` values at `y`).
    pub(crate) fn kq_rows_launch(&mut self, mats: &[(&KqMat, View)], x: View, q8: bool, pair: bool) -> Result<()> {
        let cols = mats[0].0.cols;
        let nb = cols / QK;
        let px = self.ptr_f32(x, cols)?;
        let mut args = vec![Arg::Ptr(px), Arg::U32(nb as u32), Arg::U32(0), Arg::U32(q8 as u32), Arg::U32(pair as u32)];
        let mut nrc = 0usize;
        for i in 0..3 {
            match mats.get(i) {
                Some((w, y)) => {
                    let (pw, _, _) = self.kq_geometry(w)?;
                    let out = if pair { w.rows / 2 } else { w.rows };
                    let py = self.ptr_f32(*y, out)?;
                    if x.buf == y.buf && x.off < y.off + out * 4 && y.off < x.off + cols * 4 {
                        return Err(Error::Shape("linear_kquant: x and y overlap".into()));
                    }
                    nrc += w.rows.div_ceil(32);
                    args.extend([Arg::Ptr(pw), Arg::Ptr(py), Arg::U32(w.rows as u32), Arg::U32(w.fmt.digit())]);
                }
                None => args.extend([Arg::Ptr(0), Arg::Ptr(0), Arg::U32(0), Arg::U32(0)]),
            }
        }
        if pair && (mats.len() != 1 || mats[0].0.rows % 64 != 0) {
            return Err(Error::Shape("kq_rows: the GEGLU mode takes one matrix of 2 * dim rows, dim a multiple of 32".into()));
        }
        let plan = self.plan_kq_rows(nb, nrc, pair);
        args[2] = Arg::U32(plan.kc);
        let warps = plan.splits * if pair { 2 } else { 1 };
        let grid = if pair { nrc / 2 } else { nrc };
        self.launch("kq_rows", (grid as u32, 1), warps * 32, warps * 1216, &args)
    }

    pub(crate) fn load_kquant_impl(&mut self, data: &[u8], ggml_type: u32, rows: usize, cols: usize) -> Result<KqMat> {
        let fmt = KqFormat::from_ggml(ggml_type).ok_or_else(|| Error::Shape(format!("ggml type {} is not a K-quant format", ggml_type)))?;
        if cols % QK != 0 || rows == 0 || cols == 0 || data.len() != kq::mat_bytes(fmt, rows, cols) {
            return Err(Error::Shape(format!("{} {}x{}: {} bytes", fmt.name(), rows, cols, data.len())));
        }
        let dev = kq::to_device(fmt, data, rows, cols);
        let buf = self.alloc_weights(dev.len() * 4)?;
        self.upload_impl(buf.into(), crate::host::u32_bytes(&dev))?;
        Ok(KqMat { buf, fmt, rows, cols })
    }

    /// `(pointer, bytes between blocks of a row chunk, bytes between row chunks)`
    fn kq_geometry(&self, w: &KqMat) -> Result<(u64, u64, u64)> {
        if w.cols % QK != 0 || w.rows == 0 || w.cols == 0 {
            return Err(Error::Shape("K-quant matrix: cols must be a positive multiple of 256".into()));
        }
        let pw = self.ptr(w.buf.into(), kq::device_bytes(w.fmt, w.rows, w.cols))?;
        let cell = (w.fmt.words() * 128) as u64;
        Ok((pw, w.rows.div_ceil(32) as u64 * cell, cell))
    }

    pub(crate) fn linear_kquant_impl(&mut self, w: &KqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        self.linear_kquant_q8_impl(w, x, y, n_tok, false)
    }

    /// `linear_kquant` on `round_q8(x; 32)` when `q8` (x itself is not
    /// modified): the rounding happens where the kernels stage the
    /// activations, bit-identical to `round_q8` followed by the same kernel.
    pub(crate) fn linear_kquant_q8_impl(&mut self, w: &KqMat, x: View, y: View, n_tok: usize, q8: bool) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let (rows, cols) = (w.rows, w.cols);
        let (pw, bstride, rcstride) = self.kq_geometry(w)?;
        let px = self.ptr_f32(x, n_tok * cols)?;
        let py = self.ptr_f32(y, n_tok * rows)?;
        if x.buf == y.buf && x.off < y.off + n_tok * rows * 4 && y.off < x.off + n_tok * cols * 4 {
            return Err(Error::Shape("linear_kquant: x and y overlap".into()));
        }
        let nb = cols / QK;
        let nrc = rows.div_ceil(32);
        if n_tok == 1 && self.kq_rows_ok(&[w]) {
            return self.kq_rows_launch(&[(w, y)], x, q8, false);
        }
        if q8 && n_tok >= self.opts.kq_i8_min_tokens {
            // batches of rounded activations: codes x codes on the integer tensor cores
            return self.linear_kq_i8(w, x, y, n_tok);
        }
        if n_tok >= self.opts.kq_mma_min_tokens.max(self.opts.mma_min_tokens) {
            return self.linear_kq_mma(w.fmt, pw, px, py, rows, nb, bstride, rcstride, n_tok, q8);
        }
        let plan = self.plan_kq(w.fmt, rows, nb);
        let (bstride, rcstride) = if self.kq_tune.probe == 1 { (0, 0) } else { (bstride, rcstride) };
        let kc = plan.kc as usize;
        let n_kc = nb.div_ceil(kc);
        let grid_y = nrc.div_ceil(plan.threads as usize / 32) as u32;
        // partial sums [column (<= 8)][k-chunk][row]; with one k-chunk the
        // mat-vec writes y itself and there is no reduce launch
        let pstride = n_kc * rows * 4;
        let pp = if n_kc > 1 {
            let part = self.scratch("ptq_part", 8 * pstride)?;
            self.ptr(part.into(), 8 * pstride)?
        } else {
            0
        };
        let mut t = 0;
        while t < n_tok {
            let nt = match n_tok - t {
                r if r >= 8 => 8usize,
                r if r >= 2 => 2,
                _ => 1,
            };
            let yt = py + (t * rows * 4) as u64;
            self.launch(
                kernel_matvec(w.fmt, nt),
                (n_kc as u32, grid_y),
                plan.threads,
                (2 * 272 * nt * 4) as u32,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(px + (t * cols * 4) as u64),
                    Arg::Ptr(if n_kc > 1 { pp } else { yt }),
                    Arg::U32(rows as u32),
                    Arg::U32(nb as u32),
                    Arg::U32(nrc as u32),
                    Arg::U32(kc as u32),
                    Arg::Ptr((cols * 4) as u64),
                    Arg::Ptr(if n_kc > 1 { pstride as u64 } else { (rows * 4) as u64 }),
                    Arg::Ptr(bstride),
                    Arg::Ptr(rcstride),
                    Arg::U32(q8 as u32),
                ],
            )?;
            if n_kc > 1 && self.kq_tune.probe != 2 {
                self.launch(
                    "ptq_reduce_n",
                    (rows.div_ceil(256) as u32, nt as u32),
                    256,
                    0,
                    &[Arg::Ptr(pp), Arg::Ptr(yt), Arg::Ptr(yt), Arg::Ptr(yt), Arg::U32(rows as u32), Arg::U32(n_kc as u32), Arg::U32(rows as u32), Arg::U32(rows as u32), Arg::Ptr(0), Arg::Ptr(pstride as u64)],
                )?;
            }
            t += nt;
        }
        Ok(())
    }

    /// Tensor-core path: activations to saturated f16 (`xh_prepare`, or
    /// `g4_xh_prepare_q8` which rounds them to 8 bits per block of 32
    /// first), then `kq*_mma` over a (row tile) x (token tile) grid.
    #[allow(clippy::too_many_arguments)]
    fn linear_kq_mma(&mut self, fmt: KqFormat, pw: u64, px: u64, py: u64, rows: usize, nb: usize, bstride: u64, rcstride: u64, n_tok: usize, q8: bool) -> Result<()> {
        let k = nb * QK;
        let xh = self.scratch("ptq_xh", n_tok * k * 2)?;
        let pxh = self.ptr(xh.into(), n_tok * k * 2)?;
        self.launch_1d(if q8 { "g4_xh_prepare_q8" } else { "xh_prepare" }, n_tok * k, 256, &[Arg::Ptr(px), Arg::Ptr(pxh), Arg::U32((n_tok * k) as u32)])?;
        // 8 tokens per B fragment, up to 8 fragments (64 tokens) per CTA
        let nfrag = n_tok.div_ceil(8).min(8);
        let tok_tiles = n_tok.div_ceil(8 * nfrag);
        let threads = 256u32; // 8 warps = 128 rows per CTA
        let row_tiles = rows.div_ceil(threads as usize / 2);
        let kernel = match fmt {
            KqFormat::Q4K => "kq4_mma",
            KqFormat::Q5K => "kq5_mma",
            KqFormat::Q6K => "kq6_mma",
        };
        self.launch(
            kernel,
            (row_tiles as u32, tok_tiles as u32),
            threads,
            0,
            &[Arg::Ptr(pw), Arg::Ptr(pxh), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(nb as u32), Arg::U32(n_tok as u32), Arg::U32(nfrag as u32), Arg::Ptr(bstride), Arg::Ptr(rcstride)],
        )
    }

    /// Override the geometry of the integer batch kernel (bench / tuning only).
    pub fn set_kq_i8_tune(&mut self, t: KqI8Tune) {
        self.kq_i8_tune = t;
    }

    /// The current overrides of the integer batch kernel.
    pub fn kq_i8_tune(&self) -> KqI8Tune {
        self.kq_i8_tune
    }

    /// Geometry of `kq*_i8` for `rows` rows and `n_tok` tokens: `(compute
    /// warps per CTA, 8-token fragments per CTA)`.
    ///
    /// One CTA per SM (its ring is 72 KiB), each running for the whole K
    /// sweep: a launch is `ceil(CTAs / SMs)` rounds, and a round takes about
    /// `(4.6 W + 30) * D(nfrag)` (measured: the SM's throughput keeps rising
    /// up to 16 compute warps but a CTA costs as much as 6.5 warps before
    /// its first; with fewer fragments the per-sub-block work is shared by
    /// fewer mma, D = 1, 0.65, 0.5 for 8, 4, 2 fragments). Small matrices
    /// take fewer fragments (more token tiles) rather than leave SMs idle.
    pub(crate) fn kq_i8_plan(&self, fmt: KqFormat, rows: usize, n_tok: usize) -> (usize, usize) {
        // the register file allows 16 + 2 warps for all three (<= 96 registers)
        let _ = fmt;
        let wmax = KQI_WMAX;
        let tune = self.kq_i8_tune;
        let sms = self.info.sm_count as usize;
        let rw = rows.div_ceil(16);
        let mut best = (f64::MAX, 1, 1);
        let forced = [(tune.nfrag.clamp(1, 8), 1.0f64)];
        let free = [(8usize, 1.0f64), (4, 0.65), (2, 0.5)];
        for &(max_frag, d) in if tune.nfrag != 0 { &forced[..] } else { &free[..] } {
            let tok_tiles = n_tok.div_ceil(8 * max_frag);
            let nfrag = n_tok.div_ceil(8 * tok_tiles);
            for w in 1..=wmax {
                if tune.warps != 0 && w != tune.warps.min(wmax) {
                    continue;
                }
                let ctas = rw.div_ceil(w) * tok_tiles;
                // a fragment count below the tile's maximum is that much less work
                let cost = ctas.div_ceil(sms) as f64 * (4.6 * w as f64 + 30.0) * d * (0.4 + 0.6 * nfrag as f64 / max_frag as f64);
                if cost < best.0 * 0.999 || (cost < best.0 * 1.001 && w > best.1) {
                    best = (cost, w, nfrag);
                }
            }
        }
        (best.1, best.2)
    }

    /// `linear_kquant_q8` with block 32 on the integer tensor cores
    /// (`kernels/kq_i8.ptx`): `kq8_act` rounds the activations into records
    /// (x is not modified), `kq*_i8` multiplies the codes.
    pub(crate) fn linear_kq_i8(&mut self, w: &KqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        self.linear_kq_i8_shared(w, x, y, n_tok, &mut None)
    }

    /// The same for one of several matrices of the same activations
    /// (`linear_kquant_multi`): `have` is the fragment count of the records
    /// the previous matrix left in the scratch buffer, if any; a matrix
    /// planned with the same count reuses them (no second `kq8_act`).
    pub(crate) fn linear_kq_i8_shared(&mut self, w: &KqMat, x: View, y: View, n_tok: usize, have: &mut Option<usize>) -> Result<()> {
        let (rows, cols) = (w.rows, w.cols);
        let (pw, bstride, rcstride) = self.kq_geometry(w)?;
        let px = self.ptr_f32(x, n_tok * cols)?;
        let py = self.ptr_f32(y, n_tok * rows)?;
        if x.buf == y.buf && x.off < y.off + n_tok * rows * 4 && y.off < x.off + n_tok * cols * 4 {
            return Err(Error::Shape("linear_kquant_q8: x and y overlap".into()));
        }
        let nb = cols / QK;
        // 8 tokens per B fragment, up to 8 fragments (64 tokens) per CTA
        let (warps, nfrag) = self.kq_i8_plan(w.fmt, rows, n_tok);
        let tok_tiles = n_tok.div_ceil(8 * nfrag);
        let rec = tok_tiles * nb * nfrag * KQI_FREC;
        let records = self.scratch("kq_i8_rec", rec)?;
        let prec = self.ptr(records.into(), rec)?;
        if self.kq_i8_tune.probe != 2 && *have != Some(nfrag) {
            self.launch_1d("kq8_act", n_tok * nb * 8, 256, &[Arg::Ptr(px), Arg::Ptr(prec), Arg::U32(n_tok as u32), Arg::U32(nb as u32), Arg::U32(nfrag as u32), Arg::U32(self.kq_i8_tune.write_back as u32)])?;
        }
        *have = Some(nfrag);
        if self.kq_i8_tune.probe == 1 {
            return Ok(());
        }
        let row_tiles = rows.div_ceil(16 * warps);
        // ring: two entries (record of 8 fragments, row scales of 16 warps), counters
        let smem = (2 * (8 * KQI_FREC + 16 * 1024) + 16) as u32;
        let kernel = match w.fmt {
            KqFormat::Q4K => "kq4_i8",
            KqFormat::Q5K => "kq5_i8",
            KqFormat::Q6K => "kq6_i8",
        };
        if !self.kq_i8_smem_set {
            for k in ["kq4_i8", "kq5_i8", "kq6_i8"] {
                self.set_max_smem(k, smem)?;
            }
            self.kq_i8_smem_set = true;
        }
        self.launch(
            kernel,
            (row_tiles as u32, tok_tiles as u32),
            32 * (warps + KQI_NCOP) as u32,
            smem,
            &[Arg::Ptr(pw), Arg::Ptr(prec), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(nb as u32), Arg::U32(n_tok as u32), Arg::U32(nfrag as u32), Arg::Ptr(bstride), Arg::Ptr(rcstride)],
        )
    }

    pub(crate) fn embed_kquant_impl(&mut self, table: &KqMat, ids: &[u32], y: View) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        if let Some(bad) = ids.iter().find(|i| **i as usize >= table.rows) {
            return Err(Error::Shape(format!("embed_kquant: id {} >= {} rows", bad, table.rows)));
        }
        let (pw, bstride, rcstride) = self.kq_geometry(table)?;
        let py = self.ptr_f32(y, ids.len() * table.cols)?;
        let idb = self.scratch("embed_ids", ids.len() * 4)?;
        self.upload_impl(idb.into(), crate::host::u32_bytes(ids))?;
        let pi = self.ptr(idb.into(), ids.len() * 4)?;
        let nb = table.cols / QK;
        // one thread per weight: a CTA is one block of one token
        self.launch(
            "embed_kq",
            (nb as u32, ids.len() as u32),
            256,
            0,
            &[Arg::Ptr(pw), Arg::Ptr(pi), Arg::Ptr(py), Arg::U32(table.fmt.digit()), Arg::U32(nb as u32), Arg::Ptr(bstride), Arg::Ptr(rcstride)],
        )
    }
}
