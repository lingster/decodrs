//! Multi-sequence serving: the fixed-point PTQ1_0 linear for the 1..16 rows
//! of a batched decode pass (`kernels/ptq_fx.ptx`).
//!
//! The arithmetic is `ptq_s4_p4`'s (activations rounded to 16-bit fixed
//! point per row and 128-column block, exact integer products, blocks
//! accumulated in order in f32), and every row's result is bit-identical to
//! it at every row count: which kernel serves a row is invisible. What
//! differs is the machinery: `ptq_s4` is built for 256-token prefill chunks
//! (ring, copier warps, one large CTA per SM) and has a floor of about
//! 1 500-2 500 SM-cycles per k-block whatever the token count; `ptq_fx` has
//! self-contained warps and none.

use super::batch::s4_perm;
use super::{Arg, NvBackend};
use crate::ptq::{BLOCK_BYTES, QK};
use crate::{Backend, Result};

/// Most rows one launch of the small-row kernel takes (two fragments).
pub const FX_ROWS_MAX: usize = 16;

impl NvBackend {
    /// Whether the small-row kernel serves this call (else `ptq_s4_p4`,
    /// with the same results).
    pub(crate) fn fx_applies(&self, pw: u64, rows: usize, row_stride: u64, blk_stride: u64, n_tok: usize) -> bool {
        n_tok <= self.opts.fx_max_rows.min(FX_ROWS_MAX)
            && self.opts.act_planes == 4
            && row_stride == BLOCK_BYTES as u64
            && blk_stride == (rows * BLOCK_BYTES) as u64
            && rows % 4 == 0
            && pw % 16 == 0
    }

    /// Geometry of the small-row kernel: `(tiles per CTA, warps per tile)`.
    ///
    /// A CTA stages the plane records in its shared memory, so one is
    /// resident per SM and it should be as full as it can be (32 warps):
    /// the tiles (16 matrix rows each) are spread over the SMs in as few
    /// equal waves as possible, and what is left of the 32 warps splits
    /// each tile's blocks between several warps (`ks`, see the kernel).
    pub fn plan_fx(&self, rows: usize, bpr: usize, nfrag: usize) -> (usize, usize) {
        // register budget of tests/resources.rs: 64 on sm_86 (32 warps),
        // 72 on sm_120 where s4 MMA is lowered to s8 MMA (cap at 24 warps = 768 threads)
        let wmax: usize = if super::CUDA_ARCH.starts_with("sm_120") { 24 } else { 32 };
        let _ = nfrag;
        let sms = self.info.sm_count as usize;
        let tiles = rows.div_ceil(16);
        let waves = tiles.div_ceil(sms * wmax);
        let mut wt = tiles.div_ceil(sms * waves).clamp(1, wmax);
        if self.fx_tune.warps != 0 {
            wt = self.fx_tune.warps.min(wmax);
        }
        // The split costs two 128-bit shared stores and loads per block
        // (+24 % at 16 tiles per SM, where the SM is already busy) and its
        // products make the chunks smaller: only matrices that leave an SM
        // mostly idle take it, three warps to a tile (measured best at every
        // row count for the 5-tile matrices; 2: +8 %, 6: +2..11 %).
        let mut ks = if wt <= 8 { (wmax / wt).clamp(1, bpr.min(3)) } else { 1 };
        if self.fx_tune.ksplit != 0 {
            ks = self.fx_tune.ksplit.clamp(1, wmax / wt);
        }
        (wt, ks)
    }

    /// `act_s4_p4` + `ptq_fx_f{1,2}`. Arguments as prepared by
    /// `linear_ptq1_0_impl`; `add != 0` (single segment): `y = add + W x`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_fx(&mut self, pw: u64, px: u64, py: [u64; 3], seg: (usize, usize), rows: usize, bpr: usize, blk_stride: u64, n_tok: usize, add: u64) -> Result<()> {
        let perm = match self.scratch.get("s4_perm").copied() {
            Some(b) => b,
            None => {
                let b = self.alloc_raw(QK, false)?;
                self.upload(b.into(), &s4_perm())?;
                self.scratch.insert("s4_perm", b);
                b
            }
        };
        let pperm = self.ptr(perm.into(), QK)?;
        let nfrag = n_tok.div_ceil(8);
        // token columns staged per fragment (a power of two), and the slots
        // act_s4 has to fill
        let lr = if nfrag == 1 { n_tok.next_power_of_two().trailing_zeros() as usize } else { 3 };
        let rp = 1usize << lr;
        let n_slots = if nfrag == 1 { rp } else { 16 };
        let rec = nfrag * (2 * 4 * 256 + 32);
        let nb = bpr * rec;
        let records = self.scratch("s4_records", nb)?;
        let pb = self.ptr(records.into(), nb)?;
        if self.fx_tune.skip != 1 {
            self.launch_1d("act_s4_p4", n_slots * bpr * 32, 256, &[Arg::Ptr(px), Arg::Ptr(pb), Arg::Ptr(pperm), Arg::U32(n_tok as u32), Arg::U32(bpr as u32), Arg::U32(nfrag as u32), Arg::U32(n_slots as u32)])?;
        }
        if self.fx_tune.skip == 2 {
            return Ok(());
        }
        let (wt, ks) = self.plan_fx(rows, bpr, nfrag);
        let warps = wt * ks;
        let (name, bit) = if nfrag == 1 { ("ptq_fx_f1", 1) } else { ("ptq_fx_f2", 2) };
        let blk_stride = if self.fx_tune.probe == 1 { 0 } else { blk_stride };
        // shared memory: the warps' tile areas, then per block of a chunk the
        // tiles' products (ks > 1) and the plane record: as many blocks as fit
        let reserved = if super::CUDA_ARCH.starts_with("sm_120") { 1024 } else { 0 };
        let limit = (self.info.max_smem_optin as usize).saturating_sub(reserved).min(163 * 1024 - reserved);
        let rec_c = nfrag * (256 * rp + 32);
        let per_block = rec_c + if ks > 1 { wt * nfrag * 256 * (rp / 2).max(1) } else { 0 };
        let mut chb = ((limit - warps * 448) / per_block).clamp(1, bpr);
        if self.fx_tune.chunk != 0 {
            chb = chb.min(self.fx_tune.chunk);
        }
        let smem = (warps * 448 + chb * per_block) as u32;
        if self.fx_smem_set & bit == 0 {
            self.set_max_smem(name, limit as u32)?;
            self.fx_smem_set |= bit;
        }
        self.launch(
            name,
            (rows.div_ceil(16 * wt) as u32, 1),
            32 * warps as u32,
            smem,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(pb),
                Arg::Ptr(py[0]),
                Arg::Ptr(py[1]),
                Arg::Ptr(py[2]),
                Arg::Ptr(add),
                Arg::U32(rows as u32),
                Arg::U32(bpr as u32),
                Arg::Ptr(blk_stride),
                Arg::U32(n_tok as u32),
                Arg::U32(seg.0 as u32),
                Arg::U32(seg.1 as u32),
                Arg::U32(chb as u32),
                Arg::U32(ks as u32),
                Arg::U32(lr as u32),
            ],
        )
    }
}

/// Host definition of the fixed-point PTQ1_0 linear (`act_s4_p4` +
/// `ptq_s4_p4` / `ptq_fx_*`), bit for bit: what "correct" means for the
/// fixed-point regime. `wq` is the matrix in GGUF (row-major) block order,
/// `x` is `[n_tok][cols]`; returns `[n_tok][rows]`.
///
/// Per token and 128-column block: activations clamped to +-65504, step
/// `s = max|x| / 32767`, `q = round_to_even(x * (32767 / max|x|))`; per
/// matrix row and block the exact integer `I = sum trit * q`; blocks
/// accumulated in order from +0 with `c = fma(float(I), d * s, c)`; a
/// residual addend is added last.
pub fn reference(wq: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize, add: Option<&[f32]>) -> Vec<f32> {
    let bpr = cols / QK;
    assert_eq!(wq.len(), rows * bpr * BLOCK_BYTES);
    // trits (-1, 0, 1) and scale of every block
    let mut trits = vec![0i8; rows * cols];
    let mut d = vec![0f32; rows * bpr];
    for r in 0..rows {
        for k in 0..bpr {
            let blk = &wq[(r * bpr + k) * BLOCK_BYTES..][..BLOCK_BYTES];
            for (m, b) in blk[..26].iter().enumerate() {
                let (t, e) = (crate::ptq::byte_trits(*b), crate::ptq::byte_elements(m));
                for n in 0..5 {
                    if e[n] != usize::MAX {
                        trits[r * cols + k * QK + e[n]] = t[n] as i8 - 1;
                    }
                }
            }
            d[r * bpr + k] = crate::host::f16_to_f32(u16::from_le_bytes([blk[26], blk[27]]));
        }
    }
    let mut y = vec![0f32; n_tok * rows];
    let mut q = vec![0i32; cols];
    let mut s = vec![0f32; bpr];
    for t in 0..n_tok {
        for k in 0..bpr {
            let xb: Vec<f32> = x[t * cols + k * QK..][..QK].iter().map(|v| v.min(65504.0).max(-65504.0)).collect();
            let m = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let inv = if m > 0.0 { 32767.0f32 / m } else { 0.0 };
            s[k] = m / 32767.0f32;
            for (i, v) in xb.iter().enumerate() {
                q[k * QK + i] = (v * inv).round_ties_even() as i32;
            }
        }
        for r in 0..rows {
            let mut c = 0f32;
            for k in 0..bpr {
                let tr = &trits[r * cols + k * QK..][..QK];
                let i: i32 = tr.iter().zip(&q[k * QK..][..QK]).map(|(w, q)| *w as i32 * q).sum();
                c = (i as f32).mul_add(d[r * bpr + k] * s[k], c);
            }
            y[t * rows + r] = match add {
                Some(a) => c + a[t * rows + r],
                None => c,
            };
        }
    }
    y
}
