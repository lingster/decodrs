//! Launch logic of the fused decode glue (`kernels/fuse.ptx`): each op runs
//! as one launch where the kernel's shape assumptions hold, and as the ops
//! it stands for otherwise. Cards tuned before the kernels existed (68 SMs)
//! always take the unfused sequence.
use super::{Arg, NvBackend};
use crate::{fused, DType, GdnIn, PtqMat, Result, View};

/// A mat-vec's partial sums, left unreduced for a fused kernel: column `t`
/// at `part + t * stride` bytes, `[chunks][rows]` f32 each.
pub(crate) struct Parts {
    pub part: u64,
    pub stride: usize,
    pub chunks: usize,
}

/// Which fused decode kernels are used. Each can be turned off for
/// measurements: `DECODRS_FUSED_GATE=0` (`sigmoid_fold`),
/// `DECODRS_FUSED_FFN=0`
/// (`reduce_gated_fold`), `DECODRS_FUSED_CHAIN=0` (`gdn_in`).
#[derive(Clone, Copy, Debug)]
pub struct Fused {
    pub gate: bool,
    pub ffn: bool,
    pub chain: bool,
}

impl Default for Fused {
    fn default() -> Self {
        let on = |name: &str| !std::env::var(name).is_ok_and(|v| v == "0");
        Fused { gate: on("DECODRS_FUSED_GATE"), ffn: on("DECODRS_FUSED_FFN"), chain: on("DECODRS_FUSED_CHAIN") }
    }
}

fn fold_block_ok(block: usize, width: usize) -> bool {
    block.is_power_of_two() && (2..=1024).contains(&block) && width % block == 0
}

impl NvBackend {
    fn fuses(&self, on: bool) -> bool {
        on && self.info.sm_count != 68
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sigmoid_fold_impl(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_tok: usize, n_head: usize, hd: usize, block: usize, signs: Option<View>) -> Result<()> {
        let width = n_head * hd;
        if !self.fuses(self.opts.fused.gate) || !fold_block_ok(block, width) || n_tok == 0 || width == 0 {
            return fused::sigmoid_fold_unfused(self, gate, gate_stride, x, y, n_tok, n_head, hd, block, signs);
        }
        self.enter()?;
        let n = n_tok * width;
        let ps = match signs {
            Some(s) => self.ptr_f32(s, width)?,
            None => 0,
        };
        let args = [
            Arg::Ptr(self.ptr_f32(x, n)?),
            Arg::Ptr(self.ptr_f32(gate, (n_tok * n_head - 1) * gate_stride + hd)?),
            Arg::Ptr(self.ptr_f32(y, n)?),
            Arg::Ptr(ps),
            Arg::U32(width as u32),
            Arg::U32(block as u32),
            Arg::F32(1.0 / (block as f32).sqrt()),
            Arg::U32(hd as u32),
            Arg::U32(gate_stride as u32),
        ];
        self.launch("sigmoid_fold", ((width / block) as u32, n_tok as u32), (block / 2) as u32, 0, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_gated_fold_impl(&mut self, w: &PtqMat, x: View, gate: View, up: View, y: View, n_tok: usize, block: usize, signs: Option<View>) -> Result<()> {
        let width = w.rows / 2;
        if !self.fuses(self.opts.fused.ffn) || w.rows % 2 != 0 || !fold_block_ok(block, width) || !(1..=2).contains(&n_tok) {
            return fused::linear_gated_fold_unfused(self, w, x, gate, up, y, n_tok, block, signs);
        }
        self.enter()?;
        let Some(p) = self.linear_ptq1_0_parts(w, x, &[(width, gate), (width, up)], n_tok, None, true)? else {
            return crate::Backend::gated_fold(self, up, Some(gate), y, n_tok, width, block, signs, None, None);
        };
        let ps = match signs {
            Some(s) => self.ptr_f32(s, width)?,
            None => 0,
        };
        let args = [
            Arg::Ptr(p.part),
            Arg::Ptr(self.ptr_f32(y, n_tok * width)?),
            Arg::Ptr(ps),
            Arg::U32(width as u32),
            Arg::U32(block as u32),
            Arg::F32(1.0 / (block as f32).sqrt()),
            Arg::U32(p.chunks as u32),
            Arg::Ptr(p.stride as u64),
        ];
        self.launch("reduce_gated_fold", ((width / block) as u32, n_tok as u32), (block / 2) as u32, 0, &args)
    }

    pub(crate) fn gdn_in_impl(&mut self, a: &GdnIn) -> Result<()> {
        let n = a.n_tok;
        let zdim = a.w.rows.saturating_sub(a.conv_dim);
        let rows = a.conv_rows + a.pre.is_some() as usize;
        let fits = (1..=2).contains(&n) && n < self.opts.mma_min_tokens && n < self.opts.glue_batch_min_tokens && (1..=2).contains(&a.dense.len()) && zdim > 0 && a.conv_dim > 0 && (2..=8).contains(&a.ks) && a.n_keep <= rows && rows < 256 && a.dense.iter().all(|d| d.w.off % d.dtype.size() == 0);
        if !self.fuses(self.opts.fused.chain) || !fits {
            return fused::gdn_in_unfused(self, a);
        }
        self.enter()?;
        let Some(p) = self.linear_ptq1_0_parts(a.w, a.x, &[(a.conv_dim, a.q), (zdim, a.z)], n, None, true)? else {
            return fused::gdn_in_rest(self, a);
        };
        // linear_dense's CTA width for a single token
        let block = if a.e < 4096 { 128 } else { 1024 };
        let kind = |t: DType| match t {
            DType::F32 => 0u32,
            DType::F16 => 1,
            DType::BF16 => 2,
        };
        let d0 = a.dense[0];
        let d1 = a.dense.get(1).copied();
        let pw0 = self.ptr(d0.w, d0.rows * a.e * d0.dtype.size())?;
        let pg0 = self.ptr_f32(d0.y, n * d0.rows)?;
        let (pw1, pg1, rows1, kind1) = match d1 {
            Some(d) => (self.ptr(d.w, d.rows * a.e * d.dtype.size())?, self.ptr_f32(d.y, n * d.rows)?, d.rows, kind(d.dtype)),
            None => (0, 0, 0, 0),
        };
        let ppre = match a.pre {
            Some(v) => self.ptr_f32(v, a.conv_dim)?,
            None => 0,
        };
        let args = [
            Arg::Ptr(p.part),
            Arg::Ptr(p.stride as u64),
            Arg::U32(p.chunks as u32),
            Arg::Ptr(pw0),
            Arg::Ptr(pw1),
            Arg::Ptr(self.ptr_f32(a.h, n * a.e)?),
            Arg::Ptr(pg0),
            Arg::Ptr(pg1),
            Arg::U32(d0.rows as u32),
            Arg::U32(rows1 as u32),
            Arg::U32(a.e as u32),
            Arg::U32(kind(d0.dtype) | kind1 << 8),
            Arg::Ptr(self.ptr_f32(a.q, n * a.conv_dim)?),
            Arg::Ptr(self.ptr_f32(a.state, a.conv_dim * (a.ks - 1))?),
            Arg::Ptr(self.ptr_f32(a.kernel, a.conv_dim * a.ks)?),
            Arg::Ptr(self.ptr_f32(a.cv, rows * a.conv_dim)?),
            Arg::U32(n as u32),
            Arg::U32(a.conv_dim as u32),
            Arg::U32((a.ks | a.n_keep << 8) as u32),
            Arg::Ptr(ppre),
            Arg::Ptr(self.ptr_f32(a.z, n * zdim)?),
            Arg::U32(zdim as u32),
            Arg::Ptr(self.ptr_f32(a.conv_x, a.conv_rows * a.conv_dim)?),
            Arg::U32(a.conv_rows as u32),
        ];
        let grid_x = d0.rows + rows1 + a.conv_dim.div_ceil(block) + zdim.div_ceil(block);
        self.launch("gdn_in", (grid_x as u32, n as u32), block as u32, 0, &args)
    }
}
