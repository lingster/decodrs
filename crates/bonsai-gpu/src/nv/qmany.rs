//! [`NvBackend::linear_q_many`]: several single-matrix Q8_0 / NVFP4
//! products of the same few rows in one launch of the few-row kernel
//! (`q8_mv_many` / `fp4_mv_many`): the CTAs of product j are the tiles
//! `[end_{j-1}, end_j)` of the grid, its pointers are launch parameters (no
//! upload per call). Each result is the bits `linear_q` gives.

use super::qmat::{QKernels, MV_CHUNK, MV_FUSED_MAX, MV_GROUPS_PER_WARP};
use super::{Arg, NvBackend};
use crate::qmat::{QFmt, GROUP, TILE};
use crate::{QLinear, Result, View};

/// Products per launch.
const MANY_MAX: usize = 5;

impl NvBackend {
    pub(crate) fn linear_q_many_impl(&mut self, ops: &[QLinear], n_rows: usize) -> Result<()> {
        if n_rows == 0 || ops.is_empty() {
            return Ok(());
        }
        let first = &ops[0].w;
        let fits = ops.iter().all(|o| o.w.n_mat == 1 && o.w.scale.is_none() && o.w.fmt == first.fmt && o.w.cols == first.cols)
            && ops.iter().all(|o| self.q_kind(o.w.rows, false, n_rows) == QKernels::Mv);
        if !fits {
            for o in ops {
                self.linear_q_impl(&o.w, o.x, o.y, n_rows)?;
            }
            return Ok(());
        }
        for chunk in ops.chunks(MANY_MAX) {
            self.q_many_launch(chunk, n_rows)?;
        }
        Ok(())
    }

    fn q_many_launch(&mut self, ops: &[QLinear], n_rows: usize) -> Result<()> {
        let (fmt, cols) = (ops[0].w.fmt, ops[0].w.cols);
        // activations: f32 rows (rounded in the kernel) or int8 per distinct input
        let fused = n_rows <= MV_FUSED_MAX;
        let mut xs: Vec<View> = Vec::new();
        for o in ops {
            if !xs.contains(&o.x) {
                xs.push(o.x);
            }
        }
        let mut xp = Vec::new();
        for (i, x) in xs.iter().enumerate() {
            xp.push(if fused { (0, self.ptr_f32(*x, n_rows * cols)?) } else { self.q_act_at(*x, n_rows, cols, i * n_rows, xs.len() * n_rows)? });
        }
        let mut args = vec![Arg::U32(cols as u32), Arg::U32(n_rows as u32), Arg::U32(n_rows.min(MV_CHUNK) as u32)];
        let mut end = 0usize;
        for j in 0..MANY_MAX {
            match ops.get(j) {
                Some(o) => {
                    end += o.w.rows.div_ceil(TILE);
                    let (xq, xd) = xp[xs.iter().position(|x| *x == o.x).unwrap()];
                    let pw = self.ptr(o.w.buf.into(), fmt.device_mat_bytes(o.w.rows, cols))?;
                    let py = self.ptr_f32(o.y, n_rows * o.w.rows)?;
                    args.extend([Arg::Ptr(end as u64 | (o.w.rows as u64) << 32), Arg::Ptr(pw), Arg::Ptr(xq), Arg::Ptr(xd), Arg::Ptr(py)]);
                }
                None => args.extend([Arg::Ptr(end as u64), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0)]),
            }
        }
        let ng = cols / GROUP;
        let warps = ng.div_ceil(MV_GROUPS_PER_WARP).clamp(1, 16);
        let nt = n_rows.min(MV_CHUNK);
        let smem = warps * (256 + nt * 144) + ng * nt * 128;
        let name = match fmt {
            QFmt::Q8_0 => "q8_mv_many",
            QFmt::Nvfp4 => "fp4_mv_many",
        };
        if !self.q_mv_many_smem_set {
            for n in ["q8_mv_many", "fp4_mv_many"] {
                self.set_max_smem(n, 96 * 1024)?;
            }
            self.q_mv_many_smem_set = true;
        }
        self.launch(name, (end as u32, 1), (warps * 32) as u32, smem as u32, &args)
    }
}
