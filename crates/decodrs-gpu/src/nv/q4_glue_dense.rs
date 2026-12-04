//! Two stacked dense products of the same rows in `kernels/inkg_dot.inc`'s
//! order, `y1 = W1 x` (`rank` rows) and `y2 = W2 x` (`nout - rank` rows),
//! with the mixer's epilogue (`silu(y1 * inv)`, `y2 * inv`) or none (`raw`,
//! `inv = 1`: the router's logits and shared logit). The variant depends on
//! the row count only through speed: every one sums each (output, row) in
//! the same order, so a row's bits do not depend on the other rows.
//!
//! | rows | kernel | shape |
//! |---|---|---|
//! | 1 | `q4g_down_s` | a CTA of 8 slice warps per output |
//! | 2 | `q4g_down_w2` | 8 slice warps x 4 outputs x 2 rows |
//! | 3 .. 32 | `q4g_down_w4` | 8 slice warps x 4 outputs x 4 rows |
//! | 33 + | `q4g_down_t[_f]` | tiles of 16 rows x 32 outputs in shared memory |
//!
//! The blocked kernels need `rank % 4 == 0`, the tiled one `K % 8 == 0` and
//! 16-byte aligned weights; otherwise the warp-per-output `q4g_down` runs.

use super::ink_glue::{variant, Variant, NSL};
use super::{Arg, NvBackend};
use crate::Result;

/// The pointers and sizes of [`NvBackend::q4_dense2`] (`pi` may be 0 when
/// `nout == rank`).
pub(super) struct Dense2 {
    pub r: usize,
    pub k: usize,
    pub rank: usize,
    pub nout: usize,
    pub pd: u64,
    pub pi: u64,
    pub bf: bool,
    pub px: u64,
    pub plo: u64,
    pub pinj: u64,
    pub inv: f32,
    pub raw: bool,
}

impl NvBackend {
    pub(super) fn q4_dense2(&mut self, d: &Dense2) -> Result<()> {
        let mut args = vec![
            Arg::U32(d.r as u32),
            Arg::U32(d.k as u32),
            Arg::U32(d.rank as u32),
            Arg::U32(d.nout as u32),
            Arg::Ptr(d.pd),
            Arg::Ptr(d.pi),
            Arg::U32(d.bf as u32),
            Arg::Ptr(d.px),
            Arg::Ptr(d.plo),
            Arg::Ptr(d.pinj),
            Arg::F32(d.inv),
            Arg::U32(d.raw as u32),
        ];
        let blocked = d.rank % 4 == 0;
        if d.r > 32 && d.k % 8 == 0 && d.pd % 16 == 0 && d.pi % 16 == 0 {
            args.remove(6);
            let name = if d.bf { "q4g_down_t" } else { "q4g_down_t_f" };
            return self.launch(name, (d.nout.div_ceil(32) as u32, d.r.div_ceil(16) as u32), 512, 0, &args);
        }
        let w = |name, rt| Variant { name, rt, per_cta: 4, threads: (NSL * 32) as u32 };
        let v = match d.r {
            1 => variant("q4g_down", "q4g_down_s", 1, NSL, 4),
            2 if blocked => w("q4g_down_w2", 2),
            3..=32 if blocked => w("q4g_down_w4", 4),
            _ => variant("q4g_down", "q4g_down_s", usize::MAX, NSL, 4),
        };
        self.launch(v.name, (d.nout.div_ceil(v.per_cta) as u32, d.r.div_ceil(v.rt) as u32), v.threads, 0, &args)
    }
}
