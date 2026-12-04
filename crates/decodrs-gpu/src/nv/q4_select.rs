//! [`Qwen4Ops::q4_select`](crate::q4::Qwen4Ops) on the NVIDIA backend: the
//! indexer's scores (`kernels/q4_score.ptx`, a thread per pool for a tile of
//! up to 8 consecutive rows of one sequence, which read each key once) into
//! a scratch row per call row, then the per-row top `n_top`
//! (`kernels/q4_topk.ptx`, a CTA per row, radix select + ordered compaction).
//!
//! Score arithmetic (bitwise the same in any call): per head an f32 fma
//! chain over the 128 dims in order from 0 of the f32 query and the f16
//! pooled key, then `((0 + relu(d0)) + relu(d1) + ...) * inv` as the CPU
//! does. The CPU sums the dot products in f64; the difference is the f32
//! rounding of a 128-term chain (`tests/q4_select.rs` measures it).

use super::q4_attn::{shape, Q4_IHD, Q4_IHEADS};
use super::{Arg, NvBackend};
use crate::q4::Q4Select;
use crate::Result;

/// Rows of one sequence sharing a score CTA's key reads (`RT` of the tiled entry).
const Q4_SCORE_TILE: usize = 8;

impl NvBackend {
    pub(crate) fn q4_select_nv(&mut self, a: &Q4Select) -> Result<()> {
        const W: &str = "q4_select";
        let nr = a.rows.n_rows;
        // tiles of 8 rows while a sequence has several rows in the call
        let entry = Q4_IHEADS.iter().find(|h| h.0 == a.idx_heads).map(|h| if a.rows.max_seq_rows > 1 { h.2 } else { h.1 });
        let Some(entry) = entry.filter(|_| a.idx_hd == Q4_IHD && a.ratio > 0 && a.n_top > 0) else {
            return Err(shape(W, format!("the kernels serve {:?} heads of {Q4_IHD}, ratio > 0, n_top > 0 (got {} x {}, {}, {})", Q4_IHEADS.map(|h| h.0), a.idx_heads, a.idx_hd, a.ratio, a.n_top)));
        };
        // the most pools a row can see: no row needs a selection otherwise
        let max_vis = a.rows.max_kv / a.ratio;
        if nr == 0 || max_vis <= a.n_top {
            return Ok(());
        }
        let c = self.q4_dev(W, &a.cache, a.rows.n_seqs, a.ratio)?;
        let q = self.ptr_f32(a.q, nr * a.idx_heads * Q4_IHD)?;
        let sel = self.ptr(a.sel, nr * a.n_top * 4)?;
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let span = self.ptr(a.rows.span, a.rows.n_seqs * 8)?;
        let scs = max_vis.next_multiple_of(32);
        if nr * scs > u32::MAX as usize {
            return Err(shape(W, format!("{nr} rows of {max_vis} pools is too many")));
        }
        let scb = self.scratch("q4_scores", nr * scs * 4)?;
        let sc = self.ptr(scb.into(), nr * scs * 4)?;
        let [tbl, stride, prows, bb] = c.args();
        let inv = 1.0 / (a.idx_hd as f32).sqrt();
        self.launch(
            entry,
            (max_vis.div_ceil(128) as u32, if a.rows.max_seq_rows > 1 { nr.div_ceil(Q4_SCORE_TILE) + a.rows.n_seqs } else { nr } as u32),
            128,
            0,
            &[
                Arg::Ptr(q),
                Arg::Ptr(c.obase),
                tbl,
                stride,
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(span),
                Arg::U32(a.rows.n_seqs as u32),
                Arg::Ptr(sc),
                Arg::U32(scs as u32),
                Arg::U32(a.ratio as u32),
                Arg::U32(a.n_top as u32),
                Arg::F32(inv),
            ],
        )?;
        self.launch(
            "q4_topk",
            (nr as u32, 1),
            512,
            0,
            &[Arg::Ptr(sc), Arg::U32(scs as u32), Arg::Ptr(pos), Arg::U32(a.ratio as u32), Arg::U32(a.n_top as u32), Arg::Ptr(sel)],
        )
    }
}
