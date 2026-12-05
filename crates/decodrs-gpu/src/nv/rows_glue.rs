//! Multi-sequence serving: host side of `kernels/rows_glue.ptx` (RoPE with a
//! position per row, arg-max and top-k candidates of every row of logits).

use super::{cu, Arg, NvBackend};
use crate::{Backend, Error, Result, View};

/// Most candidates per row `top_candidates_rows` asks the device for; a row
/// that needs more goes through the one-row path.
const ROWS_TOP_CAP: usize = 1024;

impl NvBackend {
    pub(crate) fn rope_rows_impl(&mut self, x: View, table: View, pos: &[u32], n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        if n_rot % 2 != 0 || n_rot > hd {
            return Err(Error::Shape("rope_rows: n_rot must be even and <= hd".into()));
        }
        let n_tok = pos.len();
        if n_tok == 0 {
            return Ok(());
        }
        let max_pos = *pos.iter().max().unwrap() as usize;
        let px = self.ptr_f32(x, n_tok * n_head * hd)?;
        let pt = self.ptr_f32(table, (max_pos + 1) * n_rot)?;
        let pb = self.scratch("rows_pos", n_tok * 4)?;
        self.upload_impl(pb.into(), crate::host::u32_bytes(pos))?;
        let pp = self.ptr(pb.into(), n_tok * 4)?;
        let n = n_tok * n_head * (n_rot / 2);
        self.launch_1d("rope_rows", n, 256, &[Arg::Ptr(px), Arg::Ptr(pt), Arg::Ptr(pp), Arg::U32(n_tok as u32), Arg::U32(n_head as u32), Arg::U32(hd as u32), Arg::U32(n_rot as u32)])
    }

    /// Queue the two arg-max launches for `n_rows` rows of `n`; the records
    /// `{ index u32, value f32 }`, one per row, end up at the returned view.
    fn argmax_rows_launch(&mut self, x: View, n: usize, n_rows: usize) -> Result<View> {
        if n == 0 || n_rows == 0 {
            return Err(Error::Shape("argmax_rows of nothing".into()));
        }
        let px = self.ptr_f32(x, n * n_rows)?;
        // 256 threads x 32 elements per CTA
        let n_part = n.div_ceil(256 * 32);
        let bytes = n_rows * (n_part + 1) * 8;
        let part = self.scratch("argmax_rows", bytes)?;
        let pp = self.ptr(part.into(), bytes)?;
        self.launch("argmax_rows_part", (n_part as u32, n_rows as u32), 256, 0, &[Arg::Ptr(px), Arg::U32(n as u32), Arg::Ptr(pp), Arg::U32(n_part as u32)])?;
        let off = n_rows * n_part * 8;
        self.launch("argmax_rows_final", (n_rows as u32, 1), 256, 0, &[Arg::Ptr(pp), Arg::U32(n_part as u32), Arg::Ptr(pp + off as u64)])?;
        Ok(View { buf: part, off })
    }

    pub(crate) fn argmax_rows_impl(&mut self, x: View, n: usize, n_rows: usize) -> Result<Vec<u32>> {
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        let rec = self.argmax_rows_launch(x, n, n_rows)?;
        let mut b = vec![0u8; n_rows * 8];
        self.download_impl(rec, &mut b)?;
        Ok(b.chunks_exact(8).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Per row: everything within the current threshold distance of the
    /// row's maximum, in one select launch and one read-back for all rows. A
    /// row whose list came out shorter than `k` or longer than the cap is
    /// redone through the one-row path (which adapts the distance).
    pub(crate) fn top_candidates_rows_impl(&mut self, x: View, n: usize, k: usize, n_rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        if k == 1 && n > 0 {
            let top = self.argmax_rows_launch(x, n, n_rows)?;
            let mut b = vec![0u8; n_rows * 8];
            self.download_impl(top, &mut b)?;
            return Ok(b
                .chunks_exact(8)
                .map(|c| {
                    let id = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let val = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    vec![(id, val)]
                })
                .collect());
        }
        if k == 0 || k > ROWS_TOP_CAP / 2 || n == 0 {
            return (0..n_rows).map(|r| self.top_candidates(x.add_f32(r * n), n, k)).collect();
        }
        let px = self.ptr_f32(x, n * n_rows)?;
        let top = self.argmax_rows_launch(x, n, n_rows)?;
        let ptop = self.ptr(top, n_rows * 8)?;
        let ostride = 8 + ROWS_TOP_CAP * 8;
        let out = self.scratch("top_rows_out", n_rows * ostride)?;
        let pout = self.ptr(out.into(), n_rows * ostride)?;
        let db = self.scratch("top_rows_delta", n_rows * 4)?;
        let deltas = vec![self.top_delta; n_rows];
        self.upload_impl(db.into(), crate::host::f32_bytes(&deltas))?;
        let pd = self.ptr(db.into(), n_rows * 4)?;
        // zero the counts (the lists are short: zero them whole)
        cu!(self, (self.cu.memset_d8_async)(pout, 0, n_rows * ostride, std::ptr::null_mut()));
        self.launch(
            "select_ge_rows",
            (n.div_ceil(32 * 256) as u32, n_rows as u32),
            256,
            0,
            &[Arg::Ptr(px), Arg::U32(n as u32), Arg::Ptr(ptop), Arg::Ptr(pd), Arg::Ptr(pout), Arg::U32(ROWS_TOP_CAP as u32), Arg::Ptr(ostride as u64)],
        )?;
        let mut bytes = vec![0u8; n_rows * ostride];
        self.download_impl(out.into(), &mut bytes)?;
        let mut res = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let b = &bytes[r * ostride..(r + 1) * ostride];
            let count = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
            if count < k.min(n) || count > ROWS_TOP_CAP {
                res.push(self.top_candidates(x.add_f32(r * n), n, k)?);
                continue;
            }
            res.push(b[8..8 + count * 8].chunks_exact(8).map(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]), f32::from_le_bytes([c[4], c[5], c[6], c[7]]))).collect());
        }
        Ok(res)
    }
}
