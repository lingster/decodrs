//! [`Qwen4Ops::q4_attn_prep`](crate::q4::Qwen4Ops) on the NVIDIA backend,
//! one launch (`kernels/q4_prep.ptx`): a CTA per (row, job), the jobs being
//! the query heads, the KV heads, pairs of indexer query heads and one for
//! the raw-key append and pool completion. A row's results depend on its
//! own inputs and, for a pool it completes, on the raw keys of the pool's
//! earlier positions (its own call's input rows, or the cache): never on
//! the other rows of the call.

use super::q4_attn::{shape, Q4_HD, Q4_NROT};
use super::{Arg, NvBackend};
use crate::q4::Q4AttnPrep;
use crate::Result;

impl NvBackend {
    pub(crate) fn q4_attn_prep_nv(&mut self, a: &Q4AttnPrep) -> Result<()> {
        const W: &str = "q4_attn_prep";
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        if a.hd != Q4_HD || a.n_rot != Q4_NROT || nkv == 0 || nh == 0 {
            return Err(shape(W, format!("the kernel serves head dim {Q4_HD} with {Q4_NROT} rotated dims (got {} / {})", a.hd, a.n_rot)));
        }
        if let Some(ix) = &a.idx {
            Self::q4_idx_shape(W, ix.idx_heads, ix.idx_hd, ix.ratio)?;
        }
        if nr == 0 {
            return Ok(());
        }
        let ratio = a.idx.map_or(0, |i| i.ratio);
        let c = self.q4_dev(W, &a.cache, a.rows.n_seqs, ratio)?;
        let hd = Q4_HD;
        let f = |be: &Self, v, n| be.ptr_f32(v, n);
        let (qg, k, v) = (f(self, a.qg, nr * nh * 2 * hd)?, f(self, a.k, nr * nkv * hd)?, f(self, a.v, nr * nkv * hd)?);
        let (qn, kn) = (f(self, a.q_norm, hd)?, f(self, a.k_norm, hd)?);
        let rope = f(self, a.rope, a.rows.max_kv * Q4_NROT)?;
        let q = f(self, a.q, nr * nh * hd)?;
        let (mut raw, mut qraw, mut ikn, mut iqn, mut iq, mut ih, mut jobs) = (0, 0, 0, 0, 0, 0, nh + nkv);
        if let Some(ix) = &a.idx {
            let id = ix.idx_hd;
            ih = ix.idx_heads;
            raw = f(self, ix.raw, nr * id)?;
            qraw = f(self, ix.q_raw, nr * ih * id)?;
            ikn = f(self, ix.k_norm, id)?;
            iqn = f(self, ix.q_norm, id)?;
            iq = f(self, ix.q, nr * ih * id)?;
            jobs += ih / 2 + 1;
        }
        // 8- and 16-byte vector accesses
        if [qg, k, v, qn, kn, q, raw, qraw, ikn, iqn, iq].iter().any(|p| p % 8 != 0) || rope % 16 != 0 {
            return Err(shape(W, "f32 inputs and outputs are 8-byte aligned, the rope table 16".into()));
        }
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let span = self.ptr(a.rows.span, a.rows.n_seqs * 8)?;
        let [tbl, stride, prows, bb] = c.args();
        let entry = if a.cache.kv_q4 { "q4_prep_q4" } else { "q4_prep" };
        self.launch(
            entry,
            (nr as u32, jobs as u32),
            128,
            0,
            &[
                Arg::Ptr(qg),
                Arg::Ptr(k),
                Arg::Ptr(v),
                Arg::Ptr(qn),
                Arg::Ptr(kn),
                Arg::Ptr(rope),
                Arg::Ptr(q),
                Arg::Ptr(raw),
                Arg::Ptr(qraw),
                Arg::Ptr(ikn),
                Arg::Ptr(iqn),
                Arg::Ptr(iq),
                Arg::Ptr(c.kbase),
                Arg::Ptr(c.vbase),
                Arg::Ptr(c.rbase),
                Arg::Ptr(c.obase),
                tbl,
                stride,
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(seq),
                Arg::Ptr(span),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::U32(ih as u32),
                Arg::U32(ratio as u32),
                Arg::F32(a.eps),
            ],
        )
    }
}
