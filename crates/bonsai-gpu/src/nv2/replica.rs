//! Weights on both devices, and steering ops to one of them
//! ([`crate::Backend::on_replica`], [`crate::Backend::fetch`]).

use super::Nv2Backend;
use crate::{AttnPrep, Backend, Error, PtqMat, Result, View};

impl Nv2Backend {
    pub(crate) fn reserve_impl(&mut self, bytes: usize) -> Result<()> {
        // the split is by parts, not bytes: leave slack, a matrix that does
        // not fit its pool simply gets its own allocation
        if self.opts.replicate {
            self.nv[0].reserve_weights(bytes)?;
            return self.nv[1].reserve_weights(bytes);
        }
        let first = (bytes as f64 * self.opts.split as f64) as usize;
        self.nv[0].reserve_weights(first + bytes / 16)?;
        self.nv[1].reserve_weights(bytes - first + bytes / 8)
    }

    pub(crate) fn on_replica_impl(&mut self, r: Option<usize>) -> Result<()> {
        if r.is_some_and(|r| r >= self.replicas()) {
            return Err(Error::Shape(format!("nv2: no replica {:?}", r)));
        }
        self.hint = r;
        Ok(())
    }

    pub(crate) fn fetch_impl(&mut self, v: View, bytes: usize) -> Result<()> {
        match self.hint {
            Some(d) if bytes > 0 => self.rd(d, v, bytes).map(|_| ()),
            _ => Ok(()),
        }
    }

    pub(crate) fn load_ptq_impl(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        let d = self.place;
        if self.opts.replicate {
            let a = self.nv[0].load_ptq1_0(data, rows, cols)?;
            let b = self.nv[1].load_ptq1_0(data, rows, cols)?;
            return Ok(PtqMat { buf: self.register_twin(d, [a.buf, b.buf])?, rows, cols });
        }
        let m = self.nv[d].load_ptq1_0(data, rows, cols)?;
        Ok(PtqMat { buf: self.register_weights(d, m.buf)?, rows, cols })
    }

    pub(crate) fn copy_impl(&mut self, src: View, dst: View, bytes: usize) -> Result<()> {
        for (s, t, d) in self.sources(src, bytes)? {
            let from = self.rd(d, View { buf: src.buf, off: s }, t - s)?;
            let to = self.wr(d, View { buf: dst.buf, off: dst.off + (s - src.off) }, t - s)?;
            self.nv[d].copy(from, to, t - s)?;
        }
        Ok(())
    }

    pub(crate) fn attn_prep_impl(&mut self, a: &AttnPrep) -> Result<()> {
        let d = self.pick(a.qf)?;
        let (n, hd) = (a.n_tok, a.hd);
        let (qw, kw) = (n * a.n_head * hd, n * a.n_head_kv * hd);
        let b = AttnPrep {
            q_norm: self.rd(d, a.q_norm, hd * 4)?,
            k_norm: self.rd(d, a.k_norm, hd * 4)?,
            cs: self.rd(d, a.cs, n * a.n_rot * 4)?,
            qf: self.rd(d, a.qf, 2 * qw * 4)?,
            k: self.rd(d, a.k, kw * 4)?,
            v: self.rd(d, a.v, kw * 4)?,
            qn: self.wr(d, a.qn, qw * 4)?,
            kn: self.wr(d, a.kn, kw * 4)?,
            k_row: self.wr(d, a.k_row, kw * 2)?,
            v_row: self.wr(d, a.v_row, kw * 2)?,
            ..*a
        };
        self.cur = d;
        self.nv[d].attn_prep(&b)
    }
}
