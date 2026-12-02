//! [`Backend`] for [`Nv2Backend`]: memory, weights and the primitive ops.
//! Every op is the single-device op on the device [`route`](super::route)
//! picks, after its inputs were made current there.

use super::valid::BOTH;
use super::Nv2Backend;
use crate::{AttnArgs, Backend, Buf, DType, Error, GdnArgs, GdnSpecArgs, NormKind, PtqMat, Q6Mat, Result, View};

impl Backend for Nv2Backend {
    fn name(&self) -> &'static str {
        "nv2"
    }

    // ------------------------------------------------------------ memory

    fn alloc(&mut self, bytes: usize) -> Result<Buf> {
        Ok(self.alloc_mirrored(bytes))
    }

    fn free(&mut self, buf: Buf) -> Result<()> {
        if self.busy.iter().any(|x| x.1 == buf.0) {
            self.drain()?;
        }
        let e = self.entry(buf)?;
        let inner = e.inner;
        for d in 0..2 {
            if let Some(i) = inner[d] {
                self.nv[d].free(i)?;
            }
        }
        self.bufs[buf.0 as usize] = None;
        self.unread.retain(|u| u.buf != buf.0);
        self.affinity.retain(|k, _| k.0 != buf.0);
        Ok(())
    }

    fn size_of(&self, buf: Buf) -> Result<usize> {
        Ok(self.entry(buf)?.size)
    }

    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        // where this upload was read first the last time, else the first device
        let d = self.affinity.get(&(dst.buf.0, dst.off)).copied().unwrap_or(0);
        let was_param = self.entry(dst.buf)?.param;
        self.taint = None;
        let v = self.wr(d, dst, data.len())?;
        // an upload is not an op: the buffer stays a parameter buffer
        self.entry_mut(dst.buf)?.param = was_param;
        self.nv[d].upload_staged(v, data)?;
        self.note_upload(dst, data.len(), d);
        Ok(())
    }

    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()> {
        for (s, t, d) in self.sources(src, out.len())? {
            let i = self.entry(src.buf)?.inner[d];
            match i {
                Some(i) => self.nv[d].download(i.at(s), &mut out[s - src.off..t - src.off])?,
                // never touched on any device: still the zeros it was allocated with
                None => out[s - src.off..t - src.off].fill(0),
            }
        }
        Ok(())
    }

    fn copy(&mut self, src: View, dst: View, bytes: usize) -> Result<()> {
        for (s, t, d) in self.sources(src, bytes)? {
            let from = self.rd(d, View { buf: src.buf, off: s }, t - s)?;
            let to = self.wr(d, View { buf: dst.buf, off: dst.off + (s - src.off) }, t - s)?;
            self.nv[d].copy(from, to, t - s)?;
        }
        Ok(())
    }

    fn zero(&mut self, dst: View, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // on every device that has the buffer; elsewhere it is born zeroed
        for d in 0..2 {
            if self.entry(dst.buf)?.inner[d].is_some() {
                let v = self.wr(d, dst, bytes)?;
                self.nv[d].zero(v, bytes)?;
            }
        }
        self.entry_mut(dst.buf)?.valid.set(dst.off, dst.off + bytes, BOTH);
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        self.drain()
    }

    /// The tighter device: the model sizes itself as if for one card, which
    /// holds at most everything but the other card's share of the weights.
    fn mem_info(&self) -> Result<(usize, usize)> {
        let (a, b) = (self.nv[0].mem_info()?, self.nv[1].mem_info()?);
        Ok((a.0.min(b.0), a.1.min(b.1)))
    }

    // ----------------------------------------------------------- weights

    fn reserve_weights(&mut self, bytes: usize) -> Result<()> {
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

    fn place_hint(&mut self, part: usize, parts: usize) -> Result<()> {
        self.place = ((part as f32) >= self.opts.split * parts as f32) as usize;
        Ok(())
    }

    fn replicas(&self) -> usize {
        1 + self.opts.replicate as usize
    }

    fn on_replica(&mut self, r: Option<usize>) -> Result<()> {
        if r.is_some_and(|r| r >= self.replicas()) {
            return Err(Error::Shape(format!("nv2: no replica {:?}", r)));
        }
        self.hint = r;
        Ok(())
    }

    fn fetch(&mut self, v: View, bytes: usize) -> Result<()> {
        match self.hint {
            Some(d) if bytes > 0 => self.rd(d, v, bytes).map(|_| ()),
            _ => Ok(()),
        }
    }

    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        let d = self.place;
        if self.opts.replicate {
            let a = self.nv[0].load_ptq1_0(data, rows, cols)?;
            let b = self.nv[1].load_ptq1_0(data, rows, cols)?;
            return Ok(PtqMat { buf: self.register_twin(d, [a.buf, b.buf])?, rows, cols });
        }
        let m = self.nv[d].load_ptq1_0(data, rows, cols)?;
        Ok(PtqMat { buf: self.register_weights(d, m.buf)?, rows, cols })
    }

    fn load_q6k(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<Q6Mat> {
        let d = self.place;
        let m = self.nv[d].load_q6k(data, rows, cols)?;
        Ok(Q6Mat { buf: self.register_weights(d, m.buf)?, rows, cols })
    }

    // ------------------------------------------------------------ linear

    fn linear_ptq1_0(&mut self, w: &PtqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        let (d, wi) = self.mat(w)?;
        let x = self.rd(d, x, n_tok * w.cols * 4)?;
        let y = self.wr(d, y, n_tok * w.rows * 4)?;
        self.cur = d;
        self.nv[d].linear_ptq1_0(&wi, x, y, n_tok)
    }

    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize) -> Result<()> {
        let (d, wi) = self.mat(w)?;
        let x = self.rd(d, x, n_tok * w.cols * 4)?;
        let outs = outs.iter().map(|&(r, y)| Ok((r, self.wr(d, y, n_tok * r * 4)?))).collect::<Result<Vec<_>>>()?;
        self.cur = d;
        self.nv[d].linear_ptq1_0_split(&wi, x, &outs, n_tok)
    }

    fn linear_ptq1_0_add(&mut self, w: &PtqMat, x: View, res: View, y: View, n_tok: usize) -> Result<()> {
        let (d, wi) = self.mat(w)?;
        let x = self.rd(d, x, n_tok * w.cols * 4)?;
        let res = self.rd(d, res, n_tok * w.rows * 4)?;
        let y = self.wr(d, y, n_tok * w.rows * 4)?;
        self.cur = d;
        self.nv[d].linear_ptq1_0_add(&wi, x, res, y, n_tok)
    }

    fn linear_q6k(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        self.linear_q6k_impl(w, x, outs, n_tok, add)
    }

    fn linear_dense(&mut self, w: View, dtype: DType, rows: usize, cols: usize, x: View, y: View, n_tok: usize) -> Result<()> {
        let d = self.pick(x)?;
        let w = self.rd(d, w, rows * cols * dtype.size())?;
        let x = self.rd(d, x, n_tok * cols * 4)?;
        let y = self.wr(d, y, n_tok * rows * 4)?;
        self.cur = d;
        self.nv[d].linear_dense(w, dtype, rows, cols, x, y, n_tok)
    }

    fn embed_ptq1_0(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()> {
        self.embed_impl(table, cols, ids, y)
    }

    // ------------------------------------------------------------- glue

    fn hadamard(&mut self, x: View, y: View, n_tok: usize, width: usize, block: usize, signs: Option<View>, sign_after: bool) -> Result<()> {
        let d = self.pick(x)?;
        let signs = self.rd_opt(d, signs, width * 4)?;
        let x = self.rd(d, x, n_tok * width * 4)?;
        let y = self.wr(d, y, n_tok * width * 4)?;
        self.cur = d;
        self.nv[d].hadamard(x, y, n_tok, width, block, signs, sign_after)
    }

    fn norm(&mut self, kind: NormKind, x: View, x_stride: usize, y: View, n_groups: usize, dim: usize, weight: Option<View>, eps: f32) -> Result<()> {
        let d = self.pick(x)?;
        let weight = self.rd_opt(d, weight, dim * 4)?;
        let x = self.rd(d, x, (n_groups.saturating_sub(1) * x_stride + dim) * 4)?;
        let y = self.wr(d, y, n_groups * dim * 4)?;
        self.cur = d;
        self.nv[d].norm(kind, x, x_stride, y, n_groups, dim, weight, eps)
    }

    fn add(&mut self, a: View, b: View, y: View, n: usize) -> Result<()> {
        let d = self.pick(a)?;
        let a = self.rd(d, a, n * 4)?;
        let b = self.rd(d, b, n * 4)?;
        let y = self.wr(d, y, n * 4)?;
        self.cur = d;
        self.nv[d].add(a, b, y, n)
    }

    fn silu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()> {
        let d = self.pick(x)?;
        let gate = self.rd(d, gate, n * 4)?;
        let x = self.rd(d, x, n * 4)?;
        let y = self.wr(d, y, n * 4)?;
        self.cur = d;
        self.nv[d].silu_mul(gate, x, y, n)
    }

    fn sigmoid_mul(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_groups: usize, dim: usize) -> Result<()> {
        let d = self.pick(x)?;
        let gate = self.rd(d, gate, (n_groups.saturating_sub(1) * gate_stride + dim) * 4)?;
        let x = self.rd(d, x, n_groups * dim * 4)?;
        let y = self.wr(d, y, n_groups * dim * 4)?;
        self.cur = d;
        self.nv[d].sigmoid_mul(gate, gate_stride, x, y, n_groups, dim)
    }

    fn rope(&mut self, x: View, cs: View, n_tok: usize, n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        let d = self.pick(x)?;
        let cs = self.rd(d, cs, n_tok * n_rot * 4)?;
        let x = self.rw(d, x, n_tok * n_head * hd * 4)?;
        self.cur = d;
        self.nv[d].rope(x, cs, n_tok, n_head, hd, n_rot)
    }

    fn store_f16(&mut self, x: View, dst: View, n: usize) -> Result<()> {
        let d = self.pick(x)?;
        let x = self.rd(d, x, n * 4)?;
        let dst = self.wr(d, dst, n * 2)?;
        self.cur = d;
        self.nv[d].store_f16(x, dst, n)
    }

    fn regroup_heads(&mut self, x: View, y: View, n_tok: usize, hd: usize, nk: usize, rep: usize) -> Result<()> {
        let d = self.pick(x)?;
        let n = n_tok * hd * nk * rep * 4;
        let x = self.rd(d, x, n)?;
        let y = self.wr(d, y, n)?;
        self.cur = d;
        self.nv[d].regroup_heads(x, y, n_tok, hd, nk, rep)
    }

    // ------------------------------------------- attention, gated delta net

    fn attention(&mut self, a: &AttnArgs) -> Result<()> {
        let (d, a) = self.attn_args(a)?;
        self.nv[d].attention(&a)
    }

    fn attention_pair(&mut self, a: &AttnArgs) -> Result<()> {
        let (d, a) = self.attn_args(a)?;
        self.nv[d].attention_pair(&a)
    }

    fn conv_silu(&mut self, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize) -> Result<()> {
        self.conv_silu_spec(None, x, state, kernel, y, n_tok, ch, ks, n_tok)
    }

    fn conv_silu_spec(&mut self, pre: Option<View>, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize, n_keep: usize) -> Result<()> {
        self.conv_silu_spec_impl(pre, x, state, kernel, y, n_tok, ch, ks, n_keep)
    }

    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()> {
        let d = self.pick(a.qkv)?;
        let g = self.gdn_args(d, a, a.n_tok, a.hv, a.n_tok)?;
        self.nv[d].gdn_delta(&g)
    }

    fn gdn_delta_spec(&mut self, a: &GdnSpecArgs) -> Result<()> {
        self.gdn_delta_spec_impl(a)
    }

    // ---------------------------------------------- fused ops, sampling

    fn norm_hadamard(&mut self, x: View, y_norm: Option<View>, y: View, n_tok: usize, width: usize, weight: Option<View>, eps: f32, block: usize, signs: Option<View>) -> Result<()> {
        self.norm_hadamard_impl(x, y_norm, y, n_tok, width, weight, eps, block, signs)
    }

    fn gated_fold(&mut self, x: View, gate: Option<View>, y: View, n_tok: usize, width: usize, block: usize, signs: Option<View>, head_norm: Option<(View, usize, f32)>, regroup: Option<(usize, usize, usize)>) -> Result<()> {
        self.gated_fold_impl(x, gate, y, n_tok, width, block, signs, head_norm, regroup)
    }

    fn top_candidates(&mut self, x: View, n: usize, k: usize) -> Result<Vec<(u32, f32)>> {
        let d = self.pick(x)?;
        let x = self.rd(d, x, n * 4)?;
        self.cur = d;
        self.nv[d].top_candidates(x, n, k)
    }

    fn argmax(&mut self, x: View, n: usize) -> Result<u32> {
        let d = self.pick(x)?;
        let x = self.rd(d, x, n * 4)?;
        self.cur = d;
        self.nv[d].argmax(x, n)
    }
}
