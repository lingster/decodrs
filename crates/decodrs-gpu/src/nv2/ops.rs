//! [`Backend`] for [`Nv2Backend`]: memory, weights and the primitive ops.
//! Every op is the single-device op on the device [`route`](super::route)
//! picks, after its inputs were made current there.

use super::valid::BOTH;
use super::Nv2Backend;
use crate::{AttnArgs, Backend, Buf, DType, GdnArgs, GdnSpecArgs, NormKind, PtqMat, Q6Mat, Result, View};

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
        // a one-device buffer (weights, placed pools) on its device; else where
        // this upload was read first the last time, else the first device
        let home = self.entry(dst.buf)?.home;
        let d = home.unwrap_or_else(|| self.affinity.get(&(dst.buf.0, dst.off)).copied().unwrap_or(0));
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
        self.copy_impl(src, dst, bytes)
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
        // a buffer living on one device (weights, placed pools) stays there
        let on = self.entry(dst.buf)?.home.map_or(BOTH, |h| 1 << h);
        self.entry_mut(dst.buf)?.valid.set(dst.off, dst.off + bytes, on);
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
        self.reserve_impl(bytes)
    }

    fn place_hint(&mut self, part: usize, parts: usize) -> Result<()> {
        self.place = ((part as f32) >= self.opts.split * parts as f32) as usize;
        Ok(())
    }

    fn replicas(&self) -> usize {
        1 + self.opts.replicate as usize
    }

    fn on_replica(&mut self, r: Option<usize>) -> Result<()> {
        self.on_replica_impl(r)
    }

    fn fetch(&mut self, v: View, bytes: usize) -> Result<()> {
        self.fetch_impl(v, bytes)
    }

    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        self.load_ptq_impl(data, rows, cols)
    }

    fn set_verify_uploads(&mut self, on: bool) {
        self.nv.iter_mut().for_each(|n| n.set_verify_uploads(on));
    }
    fn set_upload_label(&mut self, label: &str) {
        self.nv.iter_mut().for_each(|n| n.set_upload_label(label));
    }
    fn verify_resident(&mut self) -> Result<(usize, Vec<String>)> {
        let (mut bytes, mut bad) = (0, Vec::new());
        for n in self.nv.iter_mut() {
            let (b, v) = n.verify_resident()?;
            bytes += b;
            bad.extend(v);
        }
        Ok((bytes, bad))
    }
    fn load_qmat(&mut self, fmt: crate::qmat::QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<crate::QMat> {
        self.load_qmat_impl(fmt, data, rows, cols, n_mat, scale)
    }
    fn pack_qmat_mat(&self, fmt: crate::qmat::QFmt, raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        crate::qmat::to_device(fmt, raw, rows, cols, 1)
    }
    fn linear_q(&mut self, w: &crate::QMat, x: View, y: View, n_rows: usize) -> Result<()> {
        self.linear_q_impl(w, x, y, n_rows)
    }
    fn linear_q_many(&mut self, ops: &[crate::QLinear], n_rows: usize) -> Result<()> {
        self.linear_q_many_impl(ops, n_rows)
    }
    fn linear_q_experts(&mut self, w: &crate::QMat, x: View, x_per_slot: bool, ids: View, k: usize, y: View, n_rows: usize) -> Result<()> {
        self.linear_q_experts_impl(w, x, x_per_slot, ids, k, y, n_rows)
    }
    fn embed_q(&mut self, w: &crate::QMat, ids: &[u32], y: View) -> Result<()> {
        self.embed_q_impl(w, ids, y)
    }
    fn linear_q_experts_glu(&mut self, w: &crate::QMat, x: View, ids: View, k: usize, act: View, n_rows: usize) -> Result<()> {
        self.linear_q_experts_glu_impl(w, x, ids, k, act, n_rows)
    }
    fn linear_q_glu(&mut self, w: &crate::QMat, x: View, act: View, n_rows: usize) -> Result<()> {
        self.linear_q_glu_impl(w, x, act, n_rows)
    }
    fn linear_q_glu_down(&mut self, gate: &crate::QMat, up: &crate::QMat, down: &crate::QMat, x: View, gu: View, y: View, n_rows: usize) -> Result<()> {
        self.linear_q_glu_down_impl(gate, up, down, x, gu, y, n_rows)
    }

    fn linear_q_moe(&mut self, m: &crate::QMoe) -> Result<()> {
        self.linear_q_moe_impl(m)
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

    fn attn_prep(&mut self, a: &crate::AttnPrep) -> Result<()> {
        self.attn_prep_impl(a)
    }

    fn sigmoid_fold(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_tok: usize, n_head: usize, hd: usize, block: usize, signs: Option<View>) -> Result<()> {
        self.sigmoid_fold_impl(gate, gate_stride, x, y, n_tok, n_head, hd, block, signs)
    }

    fn gdn_in(&mut self, a: &crate::GdnIn) -> Result<()> {
        self.gdn_in_impl(a)
    }

    fn linear_gated_fold(&mut self, w: &PtqMat, x: View, gate: View, up: View, y: View, n_tok: usize, block: usize, signs: Option<View>) -> Result<()> {
        self.linear_gated_fold_impl(w, x, gate, up, y, n_tok, block, signs)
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

    fn top_candidates_rows(&mut self, x: View, n: usize, k: usize, n_rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        let d = self.pick(x)?;
        let x = self.rd(d, x, n * n_rows * 4)?;
        self.cur = d;
        self.nv[d].top_candidates_rows(x, n, k, n_rows)
    }

    fn argmax(&mut self, x: View, n: usize) -> Result<u32> {
        let d = self.pick(x)?;
        let x = self.rd(d, x, n * 4)?;
        self.cur = d;
        self.nv[d].argmax(x, n)
    }

    fn set_replay_paused(&mut self, paused: bool) -> Result<()> {
        for nv in self.nv.iter_mut() {
            nv.set_pass_replay_paused(paused)?;
        }
        Ok(())
    }

    fn nemo_hc_read_norm(&mut self, streams: View, hc_w: View, norm_w: View, out: View, n_tok: usize, n_embd: usize, n_streams: usize, eps: f32) -> Result<()> {
        let d = self.hint.unwrap_or(self.place);
        let streams = self.rd(d, streams, n_tok * n_streams * n_embd * 4)?;
        let hc_w = self.rd(d, hc_w, n_streams * 4)?;
        let norm_w = self.rd(d, norm_w, n_embd * 4)?;
        let out = self.wr(d, out, n_tok * n_embd * 4)?;
        self.cur = d;
        self.nv[d].nemo_hc_read_norm(streams, hc_w, norm_w, out, n_tok, n_embd, n_streams, eps)
    }

    fn nemo_hc_read_norm_dual(&mut self, streams: View, hc_w1: View, norm_w1: View, out1: View, hc_w2: View, norm_w2: View, out2: View, n_tok: usize, n_embd: usize, n_streams: usize, eps: f32) -> Result<()> {
        let d = self.hint.unwrap_or(self.place);
        let streams = self.rd(d, streams, n_tok * n_streams * n_embd * 4)?;
        let hc_w1 = self.rd(d, hc_w1, n_streams * 4)?;
        let norm_w1 = self.rd(d, norm_w1, n_embd * 4)?;
        let out1 = self.wr(d, out1, n_tok * n_embd * 4)?;
        let hc_w2 = self.rd(d, hc_w2, n_streams * 4)?;
        let norm_w2 = self.rd(d, norm_w2, n_embd * 4)?;
        let out2 = self.wr(d, out2, n_tok * n_embd * 4)?;
        self.cur = d;
        self.nv[d].nemo_hc_read_norm_dual(streams, hc_w1, norm_w1, out1, hc_w2, norm_w2, out2, n_tok, n_embd, n_streams, eps)
    }

    fn nemo_hc_write(&mut self, streams: View, mix: View, write_w: View, u: View, n_tok: usize, n_embd: usize, n_streams: usize) -> Result<()> {
        let d = self.pick(u)?;
        let streams = self.rw(d, streams, n_tok * n_streams * n_embd * 4)?;
        let mix = self.rd(d, mix, n_streams * n_streams * 4)?;
        let write_w = self.rd(d, write_w, n_streams * 4)?;
        let u = self.rd(d, u, n_tok * n_embd * 4)?;
        self.cur = d;
        self.nv[d].nemo_hc_write(streams, mix, write_w, u, n_tok, n_embd, n_streams)
    }

    fn nemo_hc_write_add(&mut self, streams: View, mix: View, write_w: View, u: View, b: View, n_tok: usize, n_embd: usize, n_streams: usize) -> Result<()> {
        let d = self.pick(u)?;
        let streams = self.rw(d, streams, n_tok * n_streams * n_embd * 4)?;
        let mix = self.rd(d, mix, n_streams * n_streams * 4)?;
        let write_w = self.rd(d, write_w, n_streams * 4)?;
        let u = self.rw(d, u, n_tok * n_embd * 4)?;
        let b = self.rd(d, b, n_tok * n_embd * 4)?;
        self.cur = d;
        self.nv[d].nemo_hc_write_add(streams, mix, write_w, u, b, n_tok, n_embd, n_streams)
    }

    fn nemo_hc_write_read_norm(&mut self, streams: View, mix: View, write_w: View, u: View, hc_w: View, norm_w: View, out: View, n_tok: usize, n_embd: usize, n_streams: usize, eps: f32) -> Result<()> {
        let d = self.pick(u)?;
        let streams = self.rw(d, streams, n_tok * n_streams * n_embd * 4)?;
        let mix = self.rd(d, mix, n_streams * n_streams * 4)?;
        let write_w = self.rd(d, write_w, n_streams * 4)?;
        let u = self.rd(d, u, n_tok * n_embd * 4)?;
        let hc_w = self.rd(d, hc_w, n_streams * 4)?;
        let norm_w = self.rd(d, norm_w, n_embd * 4)?;
        let out = self.wr(d, out, n_tok * n_embd * 4)?;
        self.cur = d;
        self.nv[d].nemo_hc_write_read_norm(streams, mix, write_w, u, hc_w, norm_w, out, n_tok, n_embd, n_streams, eps)
    }

    fn nemo_layer_norm(&mut self, x: View, weight: View, bias: View, out: View, n_rows: usize, dim: usize, eps: f32) -> Result<()> {
        let d = self.pick(x)?;
        let x = self.rd(d, x, n_rows * dim * 4)?;
        let weight = self.rd(d, weight, dim * 4)?;
        let bias = self.rd(d, bias, dim * 4)?;
        let out = self.wr(d, out, n_rows * dim * 4)?;
        self.cur = d;
        self.nv[d].nemo_layer_norm(x, weight, bias, out, n_rows, dim, eps)
    }

    fn nemo_relu_clamp_sqr(&mut self, x: View, n: usize, cap: f32) -> Result<()> {
        let d = self.pick(x)?;
        let x = self.rw(d, x, n * 4)?;
        self.cur = d;
        self.nv[d].nemo_relu_clamp_sqr(x, n, cap)
    }

    fn nemo_linear_q_rcsqr_down(&mut self, w: &crate::QMat, x: View, y: View, n_rows: usize, cap: f32) -> Result<()> {
        let (d, wi) = self.qmat_on(w)?;
        let x = self.rw(d, x, n_rows * w.cols * 4)?;
        let y = self.wr(d, y, n_rows * w.rows * 4)?;
        self.cur = d;
        self.nv[d].nemo_linear_q_rcsqr_down(&wi, x, y, n_rows, cap)
    }

    fn nemo_experts_rcsqr_down(&mut self, w: &crate::QMat, x: View, ids: View, k: usize, y: View, n_rows: usize, cap: f32) -> Result<()> {
        let (d, wi) = self.qmat_on(w)?;
        let x = self.rw(d, x, n_rows * k * w.cols * 4)?;
        let ids = self.rd(d, ids, n_rows * k * 4)?;
        let y = self.wr(d, y, n_rows * k * w.rows * 4)?;
        self.cur = d;
        self.nv[d].nemo_experts_rcsqr_down(&wi, x, ids, k, y, n_rows, cap)
    }

    fn nemo_moe_route(&mut self, a: &crate::NemoMoeRouteArgs) -> Result<()> {
        let d = self.pick(a.logits)?;
        let logits = self.rd(d, a.logits, a.n_tok * a.n_exp * 4)?;
        let bias = self.rd_opt(d, a.bias, a.n_exp * 4)?;
        let ids = self.wr(d, a.ids, a.n_tok * a.k * 4)?;
        let wts = self.wr(d, a.wts, a.n_tok * a.k * 4)?;
        self.cur = d;
        self.nv[d].nemo_moe_route(&crate::NemoMoeRouteArgs { logits, bias, ids, wts, ..*a })
    }

    fn nemo_moe_combine(&mut self, exp_y: View, wts: View, out: View, n_tok: usize, k: usize, dim: usize) -> Result<()> {
        let d = self.pick(exp_y)?;
        let exp_y = self.rd(d, exp_y, n_tok * k * dim * 4)?;
        let wts = self.rd(d, wts, n_tok * k * 4)?;
        let out = self.wr(d, out, n_tok * dim * 4)?;
        self.cur = d;
        self.nv[d].nemo_moe_combine(exp_y, wts, out, n_tok, k, dim)
    }

    fn nemo_moe_combine_norm(&mut self, exp_y: View, wts: View, norm_w: View, out: View, n_tok: usize, k: usize, dim: usize, eps: f32) -> Result<()> {
        let d = self.pick(exp_y)?;
        let exp_y = self.rd(d, exp_y, n_tok * k * dim * 4)?;
        let wts = self.rd(d, wts, n_tok * k * 4)?;
        let norm_w = self.rd(d, norm_w, dim * 4)?;
        let out = self.wr(d, out, n_tok * dim * 4)?;
        self.cur = d;
        self.nv[d].nemo_moe_combine_norm(exp_y, wts, norm_w, out, n_tok, k, dim, eps)
    }

    fn nemo_gdp(&mut self, a: &crate::NemoGdpArgs) -> Result<()> {
        let d = self.pick(a.qkv)?;
        let ch = a.h * a.d * (1 + a.r) + a.h * a.v * a.r;
        let hv = a.h * a.v;
        let qkv = self.rd(d, a.qkv, a.n_tok * ch * 4)?;
        let gate = self.rd(d, a.gate, a.n_tok * hv * 4)?;
        let alpha = self.rd(d, a.alpha, a.n_tok * a.h * 4)?;
        let beta = self.rd(d, a.beta, a.n_tok * a.r * a.h * 4)?;
        let dt_bias = self.rd(d, a.dt_bias, a.h * 4)?;
        let a_ = self.rd(d, a.a, a.h * 4)?;
        let norm = self.rd(d, a.norm, hv * 4)?;
        let state = self.rw(d, a.state, a.h * a.v * a.d * 4)?;
        let out = self.wr(d, a.out, a.n_tok * hv * 4)?;
        self.cur = d;
        self.nv[d].nemo_gdp(&crate::NemoGdpArgs { qkv, gate, alpha, beta, dt_bias, a: a_, norm, state, out, ..*a })
    }

    fn nemo_idx_select(&mut self, a: &crate::NemoIdxSelectArgs) -> Result<()> {
        let d = self.pick(a.q_idx)?;
        let q_idx = self.rd(d, a.q_idx, a.n_tok * a.idx_h * a.idx_d * 4)?;
        let k_cache = self.rd(d, a.k_cache, a.n_kv * a.idx_d * 4)?;
        let w_idx = self.rd(d, a.w_idx, a.n_tok * a.idx_h * 4)?;
        let sel = self.wr(d, a.sel, a.n_tok * a.top_k * 4)?;
        self.cur = d;
        self.nv[d].nemo_idx_select(&crate::NemoIdxSelectArgs { q_idx, k_cache, w_idx, sel, ..*a })
    }

    fn nemo_mqa_sparse(&mut self, a: &crate::NemoSparseAttnArgs) -> Result<()> {
        let d = self.pick(a.q)?;
        let q = self.rd(d, a.q, a.n_tok * a.n_head * a.hd * 4)?;
        let k_cache = self.rd(d, a.k_cache, a.n_kv * a.hd * 2)?;
        let v_cache = self.rd(d, a.v_cache, a.n_kv * a.hd * 2)?;
        let sel = self.rd(d, a.sel, a.n_tok * a.top_k * 4)?;
        let out = self.wr(d, a.out, a.n_tok * a.n_head * a.hd * 4)?;
        self.cur = d;
        self.nv[d].nemo_mqa_sparse(&crate::NemoSparseAttnArgs { q, k_cache, v_cache, sel, out, ..*a })
    }
}
