//! One layer visit for all rows of a pass (spec 5.3), as device ops:
//!
//! ```text
//! mix + attention norms (looped: mix, then the q/k/v controllers in one call)  1 (2)
//! q, k, v, gate, rel projections + sink and dynamic-tap projections            1
//! conv / clips / RMS / tau / K-V append                                        1
//! attention with relative bias, sink and gate                                   1
//! attn_output                                                                  1
//! post-conv + residual                                                         1
//! mix + ffn norm (looped: mix, then the ffn controller)                         1 (2)
//! router, gate/up experts with situ, down experts                               3
//! weighted sum + post-conv + residual                                          1
//! ```
//!
//! 11 ops per visit, 13 on looped passes (plus the message mix).

use decodrs_gpu::ink::{ConvIn, InkAttn, InkAttnPrep, InkControl, InkConv, InkDense, InkMix, InkRouter, InklingOps};
use decodrs_gpu::{QLinear, View};

use super::arena::fresh;
use super::layout::{CONV_ATTN, CONV_FFN, CONV_K, CONV_V};
use super::memory::dev;
use super::pass::Pass;
use super::weights::{Dense, DevLoop};

/// eps of the un-weighted norms inside `mix` and `control`.
pub const MIX_EPS: f32 = 1e-6;

fn dense(d: &Dense, x: View, y: View) -> InkDense {
    InkDense { w: d.buf.into(), dtype: d.dtype, rows: d.rows, cols: d.cols, x, y }
}

impl<B: InklingOps> Pass<'_, B> {
    /// Plane `j` of a query-major `[n_q][R][n_embd]` buffer.
    pub fn plane(&self, v: View, j: usize) -> View {
        v.add_f32(j * self.n * self.hp.n_embd)
    }

    /// States of a mix: the blocks newest first, then `cur` (upstream's order).
    pub fn states(blocks: &[View], cur: View) -> Vec<View> {
        blocks.iter().rev().copied().chain([cur]).collect()
    }

    pub fn mix(&mut self, states: &[View], query: View, n_q: usize, out: View, post: Option<&[View]>) -> Result<(), String> {
        let (n, ne, eps) = (self.n, self.hp.n_embd, self.hp.f_norm_rms_eps);
        self.be.ink_mix(&InkMix { n_rows: n, n: ne, states, query, n_q, out, eps: MIX_EPS, post, post_eps: eps }).map_err(dev)
    }

    /// Controller `j` of `lp` on `cur` and `msg`, into `out`, then the weighted norm `post`.
    fn ctrl(&self, cur: View, msg: View, lp: &DevLoop, j: usize, out: View, post: View) -> InkControl {
        let (ne, c) = (self.hp.n_embd, &lp.ctrl[j]);
        InkControl {
            n_rows: self.n,
            n: ne,
            rank: self.hp.gate_rank,
            cur,
            cur_stride: ne,
            msg,
            msg_stride: ne,
            down: c.down.into(),
            gain: c.gain.into(),
            forget: c.forget.into(),
            out,
            eps: MIX_EPS,
            post: Some(post),
            post_eps: self.hp.f_norm_rms_eps,
        }
    }

    /// The normed q, k and v inputs of layer `il`.
    fn attn_inputs(&mut self, il: usize, cur: View, blocks: &[View], msg: Option<&DevLoop>) -> Result<[View; 3], String> {
        let w = self.w;
        let lw = &w.layers[il];
        let norms: Vec<View> = lw.attn_norm.iter().map(|&b| b.into()).collect();
        let norm_of = |j: usize| norms[if lw.swa { 0 } else { j }];
        let (att_in, mixed) = (self.a.att_in, self.a.mixed);
        let Some((query, n_q)) = lw.attn_res_query else {
            if msg.is_some() {
                return Err("inkling batch: a looped layer without depth queries".into());
            }
            let (ne, eps) = (self.hp.n_embd, self.hp.f_norm_rms_eps);
            for (j, &w) in norms.iter().enumerate() {
                self.be.norm(decodrs_gpu::NormKind::Rms, cur, ne, self.plane(att_in, j), self.n, ne, Some(w), eps).map_err(dev)?;
            }
            return Ok([0, 1, 2].map(|j| self.plane(att_in, if lw.swa { 0 } else { j })));
        };
        let states = Self::states(blocks, cur);
        match msg {
            None => {
                self.mix(&states, query.into(), n_q, att_in, Some(&norms))?;
                self.tick("mix + attn norms")?;
                Ok([0, 1, 2].map(|j| self.plane(att_in, if lw.swa { 0 } else { j })))
            }
            Some(lp) => {
                self.mix(&states, query.into(), n_q, mixed, None)?;
                self.tick("mix (attn, looped)")?;
                // the q, k and v controllers in one call
                let ctrls = [0, 1, 2].map(|j| self.ctrl(self.plane(mixed, if lw.swa { 0 } else { j }), self.plane(self.a.msg, j), lp, j, self.plane(att_in, j), norm_of(j)));
                self.be.ink_control(&ctrls).map_err(dev)?;
                self.tick("control x3 + norms")?;
                Ok([0, 1, 2].map(|j| self.plane(att_in, j)))
            }
        }
    }

    /// Attention block of layer `il` in cache slot `slot`: leaves the
    /// projected output in `a.proj`.
    fn attention(&mut self, il: usize, slot: usize, inp: [View; 3]) -> Result<(), String> {
        let (hp, w, a, t, n) = (self.hp, self.w, self.a, self.t, self.n);
        let lw = &w.layers[il];
        let ops = [(lw.wq, inp[0], a.q), (lw.wk, inp[1], a.k), (lw.wv, inp[2], a.v), (lw.wgate, inp[0], a.gate), (lw.wrel, inp[0], a.r)];
        let ops: Vec<QLinear> = ops.iter().map(|&(w, x, y)| QLinear { w, x, y }).collect();
        let mut small = vec![dense(&lw.sink, inp[0], a.sink)];
        if let (Some(kd), Some(vd)) = (&lw.k_dyn, &lw.v_dyn) {
            small.extend([dense(kd, inp[1], a.k_dyn), dense(vd, inp[2], a.v_dyn)]);
        }
        self.be.ink_linear_q_many_small(&ops, &small, n).map_err(dev)?;
        self.tick("q8 q,k,v,gate,rel + small")?;
        let rows = &t.rows;
        let kv = t.kv(self.lay, self.pool, slot);
        let full = lw.k_dyn.is_some();
        let prep = InkAttnPrep {
            rows,
            q: a.q,
            r: a.r,
            k: a.k,
            v: a.v,
            k_dyn: full.then_some(a.k_dyn),
            v_dyn: full.then_some(a.v_dyn),
            q_scale: lw.q_clip.into(),
            r_scale: lw.rel_clip.into(),
            k_taps: lw.k_conv.into(),
            v_taps: lw.v_conv.into(),
            k_state: t.conv(self.lay, self.pool, slot, CONV_K),
            v_state: t.conv(self.lay, self.pool, slot, CONV_V),
            kv,
            tau: (!lw.swa).then_some((hp.n_log_scale_floor, hp.f_log_scale_alpha)),
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            hd: hp.head_dim,
            n_rel: hp.n_relative,
            n_conv: hp.n_conv,
            qk_clip: hp.f_qk_clip,
            rel_clip: hp.f_relative_clip,
            eps: hp.f_norm_rms_eps,
        };
        self.be.ink_attn_prep(&prep).map_err(dev)?;
        self.tick("attn prep")?;
        self.emit(slot, "attn_norm", inp[0], hp.n_embd)?;
        self.emit(slot, "Qcur", a.q, hp.n_embd_attn())?;
        self.emit(slot, "Rcur", a.r, hp.n_head * hp.n_relative)?;
        let att = InkAttn {
            rows,
            q: a.q,
            r: a.r,
            sink: a.sink,
            rel_bias: lw.rel_bias.into(),
            extent: lw.extent,
            window: if lw.swa { hp.n_swa } else { 0 },
            kv,
            gate: Some(a.gate),
            out: a.o,
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            hd: hp.head_dim,
            n_rel: hp.n_relative,
            scale: 1.0 / (hp.head_dim as f32).sqrt(),
            shared_keys: if lw.swa { 0 } else { t.shared_keys },
        };
        self.be.ink_attention(&att).map_err(dev)?;
        self.tick(if lw.swa { "attention (sliding)" } else { "attention (full)" })?;
        self.be.linear_q(&lw.wo, a.o, a.proj, n).map_err(dev)?;
        self.tick("q8 attn_output")
    }

    /// One layer visit. `in_use`: streams that must survive (blocks, cur,
    /// prelude, bank); returns the new current stream.
    pub fn layer(&mut self, il: usize, slot: usize, cur: View, blocks: &mut Vec<View>, msg: Option<&DevLoop>, in_use: &[View]) -> Result<View, String> {
        let (hp, a, n, w, t, lay, pool) = (self.hp, self.a, self.n, self.w, self.t, self.lay, self.pool);
        let inp = self.attn_inputs(il, cur, blocks, msg)?;
        self.attention(il, slot, inp)?;
        let lw = &w.layers[il];
        let (new_cur, res) = if il.is_multiple_of(hp.attn_res_block) {
            blocks.push(cur);
            let used: Vec<View> = in_use.iter().chain(blocks.iter()).copied().collect();
            (fresh(&a.streams, &used)?, None)
        } else {
            (cur, Some(cur))
        };
        let rows = &t.rows;
        let conv = |x, taps: View, part, res, y| InkConv { rows, x, taps, state: t.conv(lay, pool, slot, part), res, y, channels: hp.n_embd, n_conv: hp.n_conv };
        self.be.ink_conv(&conv(ConvIn::Plain(a.proj), lw.attn_post_conv.into(), CONV_ATTN, res, new_cur)).map_err(dev)?;
        self.tick("conv + residual (attn)")?;
        let cur = new_cur;
        self.emit(slot, "ffn_inp", cur, hp.n_embd)?;

        let states = Self::states(blocks, cur);
        let ffn_norm: View = lw.ffn_norm.into();
        match msg {
            None => {
                self.mix(&states, lw.ffn_res_query.into(), 1, a.h, Some(&[ffn_norm]))?;
                self.tick("mix + ffn norm")?;
            }
            Some(lp) => {
                self.mix(&states, lw.ffn_res_query.into(), 1, a.h2, None)?;
                self.tick("mix (ffn, looped)")?;
                let c = self.ctrl(a.h2, self.plane(a.msg, 3), lp, 3, a.h, ffn_norm);
                self.be.ink_control(&[c]).map_err(dev)?;
                self.tick("control + norm")?;
            }
        }
        let k = hp.n_expert_used;
        let route = InkRouter { n_rows: n, x: a.h, w: lw.router.into(), bias: lw.probs_b.map(|b| b.into()), cols: hp.n_embd, n_exp: hp.n_expert, k, scale: if hp.expert_weights_scale != 0.0 { hp.expert_weights_scale } else { 1.0 }, ids: a.ids, wts: a.wts };
        self.be.ink_router(&route).map_err(dev)?;
        self.tick("router")?;
        if self.trace.is_some() {
            let ids = self.be.download_f32(a.ids, n * k).map_err(dev)?;
            let ids: Vec<f32> = ids.iter().map(|x| x.to_bits() as f32).collect();
            self.trace.as_mut().expect("trace")(slot, "ffn_moe_topk", &ids);
            self.emit(slot, "ffn_moe_weights_scaled", a.wts, k)?;
        }
        self.be.ink_experts_situ(&lw.gate_up, a.h, a.ids, k, a.act, n, hp.situ_beta, hp.situ_linear_beta).map_err(dev)?;
        self.tick("experts gate_up + situ")?;
        self.be.linear_q_experts(&lw.down, a.act, true, a.ids, k, a.dn, n).map_err(dev)?;
        self.tick("experts down")?;
        let x = ConvIn::Weighted { src: a.dn, w: a.wts, k };
        self.be.ink_conv(&conv(x, lw.ffn_post_conv.into(), CONV_FFN, Some(cur), cur)).map_err(dev)?;
        self.tick("moe sum + conv + residual")?;
        Ok(cur)
    }
}
