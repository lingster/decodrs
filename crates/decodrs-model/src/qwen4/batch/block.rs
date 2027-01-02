//! One block's mixer and FFN on the rows of a pass: the n-gram block, the
//! gated delta net, attention with the indexer, the MoE.

use decodrs_gpu::q4::{InkDense, Q4Add, Q4Attn, Q4AttnPrep, Q4Gdn, Q4IdxPrep, Q4Out, Q4Ple, Q4Router, Q4Select, Qwen4Ops};
use decodrs_gpu::{QLinear, QMoe, View};

use super::layout::BlockPlace;
use super::memory::dev;
use super::pass::Pass;
use super::weights::{Dense, DevAttn, DevGdn, DevMoe, DevPle, Glu, Proj};

fn small(d: &Dense, x: View, y: View) -> InkDense {
    InkDense { w: d.buf.into(), dtype: d.dtype, rows: d.rows, cols: d.cols, x, y }
}

impl<B: Qwen4Ops> Pass<'_, B> {
    /// The n-gram block on the streams (spec 5.2).
    pub fn ple(&mut self, p: &DevPle, add: Option<Q4Add>) -> Result<(), String> {
        let (hp, a, n) = (self.hp, self.a, self.n);
        let ple = hp.ple.as_ref().expect("n-gram weights without parameters");
        let (part, u, off) = self.lay.ple_at.expect("n-gram state placed");
        // During speculative verify, write ple_key and ple_value directly into the rollback
        // buffers to avoid device copies and keep CUDA-graph pass replay unbroken.
        let (ple_key, ple_value) = match self.rollback.as_ref() {
            Some(rb) => (rb.ple_key.into(), rb.ple_value.into()),
            None => (a.ple_key, a.ple_value),
        };
        let value = small(&p.value, a.emb, ple_value);
        match &p.key {
            Proj::Q(k) => self.be.q4_linear_q_many_small(&[QLinear { w: *k, x: a.emb, y: ple_key }], &[value], n),
            Proj::D(k) => self.be.q4_linear_small(&[small(k, a.emb, ple_key), value], n),
        }
        .map_err(dev)?;
        self.tick("ple: projections")?;
        let hist = self.t.state(self.lay, self.pool, part, (u, off));
        let op = Q4Ple {
            rows: &self.t.rows,
            key_raw: ple_key,
            value: ple_value,
            res: a.res,
            add,
            norm_key: p.norm_key.into(),
            norm_query: p.norm_query.into(),
            norm_conv: p.norm_conv.into(),
            taps: p.taps.into(),
            hist,
            n: hp.n_embd,
            hc: hp.hc,
            n_conv: ple.conv_kernel,
            dil: ple.ngram_size,
            eps: hp.eps,
        };
        if let Some(rb) = self.rollback.as_mut() {
            rb.record_ple_state(self.be, &op, hp)?;
        }
        self.be.q4_ple(&op).map_err(dev)?;
        self.tick("ple")
    }

    /// A GDN block: `a.cur` -> `a.out`.
    pub fn gdn(&mut self, il: usize, g: &DevGdn) -> Result<(), String> {
        let (hp, a, n) = (self.hp, self.a, self.n);
        let BlockPlace::Gdn { part, s_at, conv_at } = self.lay.blocks[il] else { unreachable!("block {il} is recurrent") };
        // During speculative verify, project directly into the per-layer rollback buffers:
        // zero extra copies and zero CUDA-graph splits across all 30 GDN layers.
        let (qkv, alpha, beta, z) = match self.rollback.as_ref() {
            Some(rb) => {
                let idx = rb.gdn_block_to_idx[il].expect("gdn block index");
                (rb.gdn_qkv[idx].into(), rb.gdn_alpha[idx].into(), rb.gdn_beta[idx].into(), rb.gdn_z[idx].into())
            }
            None => (a.qkv, a.alpha, a.beta, a.z),
        };
        let q = [QLinear { w: g.qkv, x: a.cur, y: qkv }, QLinear { w: g.gate, x: a.cur, y: z }];
        self.be.q4_linear_q_many_small(&q, &[small(&g.alpha, a.cur, alpha), small(&g.beta, a.cur, beta)], n).map_err(dev)?;
        self.tick("gdn: projections")?;
        let op = Q4Gdn {
            rows: &self.t.rows,
            qkv,
            alpha,
            beta,
            z,
            taps: g.taps.into(),
            dt_bias: g.dt_bias.into(),
            a: g.a.into(),
            norm: g.norm.into(),
            conv: self.t.state(self.lay, self.pool, part, conv_at),
            state: self.t.state(self.lay, self.pool, part, s_at),
            out: a.o,
            hk: hp.gdn_k_heads(),
            hv: hp.gdn_v_heads(),
            d: hp.gdn_head_dim(),
            n_conv: hp.ssm_d_conv,
            l2_eps: hp.eps,
            eps: hp.eps,
        };
        self.be.q4_gdn(&op).map_err(dev)?;
        self.tick("gdn")?;
        self.be.linear_q(&g.out, a.o, a.out, n).map_err(dev)?;
        self.tick("gdn: ssm_out")
    }

    /// An attention block: `a.cur` -> `a.out`.
    pub fn attn(&mut self, il: usize, w: &DevAttn) -> Result<(), String> {
        let (hp, a, n, lay) = (self.hp, self.a, self.n, self.lay);
        let part = lay.part_of(il);
        let q = [QLinear { w: w.wq, x: a.cur, y: a.qg }, QLinear { w: w.wk, x: a.cur, y: a.k }, QLinear { w: w.wv, x: a.cur, y: a.v }];
        let sm: Vec<InkDense> = w.idx.iter().flat_map(|i| [small(&i.q_proj, a.cur, a.idx_qraw), small(&i.k_proj, a.cur, a.idx_raw)]).collect();
        self.be.q4_linear_q_many_small(&q, &sm, n).map_err(dev)?;
        self.tick("attn: projections")?;
        let ratio = hp.compress[il];
        let (ih, id) = (hp.idx_n_head, hp.idx_head_dim);
        let cache = self.t.pages(lay, self.pool, il);
        let idx = w.idx.as_ref().map(|i| Q4IdxPrep { raw: a.idx_raw, q_raw: a.idx_qraw, k_norm: i.k_norm.into(), q_norm: i.q_norm.into(), q: a.idx_q, idx_heads: ih, idx_hd: id, ratio });
        let (nh, hd) = (hp.n_head, hp.head_dim);
        let prep = Q4AttnPrep {
            rows: &self.t.rows,
            qg: a.qg,
            k: a.k,
            v: a.v,
            q_norm: w.q_norm.into(),
            k_norm: w.k_norm.into(),
            rope: self.w.rope[part].into(),
            q: a.q,
            idx,
            cache,
            n_head: nh,
            n_head_kv: hp.n_head_kv,
            hd,
            n_rot: hp.n_rot,
            eps: hp.eps,
        };
        self.be.q4_attn_prep(&prep).map_err(dev)?;
        self.tick("attn: prep")?;
        let n_top = if ratio > 0 { hp.idx_top_k / ratio } else { 0 };
        // some row has more complete pools than the budget: select
        let sparse = w.idx.is_some() && self.t.rows.max_kv / ratio > n_top;
        if sparse {
            let s = Q4Select { rows: &self.t.rows, q: a.idx_q, cache, sel: a.sel, idx_heads: ih, idx_hd: id, ratio, n_top };
            self.be.q4_select(&s).map_err(dev)?;
            self.tick("attn: select")?;
        }
        let op = Q4Attn {
            rows: &self.t.rows,
            q: a.q,
            gate: a.qg.add_f32(hd),
            gate_stride: 2 * hd,
            cache,
            sel: sparse.then_some(a.sel),
            ratio,
            n_top,
            out: a.o,
            n_head: nh,
            n_head_kv: hp.n_head_kv,
            hd,
            scale: 1.0 / (hd as f32).sqrt(),
            shared_keys: self.t.shared_keys,
        };
        self.be.q4_attention(&op).map_err(dev)?;
        self.tick("attn: attention")?;
        self.be.linear_q(&w.wo, a.o, a.out, n).map_err(dev)?;
        self.tick("attn: output")
    }

    /// `silu(gate x) * up x` of the routed experts (`ids`, `k` per row).
    fn experts_glu(&mut self, g: &Glu, x: View, ids: View, k: usize, act: View, tmp: View, nff: usize) -> Result<(), String> {
        let n = self.n;
        match g {
            Glu::Fused(m) => self.be.linear_q_experts_glu(m, x, ids, k, act, n),
            Glu::Split { gate, up } => self
                .be
                .linear_q_experts(gate, x, false, ids, k, act, n)
                .and_then(|_| self.be.linear_q_experts(up, x, false, ids, k, tmp, n))
                .and_then(|_| self.be.silu_mul(act, tmp, act, n * k * nff)),
        }
        .map_err(dev)
    }

    /// The MoE of `a.cur`; returns the combine that adds it (to the next mixer).
    pub fn moe(&mut self, il: usize, m: &DevMoe, inj: View) -> Result<Q4Add, String> {
        let (hp, a, n) = (self.hp, self.a, self.n);
        let k = hp.n_expert_used;
        let r = Q4Router { n_rows: n, x: a.cur, w: m.router.into(), shared: m.shared_gate.into(), dtype: m.dtype, cols: hp.n_embd, n_exp: hp.n_expert, k, ids: a.ids, wts: a.wts, sgate: a.sgate };
        self.be.q4_router(&r).map_err(dev)?;
        self.tick("moe: router")?;
        // u32 expert ids, handed over as their f32 bit patterns
        self.emit(il, "moe_ids", a.ids, k)?;
        self.emit(il, "moe_wts", a.wts, k)?;
        if let Some(pe) = &m.paged {
            pe.run_moe(self.be, m.sh_gate, m.sh_up, m.shared_down, a.cur, a.ids, k, a.act, a.src, a.sh_gu, a.shared, n, hp.n_embd, hp.n_ff_exp, m.sh_gate.rows)?;
            self.tick("moe: paged experts (routed + shared)")?;
        } else if let Glu::Fused(glu) = &m.experts {
            // routed and shared experts in one op (the shared expert's
            // products ride in the routed launches where the backend can)
            let q = QMoe { glu: *glu, down: m.down, sh_gate: m.sh_gate, sh_up: m.sh_up, sh_down: m.shared_down, x: a.cur, ids: a.ids, k, act: a.act, y: a.src, sh_gu: a.sh_gu, sh_y: a.shared, n_rows: n };
            self.be.linear_q_moe(&q).map_err(dev)?;
            self.tick("moe: experts (routed + shared)")?;
        } else {
            self.experts_glu(&m.experts, a.cur, a.ids, k, a.act, a.act_up, hp.n_ff_exp)?;
            self.tick("moe: experts gate/up")?;
            self.be.linear_q_experts(&m.down, a.act, true, a.ids, k, a.src, n).map_err(dev)?;
            self.tick("moe: experts down")?;
            self.be.linear_q_glu_down(&m.sh_gate, &m.sh_up, &m.shared_down, a.cur, a.sh_gu, a.shared, n).map_err(dev)?;
            self.tick("moe: shared expert")?;
        }
        Ok(Q4Add { out: Q4Out::Moe { src: a.src, wts: a.wts, k, shared: a.shared, sgate: a.sgate }, inj })
    }
}
