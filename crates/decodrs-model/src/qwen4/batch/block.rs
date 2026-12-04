//! One block's mixer and FFN on the rows of a pass: the n-gram block, the
//! gated delta net, attention with the indexer, the MoE.

use decodrs_gpu::q4::{InkDense, Q4Add, Q4Attn, Q4AttnPrep, Q4Gdn, Q4IdxPrep, Q4Out, Q4Ple, Q4Router, Q4Select, Qwen4Ops};
use decodrs_gpu::{QLinear, View};

use super::layout::BlockPlace;
use super::memory::dev;
use super::pass::Pass;
use super::weights::{Dense, DevAttn, DevGdn, DevMoe, DevPle, Glu};

fn small(d: &Dense, x: View, y: View) -> InkDense {
    InkDense { w: d.buf.into(), dtype: d.dtype, rows: d.rows, cols: d.cols, x, y }
}

impl<B: Qwen4Ops> Pass<'_, B> {
    /// The n-gram block on the streams (spec 5.2).
    pub fn ple(&mut self, p: &DevPle, add: Option<Q4Add>) -> Result<(), String> {
        let (hp, a, n) = (self.hp, self.a, self.n);
        let ple = hp.ple.as_ref().expect("n-gram weights without parameters");
        let (part, u, off) = self.lay.ple_at.expect("n-gram state placed");
        self.be.q4_linear_q_many_small(&[QLinear { w: p.key, x: a.emb, y: a.ple_key }], &[small(&p.value, a.emb, a.ple_value)], n).map_err(dev)?;
        self.tick("ple: projections")?;
        let hist = self.t.state(self.lay, self.pool, part, (u, off));
        let op = Q4Ple {
            rows: &self.t.rows,
            key_raw: a.ple_key,
            value: a.ple_value,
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
        self.be.q4_ple(&op).map_err(dev)?;
        self.tick("ple")
    }

    /// A GDN block: `a.cur` -> `a.out`.
    pub fn gdn(&mut self, il: usize, g: &DevGdn) -> Result<(), String> {
        let (hp, a, n) = (self.hp, self.a, self.n);
        let BlockPlace::Gdn { part, s_at, conv_at } = self.lay.blocks[il] else { unreachable!("block {il} is recurrent") };
        let q = [QLinear { w: g.qkv, x: a.cur, y: a.qkv }, QLinear { w: g.gate, x: a.cur, y: a.z }];
        self.be.q4_linear_q_many_small(&q, &[small(&g.alpha, a.cur, a.alpha), small(&g.beta, a.cur, a.beta)], n).map_err(dev)?;
        self.tick("gdn: projections")?;
        let op = Q4Gdn {
            rows: &self.t.rows,
            qkv: a.qkv,
            alpha: a.alpha,
            beta: a.beta,
            z: a.z,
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

    /// `silu(gate x) * up x` of a pair, routed (`ids`) or not.
    fn glu(&mut self, g: &Glu, x: View, ids: Option<(View, usize)>, act: View, tmp: View, nff: usize) -> Result<(), String> {
        let n = self.n;
        match (g, ids) {
            (Glu::Fused(m), Some((ids, k))) => self.be.linear_q_experts_glu(m, x, ids, k, act, n),
            (Glu::Fused(m), None) => self.be.linear_q_glu(m, x, act, n),
            (Glu::Split { gate, up }, Some((ids, k))) => self
                .be
                .linear_q_experts(gate, x, false, ids, k, act, n)
                .and_then(|_| self.be.linear_q_experts(up, x, false, ids, k, tmp, n))
                .and_then(|_| self.be.silu_mul(act, tmp, act, n * k * nff)),
            (Glu::Split { gate, up }, None) => self.be.linear_q(gate, x, act, n).and_then(|_| self.be.linear_q(up, x, tmp, n)).and_then(|_| self.be.silu_mul(act, tmp, act, n * nff)),
        }
        .map_err(dev)
    }

    /// The MoE of `a.cur`; returns the combine that adds it (to the next mixer).
    pub fn moe(&mut self, m: &DevMoe, inj: View) -> Result<Q4Add, String> {
        let (hp, a, n) = (self.hp, self.a, self.n);
        let k = hp.n_expert_used;
        let r = Q4Router { n_rows: n, x: a.cur, w: m.router.into(), shared: m.shared_gate.into(), dtype: m.dtype, cols: hp.n_embd, n_exp: hp.n_expert, k, ids: a.ids, wts: a.wts, sgate: a.sgate };
        self.be.q4_router(&r).map_err(dev)?;
        self.tick("moe: router")?;
        self.glu(&m.experts, a.cur, Some((a.ids, k)), a.act, a.act_up, hp.n_ff_exp)?;
        self.tick("moe: experts gate/up")?;
        self.be.linear_q_experts(&m.down, a.act, true, a.ids, k, a.src, n).map_err(dev)?;
        self.tick("moe: experts down")?;
        self.glu(&m.shared, a.cur, None, a.sh_act, a.sh_up, hp.n_ff_shexp)?;
        self.be.linear_q(&m.shared_down, a.sh_act, a.shared, n).map_err(dev)?;
        self.tick("moe: shared expert")?;
        Ok(Q4Add { out: Q4Out::Moe { src: a.src, wts: a.wts, k, shared: a.shared, sgate: a.sgate }, inj })
    }
}
