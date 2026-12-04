#![allow(dead_code)]
//! [`Qwen4Ops`] of [`Mixed`]: each op on the device, or its CPU definition
//! on host copies of every buffer it reads (`r`) and writes (`w`).

use decodrs_gpu::q4::{ConvState, InkDense, InkRows, KvPages, Q4Add, Q4Attn, Q4AttnPrep, Q4Gdn, Q4HcLo, Q4HcPost, Q4HcPre, Q4IdxPrep, Q4Mix, Q4MixQ, Q4Out, Q4Pages, Q4Ple, Q4Router, Q4Select, Qwen4Ops};
use decodrs_gpu::{Buf, Error, QLinear, QMat, Result, View};

use super::mixed::Mixed;

impl<D: Qwen4Ops> Mixed<D> {
    fn rows(&mut self, r: &InkRows) -> Result<InkRows> {
        Ok(InkRows { pos: self.r(r.pos)?, seq: self.r(r.seq)?, span: self.r(r.span)?, ..*r })
    }
    fn state(&mut self, s: &ConvState) -> Result<ConvState> {
        Ok(ConvState { pool: self.w(s.pool)?, blocks: self.r(s.blocks)?, ..*s })
    }
    fn pages(&mut self, c: &Q4Pages, write: bool) -> Result<Q4Pages> {
        let pool = if write { self.w(c.kv.pool)? } else { self.r(c.kv.pool)? };
        Ok(Q4Pages { kv: KvPages { pool, table: self.r(c.kv.table)?, ..c.kv }, ..*c })
    }
    fn add(&mut self, a: &Option<Q4Add>) -> Result<Option<Q4Add>> {
        let Some(a) = a else { return Ok(None) };
        let out = match a.out {
            Q4Out::Plain(v) => Q4Out::Plain(self.r(v)?),
            Q4Out::Moe { src, wts, k, shared, sgate } => Q4Out::Moe { src: self.r(src)?, wts: self.r(wts)?, k, shared: self.r(shared)?, sgate: self.r(sgate)? },
        };
        Ok(Some(Q4Add { out, inj: self.r(a.inj)? }))
    }
    fn opt(&mut self, v: Option<View>) -> Result<Option<View>> {
        v.map(|v| self.r(v)).transpose()
    }
    /// The CPU twin of a mixer matrix (kept at load when `mix_q` is forced).
    fn twin(&self, w: &QMat) -> Result<QMat> {
        self.qhost.get(&w.buf).copied().ok_or_else(|| Error::Shape(format!("mix_q: no CPU twin of a {} x {} matrix", w.rows, w.cols)))
    }
}

impl<D: Qwen4Ops> Qwen4Ops for Mixed<D> {
    fn q4_load_dense(&mut self, data: &[u8]) -> Result<Buf> {
        self.d.q4_load_dense(data)
    }
    fn q4_alloc_placed(&mut self, bytes: usize) -> Result<Buf> {
        self.d.q4_alloc_placed(bytes)
    }
    fn q4_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        self.d.q4_linear_small(ops, n_rows)
    }
    fn q4_linear_q_many_small(&mut self, ops: &[QLinear], small: &[InkDense], n_rows: usize) -> Result<()> {
        self.d.q4_linear_q_many_small(ops, small, n_rows)
    }

    fn q4_mix(&mut self, a: &Q4Mix) -> Result<()> {
        self.run("mix", a, |d, a| d.q4_mix(a), |m, a| {
            let add = m.add(&a.add)?;
            let res = if a.add.is_some() { m.w(a.res)? } else { m.r(a.res)? };
            let (norm, down, up, inject) = (m.r(a.norm)?, m.r(a.down)?, m.r(a.up)?, m.opt(a.inject)?);
            let (cur, inj) = (m.w(a.cur)?, if a.inject.is_some() { m.w(a.inj)? } else { m.r(a.inj)? });
            m.cpu.q4_mix(&Q4Mix { res, add, norm, down, up, inject, cur, inj, ..*a })
        })
    }

    /// Forced (`mix_q`): the whole quantized mixer as the CPU definition
    /// (exact f32 projections); otherwise the composition, op by op.
    fn q4_mix_q(&mut self, a: &Q4MixQ) -> Result<()> {
        if !self.named("mix_q") {
            return decodrs_gpu::q4::mix_q_composed(self, a);
        }
        self.run("mix_q", a, |_, _| Err(Error::Unavailable("mix_q is forced".into())), |m, a| {
            let add = m.add(&a.add)?;
            let res = if a.add.is_some() { m.w(a.res)? } else { m.r(a.res)? };
            let (down, up, inject) = (m.twin(&a.down)?, m.twin(&a.up)?, a.inject.map(|w| m.twin(&w)).transpose()?);
            let (norm, xn, lo, g) = (m.r(a.norm)?, m.w(a.xn)?, m.w(a.lo)?, m.w(a.g)?);
            let (cur, inj) = (m.w(a.cur)?, if a.inject.is_some() { m.w(a.inj)? } else { m.r(a.inj)? });
            m.cpu.q4_mix_q(&Q4MixQ { res, add, norm, down, inject, up, cur, inj, xn, lo, g, ..*a })
        })
    }

    fn q4_hc_pre(&mut self, a: &Q4HcPre) -> Result<()> {
        self.run("hc_pre", a, |d, a| d.q4_hc_pre(a), |m, a| {
            let add = m.add(&a.add)?;
            let res = if a.add.is_some() { m.w(a.res)? } else { m.r(a.res)? };
            let (norm, xn) = (m.r(a.norm)?, m.w(a.xn)?);
            m.cpu.q4_hc_pre(&Q4HcPre { res, add, norm, xn, ..*a })
        })
    }

    fn q4_hc_lo(&mut self, a: &Q4HcLo) -> Result<()> {
        self.run("hc_lo", a, |d, a| d.q4_hc_lo(a), |m, a| {
            let lo = m.w(a.lo)?;
            let inj = match a.inj {
                Some(v) => Some(m.w(v)?),
                None => None,
            };
            m.cpu.q4_hc_lo(&Q4HcLo { lo, inj, ..*a })
        })
    }

    fn q4_hc_post(&mut self, a: &Q4HcPost) -> Result<()> {
        self.run("hc_post", a, |d, a| d.q4_hc_post(a), |m, a| {
            let (xn, g, cur) = (m.r(a.xn)?, m.r(a.g)?, m.w(a.cur)?);
            m.cpu.q4_hc_post(&Q4HcPost { xn, g, cur, ..*a })
        })
    }

    fn q4_router(&mut self, a: &Q4Router) -> Result<()> {
        self.run("router", a, |d, a| d.q4_router(a), |m, a| {
            let (x, w, shared) = (m.r(a.x)?, m.r(a.w)?, m.r(a.shared)?);
            let (ids, wts, sgate) = (m.w(a.ids)?, m.w(a.wts)?, m.w(a.sgate)?);
            m.cpu.q4_router(&Q4Router { x, w, shared, ids, wts, sgate, ..*a })
        })
    }

    fn q4_ple(&mut self, a: &Q4Ple) -> Result<()> {
        self.run("ple", a, |d, a| d.q4_ple(a), |m, a| {
            let rows = m.rows(a.rows)?;
            let add = m.add(&a.add)?;
            let (key_raw, value, res) = (m.r(a.key_raw)?, m.r(a.value)?, m.w(a.res)?);
            let (norm_key, norm_query, norm_conv, taps) = (m.r(a.norm_key)?, m.r(a.norm_query)?, m.r(a.norm_conv)?, m.r(a.taps)?);
            let hist = m.state(&a.hist)?;
            m.cpu.q4_ple(&Q4Ple { rows: &rows, add, key_raw, value, res, norm_key, norm_query, norm_conv, taps, hist, ..*a })
        })
    }

    fn q4_gdn(&mut self, a: &Q4Gdn) -> Result<()> {
        self.run("gdn", a, |d, a| d.q4_gdn(a), |m, a| {
            let rows = m.rows(a.rows)?;
            let (qkv, alpha, beta, z) = (m.r(a.qkv)?, m.r(a.alpha)?, m.r(a.beta)?, m.r(a.z)?);
            let (taps, dt_bias, a_, norm) = (m.r(a.taps)?, m.r(a.dt_bias)?, m.r(a.a)?, m.r(a.norm)?);
            let (conv, state, out) = (m.state(&a.conv)?, m.state(&a.state)?, m.w(a.out)?);
            m.cpu.q4_gdn(&Q4Gdn { rows: &rows, qkv, alpha, beta, z, taps, dt_bias, a: a_, norm, conv, state, out, ..*a })
        })
    }

    fn q4_attn_prep(&mut self, a: &Q4AttnPrep) -> Result<()> {
        self.run("attn_prep", a, |d, a| d.q4_attn_prep(a), |m, a| {
            let rows = m.rows(a.rows)?;
            let (qg, k, v, q_norm, k_norm, rope) = (m.r(a.qg)?, m.r(a.k)?, m.r(a.v)?, m.r(a.q_norm)?, m.r(a.k_norm)?, m.r(a.rope)?);
            let q = m.w(a.q)?;
            let idx = match a.idx {
                Some(i) => Some(Q4IdxPrep { raw: m.r(i.raw)?, q_raw: m.r(i.q_raw)?, k_norm: m.r(i.k_norm)?, q_norm: m.r(i.q_norm)?, q: m.w(i.q)?, ..i }),
                None => None,
            };
            let cache = m.pages(&a.cache, true)?;
            m.cpu.q4_attn_prep(&Q4AttnPrep { rows: &rows, qg, k, v, q_norm, k_norm, rope, q, idx, cache, ..*a })
        })
    }

    fn q4_select(&mut self, a: &Q4Select) -> Result<()> {
        self.run("select", a, |d, a| d.q4_select(a), |m, a| {
            let rows = m.rows(a.rows)?;
            let (q, cache, sel) = (m.r(a.q)?, m.pages(&a.cache, false)?, m.w(a.sel)?);
            m.cpu.q4_select(&Q4Select { rows: &rows, q, cache, sel, ..*a })
        })?;
        self.dump_sel(a.rows.n_rows, a.n_top, a.sel)
    }

    fn q4_attention(&mut self, a: &Q4Attn) -> Result<()> {
        self.run("attention", a, |d, a| d.q4_attention(a), |m, a| {
            let rows = m.rows(a.rows)?;
            let (q, gate, cache, sel, out) = (m.r(a.q)?, m.r(a.gate)?, m.pages(&a.cache, false)?, m.opt(a.sel)?, m.w(a.out)?);
            m.cpu.q4_attention(&Q4Attn { rows: &rows, q, gate, cache, sel, out, ..*a })
        })
    }
}
