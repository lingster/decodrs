//! [`Qwen4Ops`] on [`Nv2Backend`]: each op runs on the card holding its
//! parameters (loaded with `q4_load_dense` on the card of their block), its
//! activations are made current there first, and the single-card op runs.
//! Attention and selection run where their cache pool is (the block's
//! card). Caches and states are per-card pools (`q4_alloc_placed`).

use super::Nv2Backend;
use crate::q4::{
    DFlashAttn, DFlashCapFeat, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16, InkDense, Q4Attn, Q4AttnPrep, Q4Gdn, Q4HcLo, Q4HcPost, Q4HcPre, Q4IdxPrep, Q4Mix, Q4Ple,
    Q4Router, Q4Select, Qwen4Ops,
};
use crate::{Backend, Buf, Result};

impl Qwen4Ops for Nv2Backend {
    fn q4_begin_pass(&mut self, rows: usize) -> Result<()> {
        let pause = rows > crate::nv::q4_stub::q4_replay_rows();
        for nv in self.nv.iter_mut() {
            nv.set_pass_replay_paused(pause)?;
        }
        Ok(())
    }

    fn q4_load_dense(&mut self, data: &[u8]) -> Result<Buf> {
        self.q4_load_dense_impl(data)
    }

    fn q4_alloc_placed(&mut self, bytes: usize) -> Result<Buf> {
        let d = self.place;
        let inner = self.nv[d].alloc(bytes.max(4))?;
        self.register_weights(d, inner)
    }

    fn q4_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        let mut on: [Vec<InkDense>; 2] = [Vec::new(), Vec::new()];
        for o in ops {
            let d = self.q4_dev(o.w)?;
            let w = self.rd(d, o.w, o.rows * o.cols * o.dtype.size())?;
            let x = self.rd(d, o.x, n_rows * o.cols * 4)?;
            let y = self.wr(d, o.y, n_rows * o.rows * 4)?;
            on[d].push(InkDense { w, x, y, ..*o });
        }
        for d in 0..2 {
            if !on[d].is_empty() {
                self.cur = d;
                self.nv[d].q4_linear_small(&on[d], n_rows)?;
            }
        }
        Ok(())
    }

    fn q4_mix(&mut self, a: &Q4Mix) -> Result<()> {
        let d = self.q4_dev(a.down)?;
        let (nr, w, sz) = (a.n_rows, a.hc * a.n, a.dtype.size());
        let add = match &a.add {
            Some(x) => Some(self.q4_add(d, x, nr, a.n, a.hc)?),
            None => None,
        };
        let res = if add.is_some() { self.rw(d, a.res, nr * w * 4)? } else { self.rd(d, a.res, nr * w * 4)? };
        let norm = self.rd(d, a.norm, w * 4)?;
        let down = self.rd(d, a.down, a.rank * w * sz)?;
        let up = self.rd(d, a.up, w * a.rank * sz)?;
        let inject = self.rd_opt(d, a.inject, a.hc * w * sz)?;
        let cur = self.wr(d, a.cur, nr * a.n * 4)?;
        let inj = if inject.is_some() { self.wr(d, a.inj, nr * a.hc * 4)? } else { cur };
        self.cur = d;
        self.nv[d].q4_mix(&Q4Mix { res, add, norm, down, up, inject, cur, inj, ..*a })
    }

    fn q4_mix_q(&mut self, a: &crate::q4::Q4MixQ) -> Result<()> {
        self.q4_mix_q_fw(a)
    }
    fn q4_hc_pre(&mut self, a: &Q4HcPre) -> Result<()> {
        self.q4_hc_pre_fw(a)
    }
    fn q4_hc_lo(&mut self, a: &Q4HcLo) -> Result<()> {
        self.q4_hc_lo_fw(a)
    }
    fn q4_hc_post(&mut self, a: &Q4HcPost) -> Result<()> {
        self.q4_hc_post_fw(a)
    }

    fn q4_router(&mut self, a: &Q4Router) -> Result<()> {
        let d = self.q4_dev(a.w)?;
        let (nr, sz) = (a.n_rows, a.dtype.size());
        let x = self.rd(d, a.x, nr * a.cols * 4)?;
        let w = self.rd(d, a.w, a.n_exp * a.cols * sz)?;
        let shared = self.rd(d, a.shared, a.cols * sz)?;
        let ids = self.wr(d, a.ids, nr * a.k * 4)?;
        let wts = self.wr(d, a.wts, nr * a.k * 4)?;
        let sgate = self.wr(d, a.sgate, nr * 4)?;
        self.cur = d;
        self.nv[d].q4_router(&Q4Router { x, w, shared, ids, wts, sgate, ..*a })
    }

    fn q4_ple(&mut self, a: &Q4Ple) -> Result<()> {
        let d = self.q4_dev(a.norm_key)?;
        let (nr, w) = (a.rows.n_rows, a.hc * a.n);
        let rows = self.q4_rows(d, a.rows)?;
        let add = match &a.add {
            Some(x) => Some(self.q4_add(d, x, nr, a.n, a.hc)?),
            None => None,
        };
        let key_raw = self.rd(d, a.key_raw, nr * w * 4)?;
        let value = self.rd(d, a.value, nr * a.n * 4)?;
        let res = self.rw(d, a.res, nr * w * 4)?;
        let norm_key = self.rd(d, a.norm_key, w * 4)?;
        let norm_query = self.rd(d, a.norm_query, w * 4)?;
        let norm_conv = self.rd(d, a.norm_conv, w * 4)?;
        let taps = self.rd(d, a.taps, w * a.n_conv * 4)?;
        let hist = self.q4_state(d, &a.hist, rows.n_seqs)?;
        self.cur = d;
        self.nv[d].q4_ple(&Q4Ple { rows: &rows, add, key_raw, value, res, norm_key, norm_query, norm_conv, taps, hist, ..*a })
    }

    fn q4_gdn(&mut self, a: &Q4Gdn) -> Result<()> {
        let d = self.q4_dev(a.taps)?;
        let (nr, hv, dd) = (a.rows.n_rows, a.hv, a.d);
        let c = 2 * a.hk * dd + hv * dd;
        let rows = self.q4_rows(d, a.rows)?;
        let qkv = self.rd(d, a.qkv, nr * c * 4)?;
        let alpha = self.rd(d, a.alpha, nr * hv * 4)?;
        let beta = self.rd(d, a.beta, nr * hv * 4)?;
        let z = self.rd(d, a.z, nr * hv * dd * 4)?;
        let taps = self.rd(d, a.taps, c * a.n_conv * 4)?;
        let dt_bias = self.rd(d, a.dt_bias, hv * 4)?;
        let a_ = self.rd(d, a.a, hv * 4)?;
        let norm = self.rd(d, a.norm, dd * 4)?;
        let conv = self.q4_state(d, &a.conv, rows.n_seqs)?;
        let state = self.q4_state(d, &a.state, rows.n_seqs)?;
        let out = self.wr(d, a.out, nr * hv * dd * 4)?;
        self.cur = d;
        self.nv[d].q4_gdn(&Q4Gdn { rows: &rows, qkv, alpha, beta, z, taps, dt_bias, a: a_, norm, conv, state, out, ..*a })
    }

    fn q4_attn_prep(&mut self, a: &Q4AttnPrep) -> Result<()> {
        let d = self.q4_dev(a.q_norm)?;
        let (nr, hd, kvw) = (a.rows.n_rows, a.hd, a.n_head_kv * a.hd);
        let rows = self.q4_rows(d, a.rows)?;
        let qg = self.rd(d, a.qg, nr * a.n_head * 2 * hd * 4)?;
        let k = self.rd(d, a.k, nr * kvw * 4)?;
        let v = self.rd(d, a.v, nr * kvw * 4)?;
        let q_norm = self.rd(d, a.q_norm, hd * 4)?;
        let k_norm = self.rd(d, a.k_norm, hd * 4)?;
        let rope = self.rd(d, a.rope, a.rows.max_kv * a.n_rot * 4)?;
        let q = self.wr(d, a.q, nr * a.n_head * hd * 4)?;
        let idx = match a.idx {
            Some(ix) => {
                let (id, ih) = (ix.idx_hd, ix.idx_heads);
                Some(Q4IdxPrep {
                    raw: self.rd(d, ix.raw, nr * id * 4)?,
                    q_raw: self.rd(d, ix.q_raw, nr * ih * id * 4)?,
                    k_norm: self.rd(d, ix.k_norm, id * 4)?,
                    q_norm: self.rd(d, ix.q_norm, id * 4)?,
                    q: self.wr(d, ix.q, nr * ih * id * 4)?,
                    ..ix
                })
            }
            None => None,
        };
        let cache = self.q4_pages(d, &a.cache, rows.n_seqs, true)?;
        self.cur = d;
        self.nv[d].q4_attn_prep(&Q4AttnPrep { rows: &rows, qg, k, v, q_norm, k_norm, rope, q, idx, cache, ..*a })
    }

    fn q4_select(&mut self, a: &Q4Select) -> Result<()> {
        let d = self.q4_dev(a.cache.kv.pool)?;
        let nr = a.rows.n_rows;
        let rows = self.q4_rows(d, a.rows)?;
        let q = self.rd(d, a.q, nr * a.idx_heads * a.idx_hd * 4)?;
        let cache = self.q4_pages(d, &a.cache, rows.n_seqs, false)?;
        let sel = self.rw(d, a.sel, nr * a.n_top * 4)?;
        self.cur = d;
        self.nv[d].q4_select(&Q4Select { rows: &rows, q, cache, sel, ..*a })
    }

    fn q4_attention(&mut self, a: &Q4Attn) -> Result<()> {
        let d = self.q4_dev(a.cache.kv.pool)?;
        let (nr, nh, hd) = (a.rows.n_rows, a.n_head, a.hd);
        let rows = self.q4_rows(d, a.rows)?;
        let q = self.rd(d, a.q, nr * nh * hd * 4)?;
        let gate_len = if nr == 0 { 0 } else { ((nr * nh - 1) * a.gate_stride + hd) * 4 };
        let gate = self.rd(d, a.gate, gate_len)?;
        let cache = self.q4_pages(d, &a.cache, rows.n_seqs, false)?;
        let sel = self.rd_opt(d, a.sel, nr * a.n_top * 4)?;
        let out = self.wr(d, a.out, nr * nh * hd * 4)?;
        self.cur = d;
        self.nv[d].q4_attention(&Q4Attn { rows: &rows, q, gate, cache, sel, out, ..*a })
    }

    fn dflash_rms_norm(&mut self, a: &DFlashRmsNorm) -> Result<()> {
        let d = self.q4_dev(a.w)?;
        let n = a.rows * a.h * 4;
        let x = self.rd(d, a.x, n)?;
        let res = match a.res {
            Some(r) => Some(self.rw(d, r, n)?),
            None => None,
        };
        let w = self.rd(d, a.w, a.h * 4)?;
        let out = self.wr(d, a.out, n)?;
        self.cur = d;
        self.nv[d].dflash_rms_norm(&DFlashRmsNorm { x, res, w, out, ..*a })
    }

    fn dflash_grouped_conv(&mut self, a: &DFlashConv) -> Result<()> {
        let d = self.q4_dev(a.base)?;
        let ng = a.h / a.group_size;
        let x = self.rd(d, a.x, a.rows * a.h * 4)?;
        let delta = self.rd(d, a.delta, a.rows * 4 * ng * 4)?;
        let base = self.rd(d, a.base, 4 * a.h * 4)?;
        let out = self.wr(d, a.out, a.rows * a.h * 4)?;
        self.cur = d;
        self.nv[d].dflash_grouped_conv(&DFlashConv { x, delta, base, out, ..*a })
    }

    fn dflash_kv_write(&mut self, a: &DFlashKvWrite) -> Result<()> {
        let d = self.q4_dev(a.k_norm)?;
        let kv = self.rd(d, a.kv, a.rows * 2 * a.n_kv * a.hd * 4)?;
        let k_norm = self.rd(d, a.k_norm, a.hd * 4)?;
        let inv_freq = self.rd(d, a.inv_freq, (a.hd / 2) * 4)?;
        let k_cache = self.rw(d, a.k_cache, a.win * a.n_kv * a.hd * 2)?;
        let v_cache = self.rw(d, a.v_cache, a.win * a.n_kv * a.hd * 2)?;
        self.cur = d;
        self.nv[d].dflash_kv_write(&DFlashKvWrite { kv, k_norm, inv_freq, k_cache, v_cache, ..*a })
    }

    fn dflash_qkv_prep(&mut self, a: &DFlashQkvPrep) -> Result<()> {
        let d = self.q4_dev(a.q_norm)?;
        let qkv = self.rd(d, a.qkv, a.rows * (a.n_head + 2 * a.n_kv) * a.hd * 4)?;
        let q_norm = self.rd(d, a.q_norm, a.hd * 4)?;
        let k_norm = self.rd(d, a.k_norm, a.hd * 4)?;
        let inv_freq = self.rd(d, a.inv_freq, (a.hd / 2) * 4)?;
        let q_out = self.wr(d, a.q_out, a.rows * a.n_head * a.hd * 4)?;
        let k_out = self.wr(d, a.k_out, a.rows * a.n_kv * a.hd * 4)?;
        let v_out = self.wr(d, a.v_out, a.rows * a.n_kv * a.hd * 4)?;
        self.cur = d;
        self.nv[d].dflash_qkv_prep(&DFlashQkvPrep { qkv, q_norm, k_norm, inv_freq, q_out, k_out, v_out, ..*a })
    }

    fn dflash_attn(&mut self, a: &DFlashAttn) -> Result<()> {
        let d = self.q4_dev(a.k_cache)?;
        let q = self.rd(d, a.q, a.rows * a.n_head * a.hd * 4)?;
        let k_blk = self.rd(d, a.k_blk, a.rows * a.n_kv * a.hd * 4)?;
        let v_blk = self.rd(d, a.v_blk, a.rows * a.n_kv * a.hd * 4)?;
        let k_cache = self.rd(d, a.k_cache, a.win * a.n_kv * a.hd * 2)?;
        let v_cache = self.rd(d, a.v_cache, a.win * a.n_kv * a.hd * 2)?;
        let out = self.wr(d, a.out, a.rows * a.n_head * a.hd * 4)?;
        self.cur = d;
        self.nv[d].dflash_attn(&DFlashAttn { q, k_blk, v_blk, k_cache, v_cache, out, ..*a })
    }

    fn dflash_topk16_part(&mut self, a: &DFlashTopk16) -> Result<()> {
        let d = self.cur;
        let logits = self.rd(d, a.logits, a.rows * a.vocab * 4)?;
        let vals = self.wr(d, a.vals, a.rows * a.n_ctas * 16 * 4)?;
        let ids = self.wr(d, a.ids, a.rows * a.n_ctas * 16 * 4)?;
        self.nv[d].dflash_topk16_part(&DFlashTopk16 { logits, vals, ids, ..*a })
    }

    fn dflash_cap_feat(&mut self, a: &DFlashCapFeat) -> Result<()> {
        let d = self.cur;
        let src = self.rd(d, a.src, a.rows * a.width * 4)?;
        let dst = self.rw(d, a.dst, a.rows * a.n_feat * a.width * 4)?;
        self.nv[d].dflash_cap_feat(&DFlashCapFeat { src, dst, ..*a })
    }
}
