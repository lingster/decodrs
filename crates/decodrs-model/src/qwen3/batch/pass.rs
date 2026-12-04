//! The schedule of one pass over all its rows: embedding, the layers (six
//! ops each, see `decodrs_gpu::q3`), the output head for the rows that want
//! logits.

use decodrs_api::Logits;
use decodrs_gpu::q3::{Q3Attn, Q3Linear, Q3Mat, Q3Prep, Qwen3Ops};
use decodrs_gpu::{Buf, View};

use super::super::hparams::Qwen3Hparams;
use super::arena::Arena;
use super::memory::{Q3Layout, RowTable};
use super::weights::{dev, DevWeights};

/// Seconds, calls and kernel launches per op name, accumulated over profiled passes.
#[derive(Default)]
pub struct Prof {
    pub ops: std::collections::BTreeMap<&'static str, (f64, usize, u64)>,
    last: Option<std::time::Instant>,
    last_launches: u64,
}

/// What one pass works with.
pub struct Pass<'a, B: Qwen3Ops> {
    pub be: &'a mut B,
    pub hp: &'a Qwen3Hparams,
    pub lay: &'a Q3Layout,
    pub w: &'a DevWeights,
    pub a: &'a Arena,
    pub t: &'a RowTable,
    pub pool: Buf,
    /// Rows in the pass.
    pub n: usize,
    /// The leading single-row decode sequences (`Q3Attn::decode_rows`).
    pub decode_rows: usize,
    pub prof: Option<&'a mut Prof>,
}

impl<B: Qwen3Ops> Pass<'_, B> {
    /// With profiling on: wait for the device and charge the time since the
    /// previous tick to `name`.
    fn tick(&mut self, name: &'static str) -> Result<(), String> {
        if let Some(p) = self.prof.as_mut() {
            self.be.sync().map_err(dev)?;
            let now = std::time::Instant::now();
            let e = p.ops.entry(name).or_default();
            e.0 += p.last.map_or(0.0, |t| (now - t).as_secs_f64());
            e.1 += 1;
            let l = self.be.q3_launch_count();
            e.2 += l - p.last_launches;
            p.last_launches = l;
            p.last = Some(now);
        }
        Ok(())
    }

    fn linear(&mut self, w: &Q3Mat, x: View, norm: Option<Buf>, add: bool, y: View, n: usize) -> Result<(), String> {
        self.linear_carry(w, x, norm, add, y, n, (false, false))
    }

    /// `carry`: (`Q3Linear::y_carried`, `Q3Linear::x_carried`).
    #[allow(clippy::too_many_arguments)]
    fn linear_carry(&mut self, w: &Q3Mat, x: View, norm: Option<Buf>, add: bool, y: View, n: usize, carry: (bool, bool)) -> Result<(), String> {
        let l = Q3Linear { w, x, n_rows: n, norm: norm.map(View::from), eps: self.hp.f_norm_rms_eps, add, y, tmp: self.a.tmp, y_carried: carry.0, x_carried: carry.1 };
        self.be.q3_linear(&l).map_err(dev)
    }

    /// Run `tokens` (all rows, in row order) through the layers; leaves the
    /// residual stream in `a.x`.
    pub fn run(&mut self, tokens: &[u32]) -> Result<(), String> {
        let (hp, a, w, n) = (self.hp, self.a, self.w, self.n);
        if let Some(p) = self.prof.as_mut() {
            self.be.sync().map_err(dev)?;
            p.last = Some(std::time::Instant::now());
            p.last_launches = self.be.q3_launch_count();
        }
        self.be.q3_embed(&w.tok_embd, tokens, self.t.tokens, a.x).map_err(dev)?;
        self.tick("embed")?;
        let rows = &self.t.rows;
        for (il, lw) in w.layers.iter().enumerate() {
            self.linear(&lw.qkv, a.x, Some(lw.attn_norm), false, a.qkv, n)?;
            self.tick("qkv (+ norm)")?;
            let kv = self.t.kv(self.lay, self.pool, il);
            let prep = Q3Prep { rows, qkv: a.qkv, q: a.q, q_norm: lw.q_norm.into(), k_norm: lw.k_norm.into(), rope: w.rope.into(), n_pos: w.n_pos, kv, n_head: hp.n_head, n_head_kv: hp.n_head_kv, hd: hp.head_dim, eps: hp.f_norm_rms_eps };
            self.be.q3_prep(&prep).map_err(dev)?;
            self.tick("prep")?;
            // the attention output is read by `attn_output` alone: it may travel rounded
            let out_carry = match &lw.wo {
                Q3Mat::Half(h) => Some(h.dtype),
                _ => None,
            };
            let att = Q3Attn { rows, q: a.q, kv, out: a.o, n_head: hp.n_head, n_head_kv: hp.n_head_kv, hd: hp.head_dim, scale: 1.0 / (hp.head_dim as f32).sqrt(), shared_keys: self.t.shared_keys, decode_rows: self.decode_rows, carry: out_carry };
            self.be.q3_attention(&att).map_err(dev)?;
            self.tick("attention")?;
            self.linear_carry(&lw.wo, a.o, None, true, a.x, n, (false, out_carry.is_some()))?;
            self.tick("attn_output (+ residual)")?;
            // the activation is read by `down` alone: with two 16-bit matrices
            // of one type it may travel rounded (Q3Linear::y_carried)
            let carry = matches!((&lw.gate_up, &lw.down), (Q3Mat::Half(g), Q3Mat::Half(d)) if g.dtype == d.dtype);
            self.linear_carry(&lw.gate_up, a.x, Some(lw.ffn_norm), false, a.act, n, (carry, false))?;
            self.tick("gate_up (+ norm, swiglu)")?;
            self.linear_carry(&lw.down, a.act, None, true, a.x, n, (false, carry))?;
            self.tick("down (+ residual)")?;
        }
        Ok(())
    }

    /// Logits of the `want.len()` rows listed in the row table: for each,
    /// `k` = at least the `k` best (0 = all of them).
    pub fn head(&mut self, want: &[usize]) -> Result<Vec<Logits>, String> {
        let (hp, a, w) = (self.hp, self.a, self.w);
        let (l, nv) = (want.len(), hp.n_vocab);
        if l == 0 {
            return Ok(Vec::new());
        }
        if l > a.logit_rows {
            return Err(format!("qwen3 batch: {l} rows want logits, at most {}", a.logit_rows));
        }
        self.be.q3_rms_rows(a.x, Some(self.t.logit_rows), l, hp.n_embd, w.output_norm.into(), hp.f_norm_rms_eps, a.h).map_err(dev)?;
        self.tick("head: final norm")?;
        self.linear(&w.output, a.h, None, false, a.logits, l)?;
        self.tick("head: output linear")?;
        let out = if want.iter().all(|&k| k > 0 && k < nv) {
            let k = want.iter().copied().max().unwrap_or(1);
            let c = self.be.top_candidates_rows(a.logits, nv, k, l).map_err(dev)?;
            c.into_iter().map(Logits::Sparse).collect()
        } else {
            let all = self.be.download_f32(a.logits, l * nv).map_err(dev)?;
            all.chunks_exact(nv).map(|r| Logits::Dense(r.to_vec())).collect()
        };
        self.tick("head: read logits")?;
        Ok(out)
    }
}
