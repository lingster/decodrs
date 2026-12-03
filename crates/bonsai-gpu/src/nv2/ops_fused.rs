//! Argument translation for the ops with argument structs, the speculative
//! recurrent ops and the fused ops.

use super::Nv2Backend;
use crate::ptq::{BLOCK_BYTES, QK};
use crate::{AttnArgs, Backend, Error, GdnArgs, GdnIn, GdnSpecArgs, PtqMat, Q6Mat, Result, View};

impl Nv2Backend {
    /// Device and translated arguments of an attention call.
    pub(crate) fn attn_args(&mut self, a: &AttnArgs) -> Result<(usize, AttnArgs)> {
        let d = self.pick(a.q)?;
        let qn = a.n_tok * a.n_head * a.hd * 4;
        let kv = a.n_kv * a.n_head_kv * a.hd * 2;
        let k_cache = self.rd(d, a.k_cache, kv)?;
        let v_cache = self.rd(d, a.v_cache, kv)?;
        let q = self.rd(d, a.q, qn)?;
        let out = self.wr(d, a.out, qn)?;
        self.cur = d;
        Ok((d, AttnArgs { q, k_cache, v_cache, out, ..*a }))
    }

    /// Translated recurrence arguments: `gated` rows of gates `stride` f32
    /// apart, `rows` rows of q/k/v and of output.
    pub(crate) fn gdn_args(&mut self, d: usize, a: &GdnArgs, gated: usize, stride: usize, rows: usize) -> Result<GdnArgs> {
        let (hv, s) = (a.hv, a.s);
        let gates = if gated == 0 { 0 } else { ((gated - 1) * stride + hv) * 4 };
        let dt_bias = self.rd(d, a.dt_bias, hv * 4)?;
        let a_ = self.rd(d, a.a, hv * 4)?;
        let alpha = self.rd(d, a.alpha, gates)?;
        let beta = self.rd(d, a.beta, gates)?;
        let qkv = self.rd(d, a.qkv, rows * (2 * a.hk * s + hv * s) * 4)?;
        let state = self.rw(d, a.state, hv * s * s * 4)?;
        let out = self.wr(d, a.out, rows * hv * s * 4)?;
        self.cur = d;
        Ok(GdnArgs { qkv, alpha, beta, dt_bias, a: a_, state, out, ..*a })
    }

    pub(crate) fn embed_impl(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()> {
        if cols % QK != 0 {
            return Err(Error::Shape("embed_ptq1_0: cols must be a multiple of 128".into()));
        }
        let d = self.pick(table)?;
        let rows = ids.iter().max().map_or(0, |m| *m as usize + 1);
        let table = self.rd(d, table, rows * (cols / QK) * BLOCK_BYTES)?;
        let y = self.wr(d, y, ids.len() * cols * 4)?;
        self.cur = d;
        self.nv[d].embed_ptq1_0(table, cols, ids, y)
    }

    pub(crate) fn linear_q6k_impl(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        let (d, wi) = self.mat_q6(w)?;
        let x = self.rd(d, x, n_tok * w.cols * 4)?;
        let add = self.rd_opt(d, add, n_tok * w.rows * 4)?;
        let outs = outs.iter().map(|&(r, y)| Ok((r, self.wr(d, y, n_tok * r * 4)?))).collect::<Result<Vec<_>>>()?;
        self.cur = d;
        self.nv[d].linear_q6k(&wi, x, &outs, n_tok, add)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_silu_spec_impl(&mut self, pre: Option<View>, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize, n_keep: usize) -> Result<()> {
        let d = self.pick(if n_tok > 0 { x } else { pre.unwrap_or(x) })?;
        let rows = pre.is_some() as usize + n_tok;
        let kernel = self.rd(d, kernel, ch * ks * 4)?;
        let pre_i = self.rd_opt(d, pre, ch * 4)?;
        let x = self.rd(d, x, n_tok * ch * 4)?;
        let state = self.rw(d, state, ch * ks.saturating_sub(1) * 4)?;
        let y = self.wr(d, y, rows * ch * 4)?;
        self.cur = d;
        if pre.is_none() && n_keep == n_tok {
            return self.nv[d].conv_silu(x, state, kernel, y, n_tok, ch, ks);
        }
        self.nv[d].conv_silu_spec(pre_i, x, state, kernel, y, n_tok, ch, ks, n_keep)
    }

    pub(crate) fn gdn_delta_spec_impl(&mut self, a: &GdnSpecArgs) -> Result<()> {
        let g = &a.gdn;
        let d = self.pick(g.qkv)?;
        let gated = g.n_tok.saturating_sub(a.pre.is_some() as usize);
        let pre = match a.pre {
            Some((pa, pb)) => Some((self.rd(d, pa, g.hv * 4)?, self.rd(d, pb, g.hv * 4)?)),
            None => None,
        };
        let gdn = self.gdn_args(d, g, gated, a.gate_stride, g.n_tok)?;
        self.nv[d].gdn_delta_spec(&GdnSpecArgs { gdn, gate_stride: a.gate_stride, pre, spec: a.spec })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_hadamard_impl(&mut self, x: View, y_norm: Option<View>, y: View, n_tok: usize, width: usize, weight: Option<View>, eps: f32, block: usize, signs: Option<View>) -> Result<()> {
        let d = self.pick(x)?;
        let n = n_tok * width * 4;
        let weight = self.rd_opt(d, weight, width * 4)?;
        let signs = self.rd_opt(d, signs, width * 4)?;
        let x = self.rd(d, x, n)?;
        let y_norm = y_norm.map(|v| self.wr(d, v, n)).transpose()?;
        let y = self.wr(d, y, n)?;
        self.cur = d;
        self.nv[d].norm_hadamard(x, y_norm, y, n_tok, width, weight, eps, block, signs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gated_fold_impl(
        &mut self,
        x: View,
        gate: Option<View>,
        y: View,
        n_tok: usize,
        width: usize,
        block: usize,
        signs: Option<View>,
        head_norm: Option<(View, usize, f32)>,
        regroup: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        let d = self.pick(x)?;
        let n = n_tok * width * 4;
        let signs = self.rd_opt(d, signs, width * 4)?;
        let head_norm = match head_norm {
            Some((w, hd, eps)) => Some((self.rd(d, w, hd * 4)?, hd, eps)),
            None => None,
        };
        let gate = self.rd_opt(d, gate, n)?;
        // `x` is scratch for the op: read, then left unspecified on `d`
        let x = self.rw(d, x, n)?;
        let y = self.wr(d, y, n)?;
        self.cur = d;
        self.nv[d].gated_fold(x, gate, y, n_tok, width, block, signs, head_norm, regroup)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sigmoid_fold_impl(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_tok: usize, n_head: usize, hd: usize, block: usize, signs: Option<View>) -> Result<()> {
        if n_tok * n_head == 0 {
            return Ok(());
        }
        let d = self.pick(x)?;
        let n = n_tok * n_head * hd * 4;
        let signs = self.rd_opt(d, signs, n_head * hd * 4)?;
        let gate = self.rd(d, gate, ((n_tok * n_head - 1) * gate_stride + hd) * 4)?;
        let xi = self.rd(d, x, n)?;
        let yi = self.wr(d, y, n)?;
        self.cur = d;
        self.nv[d].sigmoid_fold(gate, gate_stride, xi, yi, n_tok, n_head, hd, block, signs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_gated_fold_impl(&mut self, w: &PtqMat, x: View, gate: View, up: View, y: View, n_tok: usize, block: usize, signs: Option<View>) -> Result<()> {
        let (d, wi) = self.mat(w)?;
        let n = n_tok * (w.rows / 2) * 4;
        let signs = self.rd_opt(d, signs, (w.rows / 2) * 4)?;
        let x = self.rd(d, x, n_tok * w.cols * 4)?;
        let (gate, up) = (self.wr(d, gate, n)?, self.wr(d, up, n)?);
        let y = self.wr(d, y, n)?;
        self.cur = d;
        self.nv[d].linear_gated_fold(&wi, x, gate, up, y, n_tok, block, signs)
    }

    pub(crate) fn gdn_in_impl(&mut self, a: &GdnIn) -> Result<()> {
        let (d, wi) = self.mat(a.w)?;
        let n = a.n_tok;
        let rows = a.conv_rows + a.pre.is_some() as usize;
        // inputs first, then the outputs; the convolution's rows are read
        // after `q` is declared written (they contain it)
        let mut dense = a.dense.to_vec();
        for o in dense.iter_mut() {
            o.w = self.rd(d, o.w, o.rows * a.e * o.dtype.size())?;
        }
        let kernel = self.rd(d, a.kernel, a.conv_dim * a.ks * 4)?;
        let pre = self.rd_opt(d, a.pre, a.conv_dim * 4)?;
        let x = self.rd(d, a.x, n * a.w.cols * 4)?;
        let h = self.rd(d, a.h, n * a.e * 4)?;
        let state = self.rw(d, a.state, a.conv_dim * a.ks.saturating_sub(1) * 4)?;
        let q = self.wr(d, a.q, n * a.conv_dim * 4)?;
        let conv_x = self.rd(d, a.conv_x, a.conv_rows * a.conv_dim * 4)?;
        let z = self.wr(d, a.z, n * (a.w.rows - a.conv_dim) * 4)?;
        let cv = self.wr(d, a.cv, rows * a.conv_dim * 4)?;
        for o in dense.iter_mut() {
            o.y = self.wr(d, o.y, n * o.rows * 4)?;
        }
        self.cur = d;
        self.nv[d].gdn_in(&GdnIn { w: &wi, dense: &dense, kernel, pre, x, h, state, q, conv_x, z, cv, ..*a })
    }
}
