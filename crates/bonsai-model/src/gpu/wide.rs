//! The wide draft-and-verify pass: `[token, draft 1, draft 2, draft 3]` in
//! one pass, two columns per replica.
//!
//! The two-token decode pass ([`super::draft`]) verifies one drafted token.
//! With a second copy of the weights (`Backend::replicas() == 2`) a second
//! device can verify two more in the same wall time: half A (columns 0-1)
//! runs on replica 0, half B (columns 2-3) on replica 1, layer by layer.
//! What half B needs of half A's columns travels with the backend's
//! mirrored buffers: the two K/V rows of an attention layer, the two raw
//! q/k/v rows and gate rows of a gated-delta-net layer.
//!
//! * **Recurrent state** exists once per replica (`state` and `state1`),
//!   advanced by the same folds, so neither device ever needs the other's
//!   3 MB delta-net memory. Half B replays half A's two tokens from their
//!   inputs: its recurrent ops run `lag + 4` rows where half A runs
//!   `lag + 2`, on a scratch copy of the state past the committed token.
//! * **Inputs of unfolded tokens** live in a ring per layer (`ring_q`,
//!   `ring_g`), so the accepted drafts of the last pass (`lag` of them) lie
//!   directly in front of this pass's rows and one launch covers both.
//! * Per token every op is the one-token op (same kernels, same k-chunking),
//!   so the logits and the state equal plain decoding bit for bit, on one
//!   device or two. On a backend without replicas both halves run on the one
//!   device: correct, and slower than the two-token pass (tests only).
//!
//! The model is in *wide mode* between [`GpuModel::enter_wide`] and
//! [`GpuModel::leave_wide`]; every other entry point leaves it first, which
//! folds the accepted drafts and restores the state at rest.

use bonsai_api::Logits;
use bonsai_gpu::{AttnArgs, Backend, Buf, GdnArgs, GdnSpecArgs, NormKind, View};

use super::draft::{HSrc, MtpScratch};
use super::{DevResult, GpuModel, Layer, Mixer, Run};
use crate::hparams::Hparams;

/// Rows per layer of the recurrent-input ring.
const RING: usize = 32;
/// Most drafted tokens per pass.
pub const MAX_DRAFTS: usize = 3;

/// Activation buffers of one half (two columns).
#[derive(Clone, Copy)]
struct Half {
    x: View,
    h: View,
    xh: View,
    z: View,
    rg: View,
    qf: View,
    k: View,
    kn: View,
    v: View,
    qn: View,
    ao: View,
    up: View,
    gate: View,
    /// `[MAX_DRAFTS + 4][conv_dim]`, `[..][value_dim]`: lag rows first
    cv: View,
    go: View,
}

pub(super) struct Wide {
    #[allow(dead_code)]
    arena: Buf,
    /// replica 1's recurrent state (layout of the model's `state`)
    state1: Buf,
    /// one delta-net memory: the state past the committed token
    scratch: Buf,
    /// per gdn layer `[RING][conv_dim]` raw q/k/v, `[RING][2 * nv]` gates
    ring_q: Buf,
    ring_g: Buf,
    half: [Half; 2],
    /// `[4][n_embd]`, `[4][n_vocab]`
    hfin: View,
    logits: View,
    ms: MtpScratch,
    conv_dim: usize,
    gate_w: usize,
    /// ring row of the first unfolded token, and how many there are
    base: usize,
    lag: usize,
    pub(super) active: bool,
    /// replica 1's state is behind the model's
    pub(super) stale1: bool,
    /// drafts of the last pass not yet accepted or rejected
    pending: Vec<u32>,
    /// position of the last pass's first token (none since entering)
    pass_p0: Option<usize>,
    /// row of `hfin` holding the hidden state of position `n_past - 1`
    h_row: usize,
    /// the replica half A runs on
    lead: usize,
}

impl Wide {
    pub(super) fn new<B: Backend>(be: &mut B, hp: &Hparams, state_bytes: usize) -> DevResult<Wide> {
        let (e, conv, value, attn, kv, ff) = (hp.n_embd, hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv(), hp.n_ff);
        let rows = MAX_DRAFTS + 4;
        let half_len = 3 * 2 * e + 2 * 2 * value + 2 * 2 * attn + 3 * 2 * kv + 2 * 2 * attn + 2 * 2 * ff + rows * (conv + value);
        let total = 2 * half_len + 4 * e + 4 * hp.n_vocab + 4 * 4 * e + 3 * 4 * kv;
        let arena = be.alloc(total * 4)?;
        let mut off = 0usize;
        let mut slot = |n: usize| {
            let v = arena.at_f32(off);
            off += n;
            v
        };
        let mut half = || Half {
            x: slot(2 * e),
            h: slot(2 * e),
            xh: slot(2 * e),
            z: slot(2 * value),
            rg: slot(2 * value),
            qf: slot(2 * 2 * attn),
            k: slot(2 * kv),
            kn: slot(2 * kv),
            v: slot(2 * kv),
            qn: slot(2 * attn),
            ao: slot(2 * attn),
            up: slot(2 * ff),
            gate: slot(2 * ff),
            cv: slot(rows * conv),
            go: slot(rows * value),
        };
        let half = [half(), half()];
        let (hfin, logits) = (slot(4 * e), slot(4 * hp.n_vocab));
        let ms = MtpScratch { e: slot(4 * e), hn: slot(4 * e), x: slot(4 * e), a: slot(4 * e), k: slot(4 * kv), kn: slot(4 * kv), v: slot(4 * kv) };
        debug_assert_eq!(off, total);
        let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
        let gate_w = 2 * hp.gdn_v_heads();
        Ok(Wide {
            arena,
            state1: be.alloc(state_bytes.max(4))?,
            scratch: be.alloc((hp.gdn_state_len() * 4).max(4))?,
            ring_q: be.alloc((n_gdn * RING * conv * 4).max(4))?,
            ring_g: be.alloc((n_gdn * RING * gate_w * 4).max(4))?,
            half,
            hfin,
            logits,
            ms,
            conv_dim: conv,
            gate_w,
            base: 0,
            lag: 0,
            active: false,
            stale1: true,
            pending: Vec::new(),
            pass_p0: None,
            h_row: 0,
            lead: 0,
        })
    }

    /// Ring rows `row..` of gdn layer `ig`: `(raw q/k/v, gates)`.
    fn ring(&self, ig: usize, row: usize) -> (View, View) {
        (self.ring_q.at_f32((ig * RING + row) * self.conv_dim), self.ring_g.at_f32((ig * RING + row) * self.gate_w))
    }

    /// Forget everything speculative; replica 1 has to be brought up again.
    pub(super) fn clear(&mut self) {
        self.active = false;
        self.stale1 = true;
        self.pending.clear();
        self.pass_p0 = None;
        self.base = 0;
        self.lag = 0;
        self.h_row = 0;
    }
}

/// What one half needs to know about the pass.
struct Cols {
    /// tokens in this half, and the column of its first
    n: usize,
    c0: usize,
    p0: usize,
    lag: usize,
    base: usize,
}

/// One layer for one half. `state` holds this replica's recurrent state.
#[allow(clippy::too_many_arguments)]
fn half_layer<B: Backend>(r: &mut Run<'_, '_, B>, hp: &Hparams, layer: &Layer, ig: usize, hf: &Half, c: &Cols, w: &Wide, state: Buf, rope: Buf) -> DevResult<()> {
    let n = c.n;
    let (e, n_ff, eps) = (hp.n_embd, hp.n_ff, hp.f_norm_rms_eps);
    let (conv_dim, value_dim) = (hp.gdn_conv_dim(), hp.gdn_value_dim());
    let (dd, nk, nv) = (hp.gdn_head_dim(), hp.gdn_k_heads(), hp.gdn_v_heads());
    let (attn_w, kv_w, hd, nh, nkv) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
    let pos = c.p0 + c.c0;
    match &layer.mixer {
        Mixer::Gdn(g) => {
            let (q0, g0) = w.ring(ig, c.base);
            let (new_q, new_g) = w.ring(ig, c.base + c.lag + c.c0);
            let (conv_state, s_state) = (View { buf: state, off: g.conv_state.off }, View { buf: state, off: g.s_state.off });
            let xin = r.norm_fold(hf.x, hf.h, hf.xh, true, e, layer.attn_norm, eps, g.qkvz.fold)?;
            r.be.linear_ptq1_0_split(&g.qkvz.w, xin, &[(conv_dim, new_q), (value_dim, hf.z)], n)?;
            r.be.linear_dense(g.alpha.w, g.alpha.dtype, 2 * nv, e, hf.h, new_g, n)?;
            // rows: the unfolded tokens, this pass's columns up to this half's
            let rows = c.lag + c.c0 + n;
            let fold = c.lag + 1;
            r.be.conv_silu_spec(None, q0, conv_state, g.conv, hf.cv, rows, conv_dim, hp.ssm_d_conv, fold)?;
            let gdn = GdnArgs { qkv: hf.cv, alpha: g0, beta: g0.add_f32(nv), dt_bias: g.dt_bias, a: g.a, state: s_state, out: hf.go, n_tok: rows, hk: nk, hv: nv, s: dd, eps };
            if c.c0 == 0 {
                r.be.gdn_delta_spec(&GdnSpecArgs { gdn, gate_stride: 2 * nv, pre: None, spec: n == 2 })?;
            } else {
                // fold what is committed, then run on from a copy of the state
                r.be.gdn_delta_spec(&GdnSpecArgs { gdn: GdnArgs { n_tok: fold, ..gdn }, gate_stride: 2 * nv, pre: None, spec: false })?;
                r.be.copy(s_state, w.scratch.into(), hp.gdn_state_len() * 4)?;
                let g1 = g0.add_f32(fold * 2 * nv);
                let rest = GdnArgs { qkv: hf.cv.add_f32(fold * conv_dim), alpha: g1, beta: g1.add_f32(nv), state: w.scratch.into(), out: hf.go.add_f32(fold * value_dim), n_tok: rows - fold, ..gdn };
                r.be.gdn_delta_spec(&GdnSpecArgs { gdn: rest, gate_stride: 2 * nv, pre: None, spec: false })?;
            }
            let go = hf.go.add_f32((c.lag + c.c0) * value_dim);
            let regroup = g.grouped.then_some((dd, nk, nv / nk));
            let xin = match g.out.fold {
                Some(f) => {
                    r.be.gated_fold(go, Some(hf.z), hf.rg, n, value_dim, f.block, f.signs, Some((g.norm, dd, eps)), regroup)?;
                    hf.rg
                }
                None => {
                    r.be.norm(NormKind::Rms, go, dd, go, n * nv, dd, Some(g.norm), eps)?;
                    r.be.silu_mul(hf.z, go, go, n * value_dim)?;
                    match regroup {
                        Some((hd, k, rep)) => {
                            r.be.regroup_heads(go, hf.rg, n, hd, k, rep)?;
                            hf.rg
                        }
                        None => go,
                    }
                }
            };
            r.be.linear_ptq1_0_add(&g.out.w, xin, hf.x, hf.x, n)?;
        }
        Mixer::Attn(a) => {
            let cs = rope.at_f32(pos * hp.n_rot);
            let xin = r.norm_fold(hf.x, hf.h, hf.xh, false, e, layer.attn_norm, eps, a.qkv.fold)?;
            r.be.linear_ptq1_0_split(&a.qkv.w, xin, &[(2 * attn_w, hf.qf), (kv_w, hf.k), (kv_w, hf.v)], n)?;
            r.be.norm(NormKind::Rms, hf.qf, 2 * hd, hf.qn, n * nh, hd, Some(a.q_norm), eps)?;
            r.be.norm(NormKind::Rms, hf.k, hd, hf.kn, n * nkv, hd, Some(a.k_norm), eps)?;
            r.be.rope(hf.qn, cs, n, nh, hd, hp.n_rot)?;
            r.be.rope(hf.kn, cs, n, nkv, hd, hp.n_rot)?;
            let row = pos * kv_w * 2;
            r.be.store_f16(hf.kn, View { buf: a.k_cache.buf, off: a.k_cache.off + row }, n * kv_w)?;
            r.be.store_f16(hf.v, View { buf: a.v_cache.buf, off: a.v_cache.off + row }, n * kv_w)?;
            let at = AttnArgs { q: hf.qn, k_cache: a.k_cache, v_cache: a.v_cache, out: hf.ao, n_tok: n, n_kv: pos + n, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
            r.be.attention_pair(&at)?;
            r.be.sigmoid_mul(hf.qf.add_f32(hd), 2 * hd, hf.ao, hf.ao, n * nh, hd)?;
            let xin = r.fold(a.out.fold, hf.ao, hf.ao, attn_w)?;
            r.be.linear_ptq1_0_add(&a.out.w, xin, hf.x, hf.x, n)?;
        }
    }
    let xin = r.norm_fold(hf.x, hf.h, hf.xh, false, e, layer.post_norm, eps, layer.gate_up.fold)?;
    r.be.linear_ptq1_0_split(&layer.gate_up.w, xin, &[(n_ff, hf.gate), (n_ff, hf.up)], n)?;
    match layer.down.fold {
        Some(f) => r.be.gated_fold(hf.up, Some(hf.gate), hf.up, n, n_ff, f.block, f.signs, None, None)?,
        None => r.be.silu_mul(hf.gate, hf.up, hf.up, n * n_ff)?,
    }
    r.be.linear_ptq1_0_add(&layer.down.w, hf.up, hf.x, hf.x, n)
}

impl<B: Backend> GpuModel<B> {
    /// Whether the wide pass can run: buffers allocated, a draft head, and
    /// gate matrices laid out for one launch.
    pub fn wide_drafts(&self) -> usize {
        if self.wide.is_some() && self.mtp.is_some() && self.dec.enabled {
            MAX_DRAFTS
        } else {
            0
        }
    }

    /// One wide pass of `tokens` (1..=4) at positions `n_past..`, the first
    /// committed and the others speculative. Queues everything.
    fn forward_wide(&mut self, tokens: &[u32]) -> DevResult<()> {
        let GpuModel { be, hp, layers, embd, host_embd, gguf, embd_fold, rope, out_norm, output, n_past, wide, state, .. } = self;
        let w = wide.as_ref().expect("caller checked");
        let (p0, e, eps) = (*n_past, hp.n_embd, hp.f_norm_rms_eps);
        let two = be.replicas() >= 2;
        let states = [*state, w.state1];
        let n_half = [tokens.len().min(2), tokens.len().saturating_sub(2)];
        let mut r = Run { be, prof: None, trace: None, n: 0 };
        let cols = |hi: usize| Cols { n: n_half[hi], c0: 2 * hi, p0, lag: w.lag, base: w.base };
        // half A runs on the replica that verified the last accepted token:
        // it holds every row written so far, so only half B fetches
        let lead = w.lead;
        let kv_w = hp.n_embd_kv();
        let since = w.pass_p0.unwrap_or(0);
        macro_rules! on {
            ($hi:expr) => {
                if two {
                    r.be.on_replica(Some(lead ^ $hi))?;
                }
                r.n = n_half[$hi];
            };
        }
        for hi in 0..2 {
            if n_half[hi] == 0 {
                continue;
            }
            on!(hi);
            let toks = &tokens[2 * hi..2 * hi + n_half[hi]];
            Self::embed_tokens(r.be, *embd, host_embd.as_ref(), gguf, e, toks, w.half[hi].x)?;
            if let Some(f) = embd_fold {
                r.be.hadamard(w.half[hi].x, w.half[hi].x, toks.len(), e, f.block, f.signs, true)?;
            }
        }
        let mut ig = 0usize;
        for layer in layers.iter() {
            for hi in 0..2 {
                if n_half[hi] == 0 {
                    continue;
                }
                on!(hi);
                if two && hi == 1 {
                    // what half A just wrote for this layer, and whatever of
                    // the last pass this replica has not seen: one copy each
                    match &layer.mixer {
                        Mixer::Gdn(_) => {
                            let (q, g) = w.ring(ig, w.base);
                            r.be.fetch(q, (w.lag + 2) * w.conv_dim * 4)?;
                            r.be.fetch(g, (w.lag + 2) * w.gate_w * 4)?;
                        }
                        Mixer::Attn(a) => {
                            let (row, n) = (since * kv_w * 2, (p0 + 2 - since) * kv_w * 2);
                            r.be.fetch(View { buf: a.k_cache.buf, off: a.k_cache.off + row }, n)?;
                            r.be.fetch(View { buf: a.v_cache.buf, off: a.v_cache.off + row }, n)?;
                        }
                    }
                }
                half_layer(&mut r, hp, layer, ig, &w.half[hi], &cols(hi), w, states[lead ^ hi], *rope)?;
            }
            ig += matches!(layer.mixer, Mixer::Gdn(_)) as usize;
        }
        for hi in 0..2 {
            if n_half[hi] == 0 {
                continue;
            }
            on!(hi);
            let hf = &w.half[hi];
            let xin = r.norm_fold(hf.x, w.hfin.add_f32(2 * hi * e), hf.xh, true, e, *out_norm, eps, output.fold)?;
            r.be.linear_ptq1_0(&output.w, xin, w.logits.add_f32(2 * hi * hp.n_vocab), n_half[hi])?;
        }
        if two {
            r.be.on_replica(None)?;
        }
        Ok(())
    }

    /// Fold the `lag` accepted drafts into both replicas' recurrent state.
    fn wide_fold(&mut self) -> DevResult<()> {
        let GpuModel { be, hp, layers, wide, state, .. } = self;
        let w = wide.as_mut().expect("caller checked");
        if w.lag == 0 {
            return Ok(());
        }
        let (conv_dim, nv, nk, dd) = (hp.gdn_conv_dim(), hp.gdn_v_heads(), hp.gdn_k_heads(), hp.gdn_head_dim());
        let two = be.replicas() >= 2;
        for (hi, st) in [*state, w.state1].into_iter().enumerate() {
            if two {
                be.on_replica(Some(hi))?;
            }
            let hf = &w.half[hi];
            let mut ig = 0usize;
            for layer in layers.iter() {
                let Mixer::Gdn(g) = &layer.mixer else { continue };
                let (q0, g0) = w.ring(ig, w.base);
                ig += 1;
                be.conv_silu_spec(None, q0, View { buf: st, off: g.conv_state.off }, g.conv, hf.cv, w.lag, conv_dim, hp.ssm_d_conv, w.lag)?;
                let gdn = GdnArgs { qkv: hf.cv, alpha: g0, beta: g0.add_f32(nv), dt_bias: g.dt_bias, a: g.a, state: View { buf: st, off: g.s_state.off }, out: hf.go, n_tok: w.lag, hk: nk, hv: nv, s: dd, eps: hp.f_norm_rms_eps };
                be.gdn_delta_spec(&GdnSpecArgs { gdn, gate_stride: 2 * nv, pre: None, spec: false })?;
            }
        }
        if two {
            be.on_replica(None)?;
        }
        w.base += w.lag;
        w.lag = 0;
        Ok(())
    }

    /// Move the unfolded rows to the front of the ring when the next pass
    /// would run off its end.
    fn wide_ring_room(&mut self) -> DevResult<()> {
        let GpuModel { be, hp, wide, .. } = self;
        let w = wide.as_mut().expect("caller checked");
        if w.base + w.lag + 4 <= RING {
            return Ok(());
        }
        if w.lag > 0 {
            let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
            for ig in 0..n_gdn {
                let ((qs, gs), (qd, gd)) = (w.ring(ig, w.base), w.ring(ig, 0));
                be.copy(qs, qd, w.lag * w.conv_dim * 4)?;
                be.copy(gs, gd, w.lag * w.gate_w * 4)?;
            }
        }
        w.base = 0;
        Ok(())
    }

    /// Enter wide mode from the state at rest.
    fn enter_wide(&mut self) -> DevResult<()> {
        if self.wide.as_ref().is_some_and(|w| w.active) {
            return Ok(());
        }
        self.flush()?;
        let bytes = self.plan.state;
        let state = self.state;
        let w = self.wide.as_mut().expect("caller checked");
        if w.stale1 {
            self.be.copy(state.into(), w.state1.into(), bytes)?;
            w.stale1 = false;
        }
        w.active = true;
        w.pass_p0 = None;
        w.pending.clear();
        w.base = 0;
        w.lag = 0;
        Ok(())
    }

    /// Back to the state at rest: reject what is pending, fold the accepted
    /// drafts on both replicas, write their draft-head rows, park the last
    /// hidden state. A no-op outside wide mode.
    pub(super) fn leave_wide(&mut self) -> DevResult<()> {
        if !self.wide.as_ref().is_some_and(|w| w.active) {
            return Ok(());
        }
        self.wide_reject();
        self.wide_fold()?;
        let w = self.wide.as_mut().unwrap();
        w.active = false;
        let (p0, hfin, h_row, ms) = (w.pass_p0.take(), w.hfin, w.h_row, w.ms);
        if let Some(p0) = p0 {
            let (np, e) = (self.n_past, self.hp.n_embd);
            if let Some(rows) = self.mtp.as_ref().map(|m| m.rows) {
                if rows < np {
                    if rows != p0 + 1 {
                        return Err(bonsai_gpu::Error::Shape(format!("draft head KV cache has {rows} rows, wide pass started at {p0}")));
                    }
                    let toks = self.history[p0 + 1..np].to_vec();
                    self.mtp_rows(&toks, p0 + 1, hfin, &ms, false, false)?;
                    let m = self.mtp.as_mut().unwrap();
                    m.rows = np;
                    m.ahead = None;
                }
                let dst = self.h_last_state();
                self.be.copy(hfin.add_f32(h_row * e), dst, e * 4)?;
            }
            self.dec.h_src = HSrc::State;
        }
        Ok(())
    }

    /// Up to `n` chained drafts for the tokens after `token` (which is about
    /// to be evaluated at `n_past`): the head's own hidden state stands in
    /// for the trunk's from the second step on, as in the original.
    pub(super) fn wide_draft(&mut self, token: u32, n: usize) -> Result<Vec<u32>, String> {
        if self.wide_drafts() == 0 {
            return Ok(Vec::new());
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        self.check_token(token)?;
        let n = n.min(MAX_DRAFTS).min(self.opts.n_ctx.saturating_sub(self.n_past + 1));
        if n == 0 {
            return Ok(Vec::new());
        }
        let run = |m: &mut Self| -> DevResult<Vec<u32>> {
            m.enter_wide()?;
            m.wide_reject();
            // the head's KV row at n_past is about to be (re)written for `token`
            m.check_snapshots(&[token]);
            let (np, nv) = (m.n_past, m.hp.n_vocab);
            let w = m.wide.as_ref().unwrap();
            let ms = w.ms;
            // rows of the drafts accepted in the last pass, then `token`'s
            let (mut toks, p_first, h) = match w.pass_p0 {
                Some(p0) => (m.history[p0 + 1..np].to_vec(), p0 + 1, w.hfin),
                None => (Vec::new(), np, m.h_last_state()),
            };
            toks.push(token);
            m.mtp_rows(&toks, p_first, h, &ms, true, true)?;
            let head = m.mtp.as_mut().unwrap();
            head.rows = np + 1;
            head.ahead = Some(token);
            let mut drafts = vec![m.be.argmax(m.dec.logits, nv)?];
            while drafts.len() < n {
                let (g, h) = (*drafts.last().unwrap(), m.dec.h);
                m.mtp_rows(&[g], np + drafts.len(), h, &ms, true, true)?;
                drafts.push(m.be.argmax(m.dec.logits, nv)?);
            }
            Ok(drafts)
        };
        run(self).map_err(|e| {
            self.poisoned = true;
            e.to_string()
        })
    }

    /// Evaluate `token` and the chain `drafts` (from [`wide_draft`] for this
    /// token) in one pass; the logits after `token`.
    ///
    /// [`wide_draft`]: Self::wide_draft
    pub(super) fn wide_eval(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        let ready = self.wide.as_ref().is_some_and(|w| w.active) && self.mtp.as_ref().is_some_and(|m| m.rows == self.n_past + 1 && m.ahead == Some(token));
        if !ready || drafts.is_empty() || drafts.len() > MAX_DRAFTS {
            return Err("wide pass: no draft step ran for this token".into());
        }
        self.check_token(token)?;
        drafts.iter().try_for_each(|d| self.check_token(*d))?;
        if self.n_past + 1 + drafts.len() > self.opts.n_ctx {
            return Err(format!("context overflow: {} tokens at position {} exceed n_ctx {}", 1 + drafts.len(), self.n_past, self.opts.n_ctx));
        }
        self.wide_reject();
        self.check_snapshots(&[token]);
        self.mtp.as_mut().unwrap().ahead = None;
        let mut toks = vec![token];
        toks.extend_from_slice(drafts);
        let run = |m: &mut Self| -> DevResult<()> {
            m.wide_ring_room()?;
            let w = m.wide.as_mut().unwrap();
            if w.lag >= 2 {
                // the other replica verified the last accepted token
                w.lead ^= 1;
            }
            m.forward_wide(&toks)
        };
        if let Err(e) = run(self) {
            self.poisoned = true;
            return Err(e.to_string());
        }
        let w = self.wide.as_mut().unwrap();
        // the first token is folded: the unfolded rows start behind it
        w.base += w.lag + 1;
        w.lag = 0;
        w.pending = drafts.to_vec();
        w.pass_p0 = Some(self.n_past);
        w.h_row = 0;
        let v = w.logits;
        self.n_past += 1;
        self.history.push(token);
        self.download_logits_at(v, k)
    }

    /// Commit the next pending draft; the logits after it.
    pub(super) fn wide_accept(&mut self, k: usize) -> Result<Logits, String> {
        let w = self.wide.as_mut().expect("caller checked");
        if w.pending.is_empty() {
            return Err("no speculative token is pending".into());
        }
        let draft = w.pending.remove(0);
        w.lag += 1;
        w.h_row += 1;
        let v = w.logits.add_f32(w.h_row * self.hp.n_vocab);
        self.check_snapshots(&[draft]);
        self.n_past += 1;
        self.history.push(draft);
        self.download_logits_at(v, k)
    }

    /// Drop the pending drafts: their KV rows are dirt until evaluated again.
    pub(super) fn wide_reject(&mut self) {
        let Some(w) = self.wide.as_mut() else { return };
        for i in 0..w.pending.len() {
            if !self.dec.dirty_rows.contains(&(self.n_past + i)) {
                self.dec.dirty_rows.push(self.n_past + i);
            }
        }
        w.pending.clear();
    }

    /// True while drafts of a wide pass await accept or reject.
    pub(super) fn wide_pending(&self) -> bool {
        self.wide.as_ref().is_some_and(|w| !w.pending.is_empty())
    }
}
