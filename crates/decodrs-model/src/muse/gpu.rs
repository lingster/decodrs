//! Device forward pass for `muse-glimmer` over any [`decodrs_gpu::Backend`].

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use decodrs_api::{Forward, Logits, SnapshotId};
use decodrs_gguf::GgufFile;
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{AttnArgs, Backend, Buf, NormKind, QLinear, QMat};

use super::hparams::MuseHparams;
use super::weights::{MuseLayerWeights, MuseWeights};
use crate::hparams::ModelError;
use crate::inkling::mat::Mat;
use crate::ops::rope_table;

/// Maximum tokens per single forward chunk (768 = 6 x 128 tokens gives 95%+
/// wave efficiency across all Muse-Glimmer matrices on 82-SM GPUs).
const MAX_CHUNK: usize = 768;

enum GateUp {
    /// Gate and up share the same format and scale: fused `[gate; up]` `QMat` for `linear_q_glu`.
    Fused(QMat),
    /// Mixed formats or differing scales: separate gate and up matrices.
    Split(QMat, QMat),
}

enum QkvGate {
    /// Q, K, V, Gate share format and scale: fused `[wq; wk; wv; wgate]` `QMat`.
    Fused(QMat),
    /// Mixed formats or scales: separate projections.
    Split(QMat, QMat, QMat, QMat),
}

struct DevLayer {
    attn_norm: Buf,
    attn_post_norm: Buf,
    qkv_gate: QkvGate,
    q_norm: Buf,
    k_norm: Buf,
    wo: QMat,
    ffn_norm: Buf,
    ffn_post_norm: Buf,
    gate_up: GateUp,
    down: QMat,
}

struct DevWeights {
    /// Kept in host mmap (saves ~710 MiB–1.3 GiB VRAM and supports any format).
    tok_embd: Mat,
    output_norm: Buf,
    output: QMat,
    layers: Vec<DevLayer>,
    /// Precomputed `(cos, sin)` pairs for positions `0..n_ctx` (`[n_ctx][head_dim]`).
    rope_swa: Buf,
    weight_bytes: usize,
}

struct Scratch {
    x: Buf,
    h: Buf,
    qkvg: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    gate: Buf,
    attn_out: Buf,
    o: Buf,
    act: Buf,
    logits: Buf,
}

struct Snapshot {
    n_past: usize,
    /// Per layer: `(k_bytes, v_bytes)` copied from device for positions `0..n_past`.
    kv: Vec<(Buf, Buf)>,
}

fn dev(e: decodrs_gpu::Error) -> ModelError {
    ModelError::Device(e.to_string())
}

fn load_qmat<B: Backend>(be: &mut B, m: &Mat) -> Result<QMat, ModelError> {
    let fmt = QFmt::from_ggml(m.ggml_type()).ok_or_else(|| {
        ModelError::Unsupported(format!(
            "{}: ggml type {} has no QMat kernel",
            m.name(),
            m.ggml_type()
        ))
    })?;
    let sc = (m.scale != 1.0).then_some(m.scale);
    let sc_slice = sc.as_ref().map(std::slice::from_ref);
    be.load_qmat(fmt, m.tensor_bytes(), m.n_out, m.n_in, 1, sc_slice)
        .map_err(dev)
}

fn load_layer<B: Backend>(
    be: &mut B,
    l: &MuseLayerWeights,
    weight_bytes: &mut usize,
) -> Result<DevLayer, ModelError> {
    let add_bytes = |wb: &mut usize, m: &Mat| {
        *wb += m.tensor_bytes().len();
    };
    for m in [&l.wq, &l.wk, &l.wv, &l.wgate, &l.wo, &l.gate, &l.up, &l.down] {
        add_bytes(weight_bytes, m);
    }
    let gate_up = if l.gate.ggml_type() == l.up.ggml_type() && l.gate.scale == l.up.scale {
        let fmt = QFmt::from_ggml(l.gate.ggml_type()).ok_or_else(|| {
            ModelError::Unsupported(format!(
                "{}: ggml type {} has no QMat kernel",
                l.gate.name(),
                l.gate.ggml_type()
            ))
        })?;
        let sc = (l.gate.scale != 1.0).then_some(l.gate.scale);
        let sc_slice = sc.as_ref().map(std::slice::from_ref);
        let qm = be
            .load_qmat_glu_scaled(
                fmt,
                l.gate.tensor_bytes(),
                l.up.tensor_bytes(),
                l.gate.n_out,
                l.gate.n_in,
                1,
                sc_slice,
            )
            .map_err(dev)?;
        GateUp::Fused(qm)
    } else {
        GateUp::Split(load_qmat(be, &l.gate)?, load_qmat(be, &l.up)?)
    };
    let qkv_gate = if l.wq.ggml_type() == l.wk.ggml_type()
        && l.wq.ggml_type() == l.wv.ggml_type()
        && l.wq.ggml_type() == l.wgate.ggml_type()
        && l.wq.scale == l.wk.scale
        && l.wq.scale == l.wv.scale
        && l.wq.scale == l.wgate.scale
    {
        let fmt = QFmt::from_ggml(l.wq.ggml_type()).ok_or_else(|| {
            ModelError::Unsupported(format!(
                "{}: ggml type {} has no QMat kernel",
                l.wq.name(),
                l.wq.ggml_type()
            ))
        })?;
        let mut cat = Vec::with_capacity(
            l.wq.tensor_bytes().len()
                + l.wk.tensor_bytes().len()
                + l.wv.tensor_bytes().len()
                + l.wgate.tensor_bytes().len(),
        );
        cat.extend_from_slice(l.wq.tensor_bytes());
        cat.extend_from_slice(l.wk.tensor_bytes());
        cat.extend_from_slice(l.wv.tensor_bytes());
        cat.extend_from_slice(l.wgate.tensor_bytes());
        let rows = l.wq.n_out + l.wk.n_out + l.wv.n_out + l.wgate.n_out;
        let sc = (l.wq.scale != 1.0).then_some(l.wq.scale);
        let sc_slice = sc.as_ref().map(std::slice::from_ref);
        QkvGate::Fused(be.load_qmat(fmt, &cat, rows, l.wq.n_in, 1, sc_slice).map_err(dev)?)
    } else {
        QkvGate::Split(
            load_qmat(be, &l.wq)?,
            load_qmat(be, &l.wk)?,
            load_qmat(be, &l.wv)?,
            load_qmat(be, &l.wgate)?,
        )
    };
    Ok(DevLayer {
        attn_norm: be.alloc_f32(&l.attn_norm).map_err(dev)?,
        attn_post_norm: be.alloc_f32(&l.attn_post_norm).map_err(dev)?,
        qkv_gate,
        q_norm: be.alloc_f32(&l.q_norm).map_err(dev)?,
        k_norm: be.alloc_f32(&l.k_norm).map_err(dev)?,
        wo: load_qmat(be, &l.wo)?,
        ffn_norm: be.alloc_f32(&l.ffn_norm).map_err(dev)?,
        ffn_post_norm: be.alloc_f32(&l.ffn_post_norm).map_err(dev)?,
        gate_up,
        down: load_qmat(be, &l.down)?,
    })
}

pub struct MuseGpu<B: Backend> {
    be: B,
    hp: MuseHparams,
    w: DevWeights,
    a: Scratch,
    /// Per layer: `(k_cache, v_cache)`, each `[n_ctx, n_head_kv * head_dim]` f16.
    kv: Vec<(Buf, Buf)>,
    n_ctx: usize,
    n_past: usize,
    emb_host: Vec<f32>,
    snaps: HashMap<SnapshotId, Snapshot>,
    next_id: SnapshotId,
}

impl<B: Backend> MuseGpu<B> {
    pub fn load(path: impl AsRef<Path>, be: B, n_ctx: usize) -> Result<Self, ModelError> {
        let g = Arc::new(GgufFile::open(path.as_ref())?);
        let hp = MuseHparams::from_gguf(&g)?;
        let w = MuseWeights::load(&g, &hp)?;
        Self::new(be, hp, w, n_ctx)
    }

    pub fn new(mut be: B, hp: MuseHparams, w: MuseWeights, n_ctx: usize) -> Result<Self, ModelError> {
        if n_ctx == 0 {
            return Err(ModelError::Unsupported("n_ctx must be >= 1".into()));
        }
        let mut weight_bytes = w.output.tensor_bytes().len();
        let output_norm = be.alloc_f32(&w.output_norm).map_err(dev)?;
        let output = load_qmat(&mut be, &w.output)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for l in &w.layers {
            layers.push(load_layer(&mut be, l, &mut weight_bytes)?);
        }

        let mut table = Vec::with_capacity(n_ctx * hp.head_dim);
        for p in 0..n_ctx {
            for (c, s) in rope_table(p, hp.head_dim, hp.rope_freq_base_swa) {
                table.push(c);
                table.push(s);
            }
        }
        let rope_swa = be.alloc_f32(&table).map_err(dev)?;

        let dw = DevWeights {
            tok_embd: w.tok_embd,
            output_norm,
            output,
            layers,
            rope_swa,
            weight_bytes,
        };

        let chunk = MAX_CHUNK.min(n_ctx);
        let (ne, nq, nkv, nff) = (hp.n_embd, hp.n_embd_q(), hp.n_embd_kv(), hp.n_ff);
        let any_split = dw.layers.iter().any(|l| matches!(l.gate_up, GateUp::Split(..)));
        let act_mult = if any_split { 2 } else { 1 };
        let a = Scratch {
            x: be.alloc(chunk * ne * 4).map_err(dev)?,
            h: be.alloc(chunk * ne * 4).map_err(dev)?,
            qkvg: be.alloc(chunk * (2 * nq + 2 * nkv) * 4).map_err(dev)?,
            q: be.alloc(chunk * nq * 4).map_err(dev)?,
            k: be.alloc(chunk * nkv * 4).map_err(dev)?,
            v: be.alloc(chunk * nkv * 4).map_err(dev)?,
            gate: be.alloc(chunk * nq * 4).map_err(dev)?,
            attn_out: be.alloc(chunk * nq * 4).map_err(dev)?,
            o: be.alloc(chunk * ne * 4).map_err(dev)?,
            act: be.alloc(act_mult * chunk * nff * 4).map_err(dev)?,
            logits: be.alloc(hp.n_vocab * 4).map_err(dev)?,
        };

        let kv_bytes = n_ctx * nkv * 2;
        let mut kv = Vec::with_capacity(hp.n_layer);
        for _ in 0..hp.n_layer {
            let kb = be.alloc(kv_bytes).map_err(dev)?;
            let vb = be.alloc(kv_bytes).map_err(dev)?;
            kv.push((kb, vb));
        }

        Ok(MuseGpu {
            be,
            hp,
            w: dw,
            a,
            kv,
            n_ctx,
            n_past: 0,
            emb_host: Vec::new(),
            snaps: HashMap::new(),
            next_id: 1,
        })
    }

    pub fn hparams(&self) -> &MuseHparams {
        &self.hp
    }

    pub fn weight_bytes(&self) -> usize {
        self.w.weight_bytes
    }

    pub fn kv_bytes(&self) -> usize {
        self.hp.n_layer * 2 * self.n_ctx * self.hp.n_embd_kv() * 2
    }

    pub fn backend(&mut self) -> &mut B {
        &mut self.be
    }

    /// Run one chunk (`nt <= MAX_CHUNK`), advancing `n_past` by `nt`.
    /// When `want_logits` is true, computes the final norm, `output` projection,
    /// and `logit_softcap` for the last token into `self.a.logits`.
    fn run_chunk(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), String> {
        let nt = tokens.len();
        let (ne, nkv, nh, nkv_h, hd) = (
            self.hp.n_embd,
            self.hp.n_embd_kv(),
            self.hp.n_head,
            self.hp.n_head_kv,
            self.hp.head_dim,
        );
        let eps = self.hp.f_norm_rms_eps;
        let post_eps = self.hp.post_norm_eps;
        let scale = 1.0 / (hd as f32).sqrt();

        // Decode token embeddings from host mmap and upload [nt, ne] f32.
        self.emb_host.resize(nt * ne, 0.0);
        for (row, &tok) in self.emb_host.chunks_exact_mut(ne).zip(tokens) {
            self.w.tok_embd.decode_row(tok as usize, row);
        }
        let de = |e: decodrs_gpu::Error| e.to_string();
        self.be.upload_f32(self.a.x.into(), &self.emb_host).map_err(de)?;
        // Embedding RMSNorm (no weight)
        self.be
            .norm(NormKind::Rms, self.a.x.into(), ne, self.a.x.into(), nt, ne, None, eps)
            .map_err(de)?;

        let kv_row_bytes = nkv * 2;
        let kv_off = self.n_past * kv_row_bytes;
        let new_n_kv = self.n_past + nt;
        let cs = self.w.rope_swa.at_f32(self.n_past * hd);
        // Pause CUDA graph replay for multi-token prefill chunks; keep it active for decode (nt == 1).
        self.be.set_replay_paused(nt > 1).map_err(de)?;

        // Initial pre-attention RMSNorm for layer 0 (subsequent layers fuse into previous muse_rms_add_norm)
        if !self.w.layers.is_empty() {
            self.be
                .norm(NormKind::Rms, self.a.x.into(), ne, self.a.h.into(), nt, ne, Some(self.w.layers[0].attn_norm.into()), eps)
                .map_err(de)?;
        }

        for il in 0..self.hp.n_layer {
            let lw = &self.w.layers[il];
            let (kc, vc) = self.kv[il];

            // Q, K, V, Gate projections + fused QK-norm + optional NORM RoPE + f16 K/V cache append
            let is_swa = self.hp.is_swa[il];
            let nq = self.hp.n_embd_q();
            let (q_view, g_view) = match &lw.qkv_gate {
                QkvGate::Fused(qkvg) => {
                    self.be.linear_q(qkvg, self.a.h.into(), self.a.qkvg.into(), nt).map_err(de)?;
                    if nt == 1 {
                        // nt == 1: [q, k, v, gate] is already contiguous in a.qkvg (zero copy)
                        let qv = self.a.qkvg.at_f32(0);
                        let kv = self.a.qkvg.at_f32(nq);
                        let vv = self.a.qkvg.at_f32(nq + nkv);
                        let gv = self.a.qkvg.at_f32(nq + 2 * nkv);
                        self.be
                            .muse_attn_prep(
                                qv,
                                kv,
                                vv,
                                lw.q_norm.into(),
                                lw.k_norm.into(),
                                cs,
                                kc.at(kv_off),
                                vc.at(kv_off),
                                1,
                                nh,
                                nkv_h,
                                hd,
                                eps,
                                is_swa,
                            )
                            .map_err(de)?;
                        (qv, gv)
                    } else {
                        self.be
                            .muse_qkvg_prep(
                                self.a.qkvg.into(),
                                self.a.q.into(),
                                self.a.k.into(),
                                self.a.v.into(),
                                self.a.gate.into(),
                                lw.q_norm.into(),
                                lw.k_norm.into(),
                                cs,
                                kc.at(kv_off),
                                vc.at(kv_off),
                                nt,
                                nh,
                                nkv_h,
                                hd,
                                eps,
                                is_swa,
                            )
                            .map_err(de)?;
                        (self.a.q.into(), self.a.gate.into())
                    }
                }
                QkvGate::Split(wq, wk, wv, wgate) => {
                    let ops = [
                        QLinear { w: *wq, x: self.a.h.into(), y: self.a.q.into() },
                        QLinear { w: *wk, x: self.a.h.into(), y: self.a.k.into() },
                        QLinear { w: *wv, x: self.a.h.into(), y: self.a.v.into() },
                        QLinear { w: *wgate, x: self.a.h.into(), y: self.a.gate.into() },
                    ];
                    self.be.linear_q_many(&ops, nt).map_err(de)?;
                    self.be
                        .muse_attn_prep(
                            self.a.q.into(),
                            self.a.k.into(),
                            self.a.v.into(),
                            lw.q_norm.into(),
                            lw.k_norm.into(),
                            cs,
                            kc.at(kv_off),
                            vc.at(kv_off),
                            nt,
                            nh,
                            nkv_h,
                            hd,
                            eps,
                            is_swa,
                        )
                        .map_err(de)?;
                    (self.a.q.into(), self.a.gate.into())
                }
            };

            // SDPA (causal + optional SWA) + fused sigmoid(gate)
            let swa = if is_swa { self.hp.n_swa } else { 0 };
            self.be
                .attention_swa_gated(
                    &AttnArgs {
                        q: q_view,
                        k_cache: kc.into(),
                        v_cache: vc.into(),
                        out: self.a.attn_out.into(),
                        n_tok: nt,
                        n_kv: new_n_kv,
                        n_head: nh,
                        n_head_kv: nkv_h,
                        hd,
                        scale,
                    },
                    swa,
                    Some(g_view),
                )
                .map_err(de)?;

            // Output projection + fused post-attention RMSNorm (1e-8) + residual add + pre-FFN RMSNorm
            self.be.linear_q(&lw.wo, self.a.attn_out.into(), self.a.o.into(), nt).map_err(de)?;
            self.be
                .muse_rms_add_norm(
                    self.a.o.into(),
                    lw.attn_post_norm.into(),
                    self.a.x.into(),
                    lw.ffn_norm.into(),
                    self.a.h.into(),
                    nt,
                    ne,
                    post_eps,
                    eps,
                )
                .map_err(de)?;

            // SwiGLU FFN
            match &lw.gate_up {
                GateUp::Fused(gu) => {
                    self.be.linear_q_glu(gu, self.a.h.into(), self.a.act.into(), nt).map_err(de)?;
                    self.be.linear_q(&lw.down, self.a.act.into(), self.a.o.into(), nt).map_err(de)?;
                }
                GateUp::Split(g, u) => {
                    self.be
                        .linear_q_glu_down(g, u, &lw.down, self.a.h.into(), self.a.act.into(), self.a.o.into(), nt)
                        .map_err(de)?;
                }
            }

            // Fused post-FFN RMSNorm (1e-8) + residual add (+ next layer's attn_norm or output_norm)
            if il + 1 < self.hp.n_layer {
                let next_w = self.w.layers[il + 1].attn_norm;
                self.be
                    .muse_rms_add_norm(
                        self.a.o.into(),
                        lw.ffn_post_norm.into(),
                        self.a.x.into(),
                        next_w.into(),
                        self.a.h.into(),
                        nt,
                        ne,
                        post_eps,
                        eps,
                    )
                    .map_err(de)?;
            } else if want_logits && nt == 1 {
                self.be
                    .muse_rms_add_norm(
                        self.a.o.into(),
                        lw.ffn_post_norm.into(),
                        self.a.x.into(),
                        self.w.output_norm.into(),
                        self.a.h.into(),
                        1,
                        ne,
                        post_eps,
                        eps,
                    )
                    .map_err(de)?;
            } else {
                self.be
                    .muse_rms_add(self.a.o.into(), lw.ffn_post_norm.into(), self.a.x.into(), nt, ne, post_eps)
                    .map_err(de)?;
            }
        }

        self.n_past = new_n_kv;

        if want_logits {
            if nt > 1 || self.w.layers.is_empty() {
                let last_x = self.a.x.at_f32((nt - 1) * ne);
                self.be
                    .norm(NormKind::Rms, last_x, ne, self.a.h.into(), 1, ne, Some(self.w.output_norm.into()), eps)
                    .map_err(de)?;
            }
            self.be.linear_q(&self.w.output, self.a.h.into(), self.a.logits.into(), 1).map_err(de)?;
            self.be
                .logit_softcap(
                    self.a.logits.into(),
                    self.hp.n_vocab,
                    self.hp.f_logit_scale,
                    self.hp.f_final_logit_softcapping,
                )
                .map_err(de)?;
        }
        Ok(())
    }

    fn eval_inner(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("eval: empty batch".into());
        }
        if self.n_past + tokens.len() > self.n_ctx {
            return Err(format!(
                "eval: {} + {} tokens exceeds n_ctx {}",
                self.n_past,
                tokens.len(),
                self.n_ctx
            ));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.hp.n_vocab) {
            return Err(format!("eval: token id {t} out of range"));
        }
        let mut off = 0;
        while off < tokens.len() {
            let end = (off + MAX_CHUNK).min(tokens.len());
            let last = end == tokens.len();
            self.run_chunk(&tokens[off..end], last)?;
            off = end;
        }
        Ok(())
    }
}

impl<B: Backend + Send> Forward for MuseGpu<B> {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn n_vocab(&self) -> usize {
        self.hp.n_vocab
    }

    fn n_past(&self) -> usize {
        self.n_past
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.eval_inner(tokens)?;
        self.be
            .download_f32(self.a.logits.into(), self.hp.n_vocab)
            .map_err(|e| e.to_string())
    }

    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.eval_inner(tokens)?;
        if k > 0 && k < self.hp.n_vocab {
            let c = self
                .be
                .top_candidates(self.a.logits.into(), self.hp.n_vocab, k)
                .map_err(|e| e.to_string())?;
            Ok(Logits::Sparse(c))
        } else {
            let all = self
                .be
                .download_f32(self.a.logits.into(), self.hp.n_vocab)
                .map_err(|e| e.to_string())?;
            Ok(Logits::Dense(all))
        }
    }

    fn reset(&mut self) {
        self.n_past = 0;
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        let bytes = self.n_past * self.hp.n_embd_kv() * 2;
        let mut kv_copy = Vec::with_capacity(self.hp.n_layer);
        if bytes > 0 {
            for &(kc, vc) in &self.kv {
                let kb = self.be.alloc(bytes).map_err(|e| e.to_string())?;
                let vb = match self.be.alloc(bytes) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = self.be.free(kb);
                        for (ok, ov) in kv_copy {
                            let _ = self.be.free(ok);
                            let _ = self.be.free(ov);
                        }
                        return Err(e.to_string());
                    }
                };
                self.be.copy(kc.into(), kb.into(), bytes).map_err(|e| e.to_string())?;
                self.be.copy(vc.into(), vb.into(), bytes).map_err(|e| e.to_string())?;
                kv_copy.push((kb, vb));
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        self.snaps.insert(id, Snapshot { n_past: self.n_past, kv: kv_copy });
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        let snap = self
            .snaps
            .get(&id)
            .ok_or_else(|| format!("restore: unknown snapshot {id}"))?;
        let bytes = snap.n_past * self.hp.n_embd_kv() * 2;
        if bytes > 0 {
            for (&(sk, sv), &(dk, dv)) in snap.kv.iter().zip(&self.kv) {
                self.be.copy(sk.into(), dk.into(), bytes).map_err(|e| e.to_string())?;
                self.be.copy(sv.into(), dv.into(), bytes).map_err(|e| e.to_string())?;
            }
        }
        self.n_past = snap.n_past;
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        if let Some(snap) = self.snaps.remove(&id) {
            for (k, v) in snap.kv {
                let _ = self.be.free(k);
                let _ = self.be.free(v);
            }
        }
    }

    fn max_drafts(&self) -> usize {
        0
    }
}
