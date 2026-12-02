//! The Gemma 4 CPU reference forward pass. The math is specified in the
//! module docs ([`crate::gemma4`]); this file is a direct transcription.

use std::path::Path;

use bonsai_gguf::{ggml_type, quant, type_block, GgufFile, TensorInfo};
use rayon::prelude::*;

use super::hparams::Gemma4Hparams;
use crate::hparams::ModelError;
use crate::ops;

/// One intermediate activation handed to a trace callback.
pub struct Gemma4Trace<'a> {
    /// Layer index, or `None` for model-level tensors.
    pub layer: Option<usize>,
    /// Checkpoint name (llama.cpp's `cb()` name); see the module docs.
    pub name: &'static str,
    /// Tokens in this call; `data.len() / n_tokens` is the row width.
    pub n_tokens: usize,
    /// `[n_tokens][width]`, token-major.
    pub data: &'a [f32],
}

/// A bias-free linear layer `y = W x` whose weight stays in its on-disk
/// format (Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16 or F32) in the mmap and is
/// decoded row block by row block on every use.
struct Linear {
    info: TensorInfo,
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
}

fn decode_rows(ty: u32, bytes: &[u8], out: &mut [f32]) {
    match ty {
        ggml_type::Q4_K => quant::dequantize_q4_k(bytes, out),
        ggml_type::Q5_K => quant::dequantize_q5_k(bytes, out),
        ggml_type::Q6_K => quant::dequantize_q6_k(bytes, out),
        ggml_type::Q8_0 => quant::dequantize_q8_0(bytes, out),
        ggml_type::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        ggml_type::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        ggml_type::BF16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = quant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        other => unreachable!("type {other} was rejected at load"),
    }
}

impl Linear {
    fn new(g: &GgufFile, name: &str, n_in: usize, n_out: usize) -> Result<Self, ModelError> {
        let t = g
            .tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.into()))?;
        if t.dims != [n_in as u64, n_out as u64] {
            return Err(ModelError::Unsupported(format!(
                "{name}: dims {:?}, expected [{n_in}, {n_out}]",
                t.dims
            )));
        }
        use ggml_type::*;
        if ![Q4_K, Q5_K, Q6_K, Q8_0, F32, F16, BF16].contains(&t.ggml_type) {
            return Err(ModelError::Unsupported(format!(
                "{name}: weight type {} not supported by the CPU reference",
                bonsai_gguf::type_name(t.ggml_type)
            )));
        }
        let (blk, blk_bytes) = type_block(t.ggml_type).unwrap();
        if !(n_in as u64).is_multiple_of(blk) {
            return Err(ModelError::Unsupported(format!(
                "{name}: row length {n_in} not a multiple of the block size {blk}"
            )));
        }
        Ok(Linear {
            info: t.clone(),
            n_in,
            n_out,
            row_bytes: (n_in as u64 / blk * blk_bytes) as usize,
        })
    }

    /// `x`: `[n_tok][n_in]` -> `[n_tok][n_out]`.
    fn apply(&self, g: &GgufFile, x: &[f32], n_tok: usize) -> Vec<f32> {
        let ty = self.info.ggml_type;
        ops::dequant_matmul(
            g.tensor_bytes(&self.info),
            self.row_bytes,
            self.n_in,
            self.n_out,
            x,
            n_tok,
            &|b, o| decode_rows(ty, b, o),
        )
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Linear,
    wk: Linear,
    /// `None`: V is the K projection (full layers of this file).
    wv: Option<Linear>,
    wo: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
    post_ffw_norm: Vec<f32>,
    /// `layer_output_scale.weight` (1.0 if absent).
    out_scale: f32,
    /// RoPE `(cos, sin)` is computed from this per pair: `theta_i =
    /// pos * base^(-2i/n_rot) / freq_factor[i]`.
    freq_factors: Option<Vec<f32>>,
}

/// One layer's attention cache.
#[derive(Clone, Debug, PartialEq)]
pub struct KvCache {
    /// Position of the first row held (`> 0` once a sliding-window layer
    /// has dropped rows that no future query can see).
    pub pos0: usize,
    /// Keys after `attn_k_norm` and RoPE: `[rows][n_head_kv][head_dim]`.
    pub k: Vec<f32>,
    /// Values after the weightless RMS norm (no RoPE): `[rows][n_head_kv][head_dim]`.
    pub v: Vec<f32>,
}

/// Everything that persists between `eval` calls of one sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4State {
    /// Tokens evaluated so far = position of the next token.
    pub n_past: usize,
    /// One cache per layer.
    pub layers: Vec<KvCache>,
}

/// The Gemma 4 model: hparams plus weights borrowed from the mmapped GGUF.
pub struct Gemma4Model {
    gguf: GgufFile,
    hp: Gemma4Hparams,
    tok_embd: TensorInfo,
    /// The LM head: `output.weight`, or `token_embd.weight` when absent (tied).
    output: Linear,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    kv_f16: bool,
    act_q8: Option<usize>,
}

fn emit(
    trace: &mut dyn FnMut(Gemma4Trace<'_>),
    layer: Option<usize>,
    name: &'static str,
    n_tokens: usize,
    data: &[f32],
) {
    trace(Gemma4Trace {
        layer,
        name,
        n_tokens,
        data,
    });
}

/// RMS norm without a weight: `x / sqrt(mean(x^2) + eps)` over groups of `n`.
fn rms_norm_plain(x: &[f32], n: usize, eps: f32) -> Vec<f32> {
    ops::rms_norm(x, &vec![1.0; n], eps)
}

/// `(cos, sin)` per rotated pair at position `pos`, computed in f64:
/// `theta_i = pos * base^(-2i/n_rot) / ff[i]`.
fn rope_table(pos: usize, n_rot: usize, base: f32, ff: Option<&[f32]>) -> Vec<(f32, f32)> {
    (0..n_rot / 2)
        .map(|i| {
            let f = ff.map_or(1.0, |f| f[i] as f64);
            let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64) / f;
            (theta.cos() as f32, theta.sin() as f32)
        })
        .collect()
}

impl Gemma4Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path.as_ref())?;
        let hp = Gemma4Hparams::from_gguf(&gguf)?;
        let n_embd = hp.n_embd;

        let vec_f32 = |name: &str, len: usize| -> Result<Vec<f32>, ModelError> {
            let t = gguf
                .tensor(name)
                .ok_or_else(|| ModelError::MissingTensor(name.into()))?;
            if t.n_elements() as usize != len {
                return Err(ModelError::Unsupported(format!(
                    "{name}: {} elements, expected {len}",
                    t.n_elements()
                )));
            }
            Ok(gguf.dequantize_f32(t)?)
        };

        let tok_embd = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?
            .clone();
        let output = if gguf.tensor("output.weight").is_some() {
            Linear::new(&gguf, "output.weight", n_embd, hp.n_vocab)?
        } else {
            Linear::new(&gguf, "token_embd.weight", n_embd, hp.n_vocab)?
        };
        // one shared `rope_freqs.weight` (llama.cpp duplicates it into every
        // full layer); a per-layer `blk.N.rope_freqs.weight` would win
        let global_ff = gguf.tensor("rope_freqs.weight").map(|t| t.name.clone());

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}");
            let hd = hp.head_dim(il);
            let (n_q, n_kv, n_ff) = (hp.n_embd_q(il), hp.n_embd_kv(il), hp.n_ff[il]);
            let wv = if gguf.tensor(&n("attn_v.weight")).is_some() {
                Some(Linear::new(&gguf, &n("attn_v.weight"), n_embd, n_kv)?)
            } else {
                None
            };
            let freq_factors = if hp.is_swa(il) {
                None
            } else {
                let name = if gguf.tensor(&n("rope_freqs.weight")).is_some() {
                    Some(n("rope_freqs.weight"))
                } else {
                    global_ff.clone()
                };
                match name {
                    Some(name) => Some(vec_f32(&name, hp.n_rot(il) / 2)?),
                    None => None,
                }
            };
            let out_scale = match gguf.tensor(&n("layer_output_scale.weight")) {
                Some(_) => vec_f32(&n("layer_output_scale.weight"), 1)?[0],
                None => 1.0,
            };
            layers.push(Layer {
                attn_norm: vec_f32(&n("attn_norm.weight"), n_embd)?,
                wq: Linear::new(&gguf, &n("attn_q.weight"), n_embd, n_q)?,
                wk: Linear::new(&gguf, &n("attn_k.weight"), n_embd, n_kv)?,
                wv,
                wo: Linear::new(&gguf, &n("attn_output.weight"), n_q, n_embd)?,
                q_norm: vec_f32(&n("attn_q_norm.weight"), hd)?,
                k_norm: vec_f32(&n("attn_k_norm.weight"), hd)?,
                post_attn_norm: vec_f32(&n("post_attention_norm.weight"), n_embd)?,
                ffn_norm: vec_f32(&n("ffn_norm.weight"), n_embd)?,
                ffn_gate: Linear::new(&gguf, &n("ffn_gate.weight"), n_embd, n_ff)?,
                ffn_up: Linear::new(&gguf, &n("ffn_up.weight"), n_embd, n_ff)?,
                ffn_down: Linear::new(&gguf, &n("ffn_down.weight"), n_ff, n_embd)?,
                post_ffw_norm: vec_f32(&n("post_ffw_norm.weight"), n_embd)?,
                out_scale,
                freq_factors,
            });
        }
        let output_norm = vec_f32("output_norm.weight", n_embd)?;

        Ok(Self {
            gguf,
            hp,
            tok_embd,
            output,
            output_norm,
            layers,
            kv_f16: false,
            act_q8: None,
        })
    }

    pub fn hparams(&self) -> &Gemma4Hparams {
        &self.hp
    }

    /// The underlying GGUF (metadata, raw tensors).
    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Round every K and V row to f16 as it enters the cache, like the
    /// reference's default f16 cache. Off by default (the oracle is f32).
    pub fn set_kv_f16(&mut self, on: bool) {
        self.kv_f16 = on;
    }

    pub fn kv_f16(&self) -> bool {
        self.kv_f16
    }

    /// Diagnostic only: round the activation in front of every mat-mul to
    /// 8 bits per element with one scale per `block` values
    /// (`x' = round(x * 127 / amax) * amax / 127`), the kind of rounding the
    /// reference backends apply (Q8_K, block 256, on ggml-CPU; q8_1, block
    /// 32, on CUDA). `None` (the default) is exact f32. Used to measure how
    /// sensitive the model is to that noise; see the module docs.
    pub fn set_act_q8(&mut self, block: Option<usize>) {
        self.act_q8 = block;
    }

    /// `lin(x)`, through the optional activation rounding.
    fn mm(&self, lin: &Linear, x: &[f32], n_tok: usize) -> Vec<f32> {
        match self.act_q8 {
            None => lin.apply(&self.gguf, x, n_tok),
            Some(b) => {
                let mut xq = x.to_vec();
                for blk in xq.chunks_mut(b) {
                    let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    if amax > 0.0 {
                        let (id, d) = (127.0 / amax, amax / 127.0);
                        blk.iter_mut().for_each(|v| *v = (*v * id).round() * d);
                    }
                }
                lin.apply(&self.gguf, &xq, n_tok)
            }
        }
    }

    /// `layer_output_scale` of layer `il`.
    pub fn layer_output_scale(&self, il: usize) -> f32 {
        self.layers[il].out_scale
    }

    /// RoPE frequency factors of layer `il` (`rope_freqs.weight`; full layers only).
    pub fn rope_freq_factors(&self, il: usize) -> Option<&[f32]> {
        self.layers[il].freq_factors.as_deref()
    }

    /// A fresh sequence: empty caches.
    pub fn new_state(&self) -> Gemma4State {
        Gemma4State {
            n_past: 0,
            layers: vec![
                KvCache {
                    pos0: 0,
                    k: Vec::new(),
                    v: Vec::new(),
                };
                self.hp.n_layer
            ],
        }
    }

    /// Feed `tokens` at positions `state.n_past..` and return the soft-capped
    /// logits (`n_vocab`) of the last one: what the reference samples from.
    ///
    /// Panics if `tokens` is empty or holds an id `>= n_vocab`.
    pub fn eval(&self, state: &mut Gemma4State, tokens: &[u32]) -> Vec<f32> {
        self.eval_traced(state, tokens, &mut |_| {})
    }

    /// [`eval`](Self::eval), reporting every checkpoint to `trace`.
    pub fn eval_traced(
        &self,
        state: &mut Gemma4State,
        tokens: &[u32],
        trace: &mut dyn FnMut(Gemma4Trace<'_>),
    ) -> Vec<f32> {
        let hidden = self.eval_hidden_traced(state, tokens, trace);
        let logits = self.logits(&hidden[hidden.len() - self.hp.n_embd..]);
        emit(trace, None, "result_output", 1, &logits);
        logits
    }

    /// Run the trunk only: the final-normed hidden states of all `tokens`,
    /// `[n_tokens][n_embd]` (llama.cpp's `result_norm`). Feed rows of it to
    /// [`logits`](Self::logits) to teacher-force a whole sequence in one batch.
    pub fn eval_hidden(&self, state: &mut Gemma4State, tokens: &[u32]) -> Vec<f32> {
        self.eval_hidden_traced(state, tokens, &mut |_| {})
    }

    /// LM head: `[n][n_embd]` final-normed hidden states -> `[n][n_vocab]`
    /// soft-capped logits.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let n = hidden.len() / self.hp.n_embd;
        let mut l = self.mm(&self.output, hidden, n);
        if let Some(c) = self.hp.final_logit_softcapping {
            // ggml: scale by 1/c, tanh, scale by c
            let inv = 1.0 / c;
            l.par_iter_mut().for_each(|v| *v = (*v * inv).tanh() * c);
        }
        l
    }

    /// Embedding lookup, scaled: `[n_tokens][n_embd]`.
    pub fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let scale = self.hp.embd_scale();
        let mut x = Vec::with_capacity(tokens.len() * self.hp.n_embd);
        for &tok in tokens {
            assert!(
                (tok as usize) < self.hp.n_vocab,
                "token id {tok} out of range (n_vocab {})",
                self.hp.n_vocab
            );
            let row = self
                .gguf
                .dequantize_rows_f32(&self.tok_embd, tok as usize, 1)
                .expect("token_embd.weight type was validated at load");
            x.extend(row.iter().map(|v| v * scale));
        }
        x
    }

    pub fn eval_hidden_traced(
        &self,
        state: &mut Gemma4State,
        tokens: &[u32],
        trace: &mut dyn FnMut(Gemma4Trace<'_>),
    ) -> Vec<f32> {
        assert!(!tokens.is_empty(), "eval needs at least one token");
        assert_eq!(
            state.layers.len(),
            self.hp.n_layer,
            "state from another model"
        );
        let n_tok = tokens.len();
        let eps = self.hp.f_norm_rms_eps;

        let mut x = self.embed(tokens);
        emit(trace, None, "inp_scaled", n_tok, &x);

        for il in 0..self.hp.n_layer {
            self.eval_layer(
                il,
                &mut x,
                n_tok,
                state.n_past,
                &mut state.layers[il],
                trace,
            );
        }

        state.n_past += n_tok;
        for (il, c) in state.layers.iter_mut().enumerate() {
            if let Some(keep) = self.hp.kv_keep(il) {
                let w = self.hp.n_embd_kv(il);
                let rows = c.k.len() / w;
                if rows > keep {
                    let drop = rows - keep;
                    c.k.drain(..drop * w);
                    c.v.drain(..drop * w);
                    c.pos0 += drop;
                }
            }
        }

        let out = ops::rms_norm(&x, &self.output_norm, eps);
        emit(trace, None, "result_norm", n_tok, &out);
        out
    }

    /// One layer: `x` (`[n_tok][n_embd]`, the layer input at positions
    /// `n_past..`) becomes the layer output; this batch's K/V rows are
    /// appended to `cache` (no sliding-window trimming here, see
    /// [`eval_hidden`](Self::eval_hidden)). Public so that a layer can be
    /// checked in isolation from another implementation's input.
    pub fn eval_layer(
        &self,
        il: usize,
        x: &mut [f32],
        n_tok: usize,
        n_past: usize,
        cache: &mut KvCache,
        trace: &mut dyn FnMut(Gemma4Trace<'_>),
    ) {
        let layer = &self.layers[il];
        let eps = self.hp.f_norm_rms_eps;
        let l = Some(il);
        let h = ops::rms_norm(x, &layer.attn_norm, eps);
        emit(trace, l, "attn_norm", n_tok, &h);

        let a = self.attention(il, layer, &h, n_tok, n_past, cache, trace);
        let a = ops::rms_norm(&a, &layer.post_attn_norm, eps);
        emit(trace, l, "attn_post_norm", n_tok, &a);
        x.iter_mut().zip(&a).for_each(|(x, a)| *x += a);
        emit(trace, l, "attn_out", n_tok, x);

        // feed-forward: down(gelu(gate(h)) * up(h))
        let h = ops::rms_norm(x, &layer.ffn_norm, eps);
        emit(trace, l, "ffn_norm", n_tok, &h);
        let mut act = self.mm(&layer.ffn_gate, &h, n_tok);
        let up = self.mm(&layer.ffn_up, &h, n_tok);
        act.par_iter_mut()
            .zip(&up)
            .for_each(|(a, u)| *a = ops::gelu_tanh(*a) * u);
        emit(trace, l, "ffn_geglu", n_tok, &act);
        let f = self.mm(&layer.ffn_down, &act, n_tok);
        emit(trace, l, "ffn_out", n_tok, &f);
        let f = ops::rms_norm(&f, &layer.post_ffw_norm, eps);
        emit(trace, l, "ffn_post_norm", n_tok, &f);

        // residual, then the whole stream is scaled (not just the branch)
        let s = layer.out_scale;
        x.iter_mut().zip(&f).for_each(|(x, f)| *x = (*x + f) * s);
        emit(trace, l, "l_out", n_tok, x);
    }

    /// Attention of layer `il` for `n_tok` tokens at positions
    /// `n_past..`: appends this batch's K/V to `cache` and returns the
    /// `attn_output` projection, `[n_tok][n_embd]`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        il: usize,
        layer: &Layer,
        h: &[f32],
        n_tok: usize,
        n_past: usize,
        cache: &mut KvCache,
        trace: &mut dyn FnMut(Gemma4Trace<'_>),
    ) -> Vec<f32> {
        let hp = &self.hp;
        let l = Some(il);
        let eps = hp.f_norm_rms_eps;
        let hd = hp.head_dim(il);
        let (nh, nkv) = (hp.n_head[il], hp.n_head_kv[il]);
        let (n_rot, base) = (hp.n_rot(il), hp.rope_base(il));
        let ff = layer.freq_factors.as_deref();

        let q = self.mm(&layer.wq, h, n_tok);
        emit(trace, l, "Qcur", n_tok, &q);
        let mut q = ops::rms_norm(&q, &layer.q_norm, eps);
        emit(trace, l, "Qcur_normed", n_tok, &q);

        let k = self.mm(&layer.wk, h, n_tok);
        emit(trace, l, "Kcur", n_tok, &k);
        let v = match &layer.wv {
            Some(wv) => self.mm(wv, h, n_tok),
            None => k.clone(), // no attn_v: V is the raw K projection
        };
        emit(trace, l, "Vcur", n_tok, &v);
        let mut k = ops::rms_norm(&k, &layer.k_norm, eps);
        let mut v = rms_norm_plain(&v, hd, eps);
        emit(trace, l, "Kcur_normed", n_tok, &k);
        emit(trace, l, "Vcur_normed", n_tok, &v);

        for t in 0..n_tok {
            let table = rope_table(n_past + t, n_rot, base, ff);
            for head in q[t * nh * hd..(t + 1) * nh * hd].chunks_exact_mut(hd) {
                ops::rope_inplace(&mut head[..n_rot], &table);
            }
            for head in k[t * nkv * hd..(t + 1) * nkv * hd].chunks_exact_mut(hd) {
                ops::rope_inplace(&mut head[..n_rot], &table);
            }
        }
        emit(trace, l, "Qcur_pos", n_tok, &q);
        emit(trace, l, "Kcur_pos", n_tok, &k);

        if self.kv_f16 {
            ops::round_f16_inplace(&mut k);
            ops::round_f16_inplace(&mut v);
        }
        cache.k.extend_from_slice(&k);
        cache.v.extend_from_slice(&v);
        let w_kv = nkv * hd;
        let rows = cache.k.len() / w_kv;
        assert_eq!(cache.pos0 + rows, n_past + n_tok, "cache out of step");

        // softmax(scale * q.k + mask) v per (token, head)
        let scale = hp.f_attention_scale;
        let window = hp.is_swa(il).then_some(hp.n_swa);
        let group = nh / nkv;
        let (ck, cv, pos0) = (&cache.k, &cache.v, cache.pos0);
        let mut o = vec![0.0f32; n_tok * nh * hd];
        o.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
            let (t, hh) = (i / nh, i % nh);
            let p = n_past + t;
            let kvh = hh / group;
            // visible keys: j <= p, and p - j < n_swa on sliding-window layers
            let lo = window.map_or(0, |w| (p + 1).saturating_sub(w));
            assert!(lo >= pos0, "a visible key was dropped from the cache");
            let qv = &q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
            let row = |j: usize| ((j - pos0) * nkv + kvh) * hd;
            let scores: Vec<f32> = (lo..=p)
                .map(|j| scale * ops::dot(qv, &ck[row(j)..row(j) + hd]))
                .collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let wts: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = wts.iter().sum();
            out.fill(0.0);
            for (j, w) in (lo..=p).zip(&wts) {
                let vr = &cv[row(j)..row(j) + hd];
                let w = w / sum;
                out.iter_mut().zip(vr).for_each(|(o, v)| *o += w * v);
            }
        });
        emit(trace, l, "kqv_out", n_tok, &o);
        let a = self.mm(&layer.wo, &o, n_tok);
        emit(trace, l, "attn_wo", n_tok, &a);
        a
    }
}
