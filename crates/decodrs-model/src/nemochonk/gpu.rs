//! Device forward pass for `nemochonk` (NemoChonk-Nano-95B-A7B-Preview) over any [`decodrs_gpu::Backend`].
//!
//! Uses `place_hint(il, n_layer + 1)` so `Nv2Backend` transparently splits layers
//! across 2 GPUs (e.g. 2× RTX 3090 for the 38.56 GiB `UD-IQ3_XXS` model).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use decodrs_api::{Forward, Logits, SnapshotId};
use decodrs_gguf::{ggml_type, GgufFile};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{
    AttnArgs, Backend, Buf, DType, NemoGdpArgs, NemoIdxSelectArgs, NemoMoeRouteArgs,
    NemoSparseAttnArgs, QLinear, QMat, View,
};

use super::hparams::{NemoChonkHparams, GDN_L2_EPS};
use super::weights::{
    DenseFfnWeights, FfnWeights, GdpWeights, MixerWeights, MoeWeights, MqaWeights,
    NemoChonkLayerWeights, NemoChonkWeights,
};
use crate::hparams::ModelError;
use crate::inkling::mat::Mat;

/// Maximum tokens per forward chunk (keeps scratch VRAM bounded).
const MAX_CHUNK: usize = 512;

fn dev(e: decodrs_gpu::Error) -> ModelError {
    ModelError::Device(e.to_string())
}

enum DevMat {
    Q(QMat),
    Dense {
        buf: Buf,
        dtype: DType,
        rows: usize,
        cols: usize,
    },
}

impl DevMat {
    fn load<B: Backend>(be: &mut B, m: &Mat, wb: &mut usize) -> Result<Self, ModelError> {
        let raw = m.tensor_bytes();
        *wb += raw.len();
        if let Some(fmt) = QFmt::from_ggml(m.ggml_type()) {
            if m.n_in.is_multiple_of(fmt.col_multiple()) {
                let sc = (m.scale != 1.0).then_some(m.scale);
                let qm = be
                    .load_qmat(fmt, raw, m.n_out, m.n_in, 1, sc.as_ref().map(std::slice::from_ref))
                    .map_err(dev)?;
                return Ok(DevMat::Q(qm));
            }
        }
        let dtype = match m.ggml_type() {
            ggml_type::F32 => DType::F32,
            ggml_type::F16 => DType::F16,
            ggml_type::BF16 => DType::BF16,
            other => {
                return Err(ModelError::Unsupported(format!(
                    "{}: ggml type {other} (in={}, out={}) has no GPU kernel",
                    m.name(),
                    m.n_in,
                    m.n_out
                )));
            }
        };
        let buf = be.alloc(raw.len()).map_err(dev)?;
        be.upload(buf.into(), raw).map_err(dev)?;
        Ok(DevMat::Dense {
            buf,
            dtype,
            rows: m.n_out,
            cols: m.n_in,
        })
    }

    fn linear<B: Backend>(&self, be: &mut B, x: View, y: View, n_tok: usize) -> Result<(), String> {
        match self {
            DevMat::Q(q) => be.linear_q(q, x, y, n_tok).map_err(|e| e.to_string()),
            DevMat::Dense { buf, dtype, rows, cols } => {
                be.linear_dense((*buf).into(), *dtype, *rows, *cols, x, y, n_tok)
                    .map_err(|e| e.to_string())
            }
        }
    }
}

fn load_experts<B: Backend>(
    be: &mut B,
    m: &Mat,
    n_expert: usize,
    wb: &mut usize,
) -> Result<QMat, ModelError> {
    let raw = m.tensor_bytes();
    *wb += raw.len();
    let fmt = QFmt::from_ggml(m.ggml_type()).ok_or_else(|| {
        ModelError::Unsupported(format!(
            "{}: expert ggml type {} has no QMat kernel",
            m.name(),
            m.ggml_type()
        ))
    })?;
    if !m.n_in.is_multiple_of(fmt.col_multiple()) {
        return Err(ModelError::Unsupported(format!(
            "{}: expert n_in={} not a multiple of {}",
            m.name(),
            m.n_in,
            fmt.col_multiple()
        )));
    }
    be.load_qmat(fmt, raw, m.n_out, m.n_in, n_expert, None)
        .map_err(dev)
}

enum GdpQkv {
    /// Fused `[wq; wk; wv]` single `QMat` -> writes `[nt, ch]` directly for `conv_silu`.
    Fused(QMat),
    Split(DevMat, DevMat, DevMat),
}

enum GdpAlphaBeta {
    /// Fused `[ssm_alpha; ssm_beta]` dense buffer (same dtype): 1 launch on `nt == 1`,
    /// 2 slice views on `nt > 1` with zero extra VRAM.
    Fused {
        buf: Buf,
        dtype: DType,
        alpha_rows: usize,
        beta_rows: usize,
        cols: usize,
    },
    Split(DevMat, DevMat),
}

struct DevGdp {
    qkv: GdpQkv,
    wg: DevMat,
    wo: DevMat,
    ssm_conv1d: Buf,
    ssm_ab: GdpAlphaBeta,
    ssm_a: Buf,
    ssm_dt_b: Buf,
    ssm_norm: Buf,
}

struct DevMqa {
    wq: DevMat,
    wk: DevMat,
    wv: DevMat,
    wo: DevMat,
    indexer_q_norm: Buf,
    indexer_q_norm_b: Buf,
    indexer_k_norm: Buf,
    indexer_k_norm_b: Buf,
    indexer_attn_q_b: DevMat,
    indexer_attn_k: DevMat,
    indexer_proj: DevMat,
}

enum DevMixer {
    Gdp(DevGdp),
    Mqa(DevMqa),
}

struct DevDenseFfn {
    up: DevMat,
    down: DevMat,
}

struct DevMoe {
    hc_moe_read: Buf,
    ffn_pre_exp_norm: Buf,
    ffn_gate_inp: DevMat,
    ffn_exp_probs_b: Buf,
    ffn_latent_down: DevMat,
    ffn_latent_up: DevMat,
    ffn_routed_norm: Buf,
    ffn_up_exps: QMat,
    ffn_down_exps: QMat,
    ffn_up_shexp: DevMat,
    ffn_down_shexp: DevMat,
}

enum DevFfn {
    None,
    Dense(DevDenseFfn),
    Moe(DevMoe),
}

struct DevLayer {
    attn_norm: Buf,
    hc_attn_read: Buf,
    hc_attn_write: Buf,
    hc_attn_mix: Buf,
    mixer: DevMixer,
    ffn_norm: Option<Buf>,
    hc_ffn_read: Option<Buf>,
    hc_ffn_write: Option<Buf>,
    hc_ffn_mix: Option<Buf>,
    ffn: DevFfn,
}

enum DevLayerState {
    Gdp {
        conv: Buf,
        ssm: Buf,
    },
    Mqa {
        k_cache: Buf,
        v_cache: Buf,
        idx_k_cache: Buf,
    },
}

enum SnapLayer {
    Gdp { conv: Buf, ssm: Buf },
    Mqa { k: Buf, v: Buf, idx_k: Buf },
}

struct Snapshot {
    n_past: usize,
    layers: Vec<SnapLayer>,
}

struct Scratch {
    streams: Buf,
    x: Buf,
    shortcut: Buf,
    u: Buf,
    // GDP scratch
    qkv_raw: Buf,
    qkv_conv: Buf,
    q_tmp: Buf,
    k_tmp: Buf,
    v_tmp: Buf,
    gdp_gate: Buf,
    gdp_alpha: Buf,
    gdp_beta: Buf,
    gdp_ab: Buf,
    gdp_out: Buf,
    // MQA + Indexer scratch
    mqa_q: Buf,
    mqa_k: Buf,
    mqa_v: Buf,
    mqa_out: Buf,
    idx_k_raw: Buf,
    idx_q_ln: Buf,
    idx_q: Buf,
    idx_w: Buf,
    idx_sel: Buf,
    // FFN / MoE scratch
    ffn_act: Buf,
    moe_logits: Buf,
    moe_ids: Buf,
    moe_wts: Buf,
    moe_lat_in: Buf,
    moe_exp_act: Buf,
    moe_exp_out: Buf,
    moe_lat_out: Buf,
    moe_sh_act: Buf,
    moe_sh_out: Buf,
    // Head logits
    logits: Buf,
}

fn load_gdp<B: Backend>(be: &mut B, w: &GdpWeights, wb: &mut usize) -> Result<DevGdp, ModelError> {
    let qkv = if let (Some(fq), Some(fk), Some(fv)) = (
        QFmt::from_ggml(w.wq.ggml_type()),
        QFmt::from_ggml(w.wk.ggml_type()),
        QFmt::from_ggml(w.wv.ggml_type()),
    ) {
        if fq == fk
            && fq == fv
            && w.wq.scale == w.wk.scale
            && w.wq.scale == w.wv.scale
            && w.wq.n_in.is_multiple_of(fq.col_multiple())
        {
            let bq = w.wq.tensor_bytes();
            let bk = w.wk.tensor_bytes();
            let bv = w.wv.tensor_bytes();
            *wb += bq.len() + bk.len() + bv.len();
            let mut cat = Vec::with_capacity(bq.len() + bk.len() + bv.len());
            cat.extend_from_slice(bq);
            cat.extend_from_slice(bk);
            cat.extend_from_slice(bv);
            let rows = w.wq.n_out + w.wk.n_out + w.wv.n_out;
            let sc = (w.wq.scale != 1.0).then_some(w.wq.scale);
            let qm = be
                .load_qmat(fq, &cat, rows, w.wq.n_in, 1, sc.as_ref().map(std::slice::from_ref))
                .map_err(dev)?;
            GdpQkv::Fused(qm)
        } else {
            GdpQkv::Split(
                DevMat::load(be, &w.wq, wb)?,
                DevMat::load(be, &w.wk, wb)?,
                DevMat::load(be, &w.wv, wb)?,
            )
        }
    } else {
        GdpQkv::Split(
            DevMat::load(be, &w.wq, wb)?,
            DevMat::load(be, &w.wk, wb)?,
            DevMat::load(be, &w.wv, wb)?,
        )
    };
    let dense_dtype = |m: &Mat| match m.ggml_type() {
        ggml_type::F32 => Some(DType::F32),
        ggml_type::F16 => Some(DType::F16),
        ggml_type::BF16 => Some(DType::BF16),
        _ => None,
    };
    let ssm_ab = match (dense_dtype(&w.ssm_alpha), dense_dtype(&w.ssm_beta)) {
        (Some(da), Some(db)) if da == db && w.ssm_alpha.n_in == w.ssm_beta.n_in => {
            let ba = w.ssm_alpha.tensor_bytes();
            let bb = w.ssm_beta.tensor_bytes();
            *wb += ba.len() + bb.len();
            let mut cat = Vec::with_capacity(ba.len() + bb.len());
            cat.extend_from_slice(ba);
            cat.extend_from_slice(bb);
            let buf = be.alloc(cat.len()).map_err(dev)?;
            be.upload(buf.into(), &cat).map_err(dev)?;
            GdpAlphaBeta::Fused {
                buf,
                dtype: da,
                alpha_rows: w.ssm_alpha.n_out,
                beta_rows: w.ssm_beta.n_out,
                cols: w.ssm_alpha.n_in,
            }
        }
        _ => GdpAlphaBeta::Split(
            DevMat::load(be, &w.ssm_alpha, wb)?,
            DevMat::load(be, &w.ssm_beta, wb)?,
        ),
    };
    Ok(DevGdp {
        qkv,
        wg: DevMat::load(be, &w.wg, wb)?,
        wo: DevMat::load(be, &w.wo, wb)?,
        ssm_conv1d: be.alloc_f32(&w.ssm_conv1d).map_err(dev)?,
        ssm_ab,
        ssm_a: be.alloc_f32(&w.ssm_a).map_err(dev)?,
        ssm_dt_b: be.alloc_f32(&w.ssm_dt_b).map_err(dev)?,
        ssm_norm: be.alloc_f32(&w.ssm_norm).map_err(dev)?,
    })
}

fn load_mqa<B: Backend>(be: &mut B, w: &MqaWeights, wb: &mut usize) -> Result<DevMqa, ModelError> {
    Ok(DevMqa {
        wq: DevMat::load(be, &w.wq, wb)?,
        wk: DevMat::load(be, &w.wk, wb)?,
        wv: DevMat::load(be, &w.wv, wb)?,
        wo: DevMat::load(be, &w.wo, wb)?,
        indexer_q_norm: be.alloc_f32(&w.indexer_q_norm).map_err(dev)?,
        indexer_q_norm_b: be.alloc_f32(&w.indexer_q_norm_b).map_err(dev)?,
        indexer_k_norm: be.alloc_f32(&w.indexer_k_norm).map_err(dev)?,
        indexer_k_norm_b: be.alloc_f32(&w.indexer_k_norm_b).map_err(dev)?,
        indexer_attn_q_b: DevMat::load(be, &w.indexer_attn_q_b, wb)?,
        indexer_attn_k: DevMat::load(be, &w.indexer_attn_k, wb)?,
        indexer_proj: DevMat::load(be, &w.indexer_proj, wb)?,
    })
}

fn load_layer<B: Backend>(
    be: &mut B,
    hp: &NemoChonkHparams,
    l: &NemoChonkLayerWeights,
    wb: &mut usize,
) -> Result<DevLayer, ModelError> {
    let mixer = match &l.mixer {
        MixerWeights::Gdp(g) => DevMixer::Gdp(load_gdp(be, g, wb)?),
        MixerWeights::Mqa(m) => DevMixer::Mqa(load_mqa(be, m, wb)?),
    };
    let ffn = match &l.ffn {
        FfnWeights::None => DevFfn::None,
        FfnWeights::Dense(DenseFfnWeights { ffn_up, ffn_down }) => DevFfn::Dense(DevDenseFfn {
            up: DevMat::load(be, ffn_up, wb)?,
            down: DevMat::load(be, ffn_down, wb)?,
        }),
        FfnWeights::Moe(MoeWeights {
            hc_moe_read,
            ffn_pre_exp_norm,
            ffn_gate_inp,
            ffn_exp_probs_b,
            ffn_latent_down,
            ffn_latent_up,
            ffn_routed_norm,
            ffn_up_exps,
            ffn_down_exps,
            ffn_up_shexp,
            ffn_down_shexp,
        }) => DevFfn::Moe(DevMoe {
            hc_moe_read: be.alloc_f32(hc_moe_read).map_err(dev)?,
            ffn_pre_exp_norm: be.alloc_f32(ffn_pre_exp_norm).map_err(dev)?,
            ffn_gate_inp: DevMat::load(be, ffn_gate_inp, wb)?,
            ffn_exp_probs_b: be.alloc_f32(ffn_exp_probs_b).map_err(dev)?,
            ffn_latent_down: DevMat::load(be, ffn_latent_down, wb)?,
            ffn_latent_up: DevMat::load(be, ffn_latent_up, wb)?,
            ffn_routed_norm: be.alloc_f32(ffn_routed_norm).map_err(dev)?,
            ffn_up_exps: load_experts(be, ffn_up_exps, hp.n_expert, wb)?,
            ffn_down_exps: load_experts(be, ffn_down_exps, hp.n_expert, wb)?,
            ffn_up_shexp: DevMat::load(be, ffn_up_shexp, wb)?,
            ffn_down_shexp: DevMat::load(be, ffn_down_shexp, wb)?,
        }),
    };
    Ok(DevLayer {
        attn_norm: be.alloc_f32(&l.attn_norm).map_err(dev)?,
        hc_attn_read: be.alloc_f32(&l.hc_attn_read).map_err(dev)?,
        hc_attn_write: be.alloc_f32(&l.hc_attn_write).map_err(dev)?,
        hc_attn_mix: be.alloc_f32(&l.hc_attn_mix).map_err(dev)?,
        mixer,
        ffn_norm: l.ffn_norm.as_deref().map(|v| be.alloc_f32(v)).transpose().map_err(dev)?,
        hc_ffn_read: l.hc_ffn_read.as_deref().map(|v| be.alloc_f32(v)).transpose().map_err(dev)?,
        hc_ffn_write: l.hc_ffn_write.as_deref().map(|v| be.alloc_f32(v)).transpose().map_err(dev)?,
        hc_ffn_mix: l.hc_ffn_mix.as_deref().map(|v| be.alloc_f32(v)).transpose().map_err(dev)?,
        ffn,
    })
}

pub struct NemoChonkGpu<B: Backend> {
    be: B,
    hp: NemoChonkHparams,
    tok_embd: Mat,
    output_norm: Buf,
    hc_head_read: Buf,
    output: DevMat,
    layers: Vec<DevLayer>,
    states: Vec<DevLayerState>,
    a: Scratch,
    n_ctx: usize,
    n_past: usize,
    weight_bytes: usize,
    emb_host: Vec<f32>,
    streams_host: Vec<f32>,
    snaps: HashMap<SnapshotId, Snapshot>,
    next_id: SnapshotId,
}

impl<B: Backend> NemoChonkGpu<B> {
    pub fn load(path: impl AsRef<Path>, be: B, n_ctx: usize) -> Result<Self, ModelError> {
        let g = Arc::new(GgufFile::open(path.as_ref())?);
        let hp = NemoChonkHparams::from_gguf(&g)?;
        let w = NemoChonkWeights::load(&g, &hp)?;
        Self::new(be, hp, w, n_ctx)
    }

    pub fn new(
        mut be: B,
        hp: NemoChonkHparams,
        w: NemoChonkWeights,
        n_ctx: usize,
    ) -> Result<Self, ModelError> {
        if n_ctx == 0 {
            return Err(ModelError::Unsupported("n_ctx must be >= 1".into()));
        }
        let mut weight_bytes = 0usize;
        // Split across layers (0..n_layer/2 on dev 0, n_layer/2..n_layer + head on dev 1).
        // For NemoChonk-95B UD-IQ3_XXS this balances 20.27 GiB (dev 0) vs 19.65 GiB (dev 1).
        let parts = hp.n_layer;

        let mut layers = Vec::with_capacity(hp.n_layer);
        for (il, l) in w.layers.iter().enumerate() {
            be.place_hint(il, parts).map_err(dev)?;
            layers.push(load_layer(&mut be, &hp, l, &mut weight_bytes)?);
        }

        be.place_hint(hp.n_layer, parts).map_err(dev)?;
        let output_norm = be.alloc_f32(&w.output_norm).map_err(dev)?;
        let hc_head_read = be.alloc_f32(&w.hc_head_read).map_err(dev)?;
        let output = DevMat::load(&mut be, &w.output, &mut weight_bytes)?;

        // Per-layer recurrent states and KV/indexer caches
        let ch = hp.ssm_conv_channels();
        let d_carry = hp.ssm_d_conv - 1;
        let ssm_elems = hp.ssm_n_group * hp.ssm_v_head() * hp.ssm_d_state;
        let mut states = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            be.place_hint(il, parts).map_err(dev)?;
            if hp.is_recr(il) {
                states.push(DevLayerState::Gdp {
                    conv: be.alloc((ch * d_carry * 4).max(16)).map_err(dev)?,
                    ssm: be.alloc((ssm_elems * 4).max(16)).map_err(dev)?,
                });
            } else {
                states.push(DevLayerState::Mqa {
                    k_cache: be.alloc((n_ctx * hp.head_dim * 2).max(16)).map_err(dev)?,
                    v_cache: be.alloc((n_ctx * hp.head_dim * 2).max(16)).map_err(dev)?,
                    idx_k_cache: be
                        .alloc((n_ctx * hp.indexer_head_size * 4).max(16))
                        .map_err(dev)?,
                });
            }
        }

        let chunk = MAX_CHUNK.min(n_ctx);
        let ne = hp.n_embd;
        let ns = hp.hc_mult;
        let hd_tot = hp.ssm_n_group * hp.ssm_d_state;
        let hv_tot = hp.ssm_d_inner;
        let r = hp.ssm_householder_count;
        let nq = hp.n_head * hp.head_dim;
        let max_nff = hp.n_ff.iter().copied().max().unwrap_or(0);
        let max_nff_exp = hp.n_ff_exp.iter().copied().max().unwrap_or(0);
        let max_k = hp.n_expert_used.iter().copied().max().unwrap_or(0);
        let lat = hp.moe_latent_size;

        let alloc = |be: &mut B, elems: usize| -> Result<Buf, ModelError> {
            be.alloc((elems * 4).max(16)).map_err(dev)
        };
        let a = Scratch {
            streams: alloc(&mut be, chunk * ns * ne)?,
            x: alloc(&mut be, chunk * ne)?,
            shortcut: alloc(&mut be, chunk * ne)?,
            u: alloc(&mut be, chunk * ne)?,
            qkv_raw: alloc(&mut be, chunk * ch)?,
            qkv_conv: alloc(&mut be, chunk * ch)?,
            q_tmp: alloc(&mut be, chunk * hd_tot)?,
            k_tmp: alloc(&mut be, chunk * hd_tot * r)?,
            v_tmp: alloc(&mut be, chunk * hv_tot * r)?,
            gdp_gate: alloc(&mut be, chunk * hv_tot)?,
            gdp_alpha: alloc(&mut be, chunk * hp.ssm_n_group)?,
            gdp_beta: alloc(&mut be, chunk * hp.ssm_n_group * r)?,
            gdp_ab: alloc(&mut be, hp.ssm_n_group * (1 + r))?,
            gdp_out: alloc(&mut be, chunk * hv_tot)?,
            mqa_q: alloc(&mut be, chunk * nq)?,
            mqa_k: alloc(&mut be, chunk * hp.head_dim)?,
            mqa_v: alloc(&mut be, chunk * hp.head_dim)?,
            mqa_out: alloc(&mut be, chunk * nq)?,
            idx_k_raw: alloc(&mut be, chunk * hp.indexer_head_size)?,
            idx_q_ln: alloc(&mut be, chunk * ne)?,
            idx_q: alloc(&mut be, chunk * hp.indexer_n_head * hp.indexer_head_size)?,
            idx_w: alloc(&mut be, chunk * hp.indexer_n_head)?,
            idx_sel: alloc(&mut be, chunk * hp.indexer_top_k)?,
            ffn_act: alloc(&mut be, chunk * max_nff)?,
            moe_logits: alloc(&mut be, chunk * hp.n_expert)?,
            moe_ids: alloc(&mut be, chunk * max_k)?,
            moe_wts: alloc(&mut be, chunk * max_k)?,
            moe_lat_in: alloc(&mut be, chunk * lat)?,
            moe_exp_act: alloc(&mut be, chunk * max_k * max_nff_exp)?,
            moe_exp_out: alloc(&mut be, chunk * max_k * lat)?,
            moe_lat_out: alloc(&mut be, chunk * lat)?,
            moe_sh_act: alloc(&mut be, chunk * max_nff_exp)?,
            moe_sh_out: alloc(&mut be, chunk * ne)?,
            logits: alloc(&mut be, hp.n_vocab)?,
        };

        Ok(NemoChonkGpu {
            be,
            hp,
            tok_embd: w.tok_embd,
            output_norm,
            hc_head_read,
            output,
            layers,
            states,
            a,
            n_ctx,
            n_past: 0,
            weight_bytes,
            emb_host: Vec::new(),
            streams_host: Vec::new(),
            snaps: HashMap::new(),
            next_id: 1,
        })
    }

    pub fn hparams(&self) -> &NemoChonkHparams {
        &self.hp
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    pub fn state_bytes(&self) -> usize {
        let ch = self.hp.ssm_conv_channels();
        let gdp_one = (ch * (self.hp.ssm_d_conv - 1) + self.hp.ssm_n_group * self.hp.ssm_v_head() * self.hp.ssm_d_state) * 4;
        let mqa_one = self.n_ctx * (2 * self.hp.head_dim * 2 + self.hp.indexer_head_size * 4);
        let mut tot = 0;
        for il in 0..self.hp.n_layer {
            tot += if self.hp.is_recr(il) { gdp_one } else { mqa_one };
        }
        tot
    }

    pub fn backend(&mut self) -> &mut B {
        &mut self.be
    }

    fn run_chunk(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), String> {
        let nt = tokens.len();
        let ne = self.hp.n_embd;
        let ns = self.hp.hc_mult;
        let eps_rms = self.hp.f_norm_rms_eps;
        let eps_ln = self.hp.f_norm_eps;
        let n_past = self.n_past;
        let n_kv = n_past + nt;

        // Decode token embeddings on host and broadcast into [nt][ns][ne]
        self.emb_host.resize(nt * ne, 0.0);
        for (row, &tok) in self.emb_host.chunks_exact_mut(ne).zip(tokens) {
            self.tok_embd.decode_row(tok as usize, row);
        }
        self.streams_host.resize(nt * ns * ne, 0.0);
        for t in 0..nt {
            let src = &self.emb_host[t * ne..(t + 1) * ne];
            for s in 0..ns {
                let dst = &mut self.streams_host[(t * ns + s) * ne..(t * ns + s + 1) * ne];
                dst.copy_from_slice(src);
            }
        }
        self.be
            .upload_f32(self.a.streams.into(), &self.streams_host[..nt * ns * ne])
            .map_err(|e| e.to_string())?;

        let h = self.hp.ssm_n_group;
        let d = self.hp.ssm_d_state;
        let v = self.hp.ssm_v_head();
        let r = self.hp.ssm_householder_count;
        let ch = self.hp.ssm_conv_channels();
        let hd_tot = h * d;
        let hv_tot = h * v;
        let k_sz = self.hp.ssm_d_conv;

        for il in 0..self.hp.n_layer {
            self.be
                .place_hint(il, self.hp.n_layer)
                .map_err(|e| e.to_string())?;
            let layer = &self.layers[il];

            // CRITICAL: MoE routed shortcut reads from PRE-attention streams!
            // Fuse dual mHC read+RMSNorm (shortcut + attn_x) into one kernel on MoE layers.
            if let DevFfn::Moe(moe) = &layer.ffn {
                self.be
                    .nemo_hc_read_norm_dual(
                        self.a.streams.into(),
                        moe.hc_moe_read.into(),
                        moe.ffn_pre_exp_norm.into(),
                        self.a.shortcut.into(),
                        layer.hc_attn_read.into(),
                        layer.attn_norm.into(),
                        self.a.x.into(),
                        nt,
                        ne,
                        ns,
                        eps_rms,
                    )
                    .map_err(|e| e.to_string())?;
            } else {
                // Attention / GDP mixer input
                self.be
                    .nemo_hc_read_norm(
                        self.a.streams.into(),
                        layer.hc_attn_read.into(),
                        layer.attn_norm.into(),
                        self.a.x.into(),
                        nt,
                        ne,
                        ns,
                        eps_rms,
                    )
                    .map_err(|e| e.to_string())?;
            }

            match (&layer.mixer, &self.states[il]) {
                (DevMixer::Gdp(g), DevLayerState::Gdp { conv, ssm }) => {
                    match &g.qkv {
                        GdpQkv::Fused(qmat) => {
                            self.be
                                .linear_q(qmat, self.a.x.into(), self.a.qkv_raw.into(), nt)
                                .map_err(|e| e.to_string())?;
                        }
                        GdpQkv::Split(wq, wk, wv) => {
                            wq.linear(&mut self.be, self.a.x.into(), self.a.q_tmp.into(), nt)?;
                            wk.linear(&mut self.be, self.a.x.into(), self.a.k_tmp.into(), nt)?;
                            wv.linear(&mut self.be, self.a.x.into(), self.a.v_tmp.into(), nt)?;
                            for t in 0..nt {
                                let dst = self.a.qkv_raw.at_f32(t * ch);
                                self.be
                                    .copy(self.a.q_tmp.at_f32(t * hd_tot), dst, hd_tot * 4)
                                    .map_err(|e| e.to_string())?;
                                self.be
                                    .copy(
                                        self.a.k_tmp.at_f32(t * hd_tot * r),
                                        dst.add_f32(hd_tot),
                                        hd_tot * r * 4,
                                    )
                                    .map_err(|e| e.to_string())?;
                                self.be
                                    .copy(
                                        self.a.v_tmp.at_f32(t * hv_tot * r),
                                        dst.add_f32(hd_tot * (1 + r)),
                                        hv_tot * r * 4,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                    }
                    g.wg.linear(&mut self.be, self.a.x.into(), self.a.gdp_gate.into(), nt)?;
                    let (alpha_v, beta_v) = match &g.ssm_ab {
                        GdpAlphaBeta::Fused { buf, dtype, alpha_rows, beta_rows, cols } if nt == 1 => {
                            self.be
                                .linear_dense(
                                    (*buf).into(),
                                    *dtype,
                                    alpha_rows + beta_rows,
                                    *cols,
                                    self.a.x.into(),
                                    self.a.gdp_ab.into(),
                                    1,
                                )
                                .map_err(|e| e.to_string())?;
                            (self.a.gdp_ab.at_f32(0), self.a.gdp_ab.at_f32(*alpha_rows))
                        }
                        GdpAlphaBeta::Fused { buf, dtype, alpha_rows, beta_rows, cols } => {
                            self.be
                                .linear_dense(
                                    (*buf).into(),
                                    *dtype,
                                    *alpha_rows,
                                    *cols,
                                    self.a.x.into(),
                                    self.a.gdp_alpha.into(),
                                    nt,
                                )
                                .map_err(|e| e.to_string())?;
                            self.be
                                .linear_dense(
                                    buf.at(alpha_rows * cols * dtype.size()),
                                    *dtype,
                                    *beta_rows,
                                    *cols,
                                    self.a.x.into(),
                                    self.a.gdp_beta.into(),
                                    nt,
                                )
                                .map_err(|e| e.to_string())?;
                            (self.a.gdp_alpha.into(), self.a.gdp_beta.into())
                        }
                        GdpAlphaBeta::Split(sa, sb) => {
                            sa.linear(&mut self.be, self.a.x.into(), self.a.gdp_alpha.into(), nt)?;
                            sb.linear(&mut self.be, self.a.x.into(), self.a.gdp_beta.into(), nt)?;
                            (self.a.gdp_alpha.into(), self.a.gdp_beta.into())
                        }
                    };

                    self.be
                        .conv_silu(
                            self.a.qkv_raw.into(),
                            (*conv).into(),
                            g.ssm_conv1d.into(),
                            self.a.qkv_conv.into(),
                            nt,
                            ch,
                            k_sz,
                        )
                        .map_err(|e| e.to_string())?;

                    self.be
                        .nemo_gdp(&NemoGdpArgs {
                            qkv: self.a.qkv_conv.into(),
                            gate: self.a.gdp_gate.into(),
                            alpha: alpha_v,
                            beta: beta_v,
                            dt_bias: g.ssm_dt_b.into(),
                            a: g.ssm_a.into(),
                            norm: g.ssm_norm.into(),
                            state: (*ssm).into(),
                            out: self.a.gdp_out.into(),
                            n_tok: nt,
                            h,
                            d,
                            v,
                            r,
                            decay_min: self.hp.ssm_decay_min,
                            eps_l2: GDN_L2_EPS,
                            eps_norm: eps_rms,
                        })
                        .map_err(|e| e.to_string())?;

                    g.wo.linear(&mut self.be, self.a.gdp_out.into(), self.a.u.into(), nt)?;
                }
                (DevMixer::Mqa(m), DevLayerState::Mqa { k_cache, v_cache, idx_k_cache }) => {
                    let hd = self.hp.head_dim;
                    let id = self.hp.indexer_head_size;
                    let ih = self.hp.indexer_n_head;
                    let top_k = self.hp.indexer_top_k;

                    // Q, K, V, indexer K projections (batch matching Q8_0 K/V/idx_k into one launch!)
                    m.wq.linear(&mut self.be, self.a.x.into(), self.a.mqa_q.into(), nt)?;
                    match (&m.wk, &m.wv, &m.indexer_attn_k) {
                        (DevMat::Q(wk), DevMat::Q(wv), DevMat::Q(wik)) => {
                            self.be
                                .linear_q_many(
                                    &[
                                        QLinear { w: *wk, x: self.a.x.into(), y: self.a.mqa_k.into() },
                                        QLinear { w: *wv, x: self.a.x.into(), y: self.a.mqa_v.into() },
                                        QLinear { w: *wik, x: self.a.x.into(), y: self.a.idx_k_raw.into() },
                                    ],
                                    nt,
                                )
                                .map_err(|e| e.to_string())?;
                        }
                        _ => {
                            m.wk.linear(&mut self.be, self.a.x.into(), self.a.mqa_k.into(), nt)?;
                            m.wv.linear(&mut self.be, self.a.x.into(), self.a.mqa_v.into(), nt)?;
                            m.indexer_attn_k.linear(
                                &mut self.be,
                                self.a.x.into(),
                                self.a.idx_k_raw.into(),
                                nt,
                            )?;
                        }
                    }

                    // Append K, V to f16 caches
                    self.be
                        .store_f16(self.a.mqa_k.into(), k_cache.at(n_past * hd * 2), nt * hd)
                        .map_err(|e| e.to_string())?;
                    self.be
                        .store_f16(self.a.mqa_v.into(), v_cache.at(n_past * hd * 2), nt * hd)
                        .map_err(|e| e.to_string())?;

                    // Always normalize & append indexer K
                    self.be
                        .nemo_layer_norm(
                            self.a.idx_k_raw.into(),
                            m.indexer_k_norm.into(),
                            m.indexer_k_norm_b.into(),
                            idx_k_cache.at_f32(n_past * id),
                            nt,
                            id,
                            eps_ln,
                        )
                        .map_err(|e| e.to_string())?;

                    let scale = 1.0 / (hd as f32).sqrt();
                    if n_kv <= top_k {
                        self.be
                            .attention(&AttnArgs {
                                q: self.a.mqa_q.into(),
                                k_cache: (*k_cache).into(),
                                v_cache: (*v_cache).into(),
                                out: self.a.mqa_out.into(),
                                n_tok: nt,
                                n_kv,
                                n_head: self.hp.n_head,
                                n_head_kv: 1,
                                hd,
                                scale,
                            })
                            .map_err(|e| e.to_string())?;
                    } else {
                        self.be
                            .nemo_layer_norm(
                                self.a.x.into(),
                                m.indexer_q_norm.into(),
                                m.indexer_q_norm_b.into(),
                                self.a.idx_q_ln.into(),
                                nt,
                                ne,
                                eps_ln,
                            )
                            .map_err(|e| e.to_string())?;
                        m.indexer_attn_q_b.linear(
                            &mut self.be,
                            self.a.idx_q_ln.into(),
                            self.a.idx_q.into(),
                            nt,
                        )?;
                        m.indexer_proj.linear(
                            &mut self.be,
                            self.a.x.into(),
                            self.a.idx_w.into(),
                            nt,
                        )?;
                        self.be
                            .nemo_idx_select(&NemoIdxSelectArgs {
                                q_idx: self.a.idx_q.into(),
                                k_cache: (*idx_k_cache).into(),
                                w_idx: self.a.idx_w.into(),
                                sel: self.a.idx_sel.into(),
                                n_tok: nt,
                                n_kv,
                                idx_h: ih,
                                idx_d: id,
                                top_k,
                                w_scale: 1.0 / ((ih * id) as f32).sqrt(),
                            })
                            .map_err(|e| e.to_string())?;
                        self.be
                            .nemo_mqa_sparse(&NemoSparseAttnArgs {
                                q: self.a.mqa_q.into(),
                                k_cache: (*k_cache).into(),
                                v_cache: (*v_cache).into(),
                                sel: self.a.idx_sel.into(),
                                out: self.a.mqa_out.into(),
                                n_tok: nt,
                                n_kv,
                                n_head: self.hp.n_head,
                                hd,
                                top_k,
                                scale,
                            })
                            .map_err(|e| e.to_string())?;
                    }

                    m.wo.linear(&mut self.be, self.a.mqa_out.into(), self.a.u.into(), nt)?;
                }
                _ => unreachable!("mixer/state mismatch"),
            }

            // Write mixer output into streams (fused with FFN read+norm when layer has an FFN)
            if matches!(layer.ffn, DevFfn::None) {
                self.be
                    .nemo_hc_write(
                        self.a.streams.into(),
                        layer.hc_attn_mix.into(),
                        layer.hc_attn_write.into(),
                        self.a.u.into(),
                        nt,
                        ne,
                        ns,
                    )
                    .map_err(|e| e.to_string())?;
                continue;
            }
            self.be
                .nemo_hc_write_read_norm(
                    self.a.streams.into(),
                    layer.hc_attn_mix.into(),
                    layer.hc_attn_write.into(),
                    self.a.u.into(),
                    layer.hc_ffn_read.unwrap().into(),
                    layer.ffn_norm.unwrap().into(),
                    self.a.x.into(),
                    nt,
                    ne,
                    ns,
                    eps_rms,
                )
                .map_err(|e| e.to_string())?;

            // FFN (dense or latent MoE)
            {
                match &layer.ffn {
                    DevFfn::None => {}
                    DevFfn::Dense(df) => {
                        let nf = self.hp.n_ff[il];
                        df.up
                            .linear(&mut self.be, self.a.x.into(), self.a.ffn_act.into(), nt)?;
                        match &df.down {
                            DevMat::Q(q) => {
                                self.be
                                    .nemo_linear_q_rcsqr_down(
                                        q,
                                        self.a.ffn_act.into(),
                                        self.a.u.into(),
                                        nt,
                                        self.hp.relu_clamp,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                            _ => {
                                self.be
                                    .nemo_relu_clamp_sqr(
                                        self.a.ffn_act.into(),
                                        nt * nf,
                                        self.hp.relu_clamp,
                                    )
                                    .map_err(|e| e.to_string())?;
                                df.down.linear(&mut self.be, self.a.ffn_act.into(), self.a.u.into(), nt)?;
                            }
                        }
                    }
                    DevFfn::Moe(moe) => {
                        let k = self.hp.n_expert_used[il];
                        let nff_exp = self.hp.n_ff_exp[il];
                        let lat = self.hp.moe_latent_size;

                        // Router + latent projection from pre-attention `shortcut`
                        moe.ffn_gate_inp.linear(
                            &mut self.be,
                            self.a.shortcut.into(),
                            self.a.moe_logits.into(),
                            nt,
                        )?;
                        moe.ffn_latent_down.linear(
                            &mut self.be,
                            self.a.shortcut.into(),
                            self.a.moe_lat_in.into(),
                            nt,
                        )?;
                        self.be
                            .nemo_moe_route(&NemoMoeRouteArgs {
                                logits: self.a.moe_logits.into(),
                                bias: Some(moe.ffn_exp_probs_b.into()),
                                ids: self.a.moe_ids.into(),
                                wts: self.a.moe_wts.into(),
                                n_tok: nt,
                                n_exp: self.hp.n_expert,
                                k,
                                scale: self.hp.expert_weights_scale,
                                norm: self.hp.expert_weights_norm,
                                bias_on_logits: self.hp.router_bias_on_logits,
                            })
                            .map_err(|e| e.to_string())?;

                        // Routed experts in latent space
                        self.be
                            .linear_q_experts(
                                &moe.ffn_up_exps,
                                self.a.moe_lat_in.into(),
                                false,
                                self.a.moe_ids.into(),
                                k,
                                self.a.moe_exp_act.into(),
                                nt,
                            )
                            .map_err(|e| e.to_string())?;
                        let _ = nff_exp;
                        self.be
                            .nemo_experts_rcsqr_down(
                                &moe.ffn_down_exps,
                                self.a.moe_exp_act.into(),
                                self.a.moe_ids.into(),
                                k,
                                self.a.moe_exp_out.into(),
                                nt,
                                self.hp.relu_clamp,
                            )
                            .map_err(|e| e.to_string())?;
                        self.be
                            .nemo_moe_combine_norm(
                                self.a.moe_exp_out.into(),
                                self.a.moe_wts.into(),
                                moe.ffn_routed_norm.into(),
                                self.a.moe_lat_out.into(),
                                nt,
                                k,
                                lat,
                                eps_rms,
                            )
                            .map_err(|e| e.to_string())?;
                        moe.ffn_latent_up.linear(
                            &mut self.be,
                            self.a.moe_lat_out.into(),
                            self.a.u.into(),
                            nt,
                        )?;

                        // Shared expert on post-attention `x`
                        moe.ffn_up_shexp.linear(
                            &mut self.be,
                            self.a.x.into(),
                            self.a.moe_sh_act.into(),
                            nt,
                        )?;
                        match &moe.ffn_down_shexp {
                            DevMat::Q(q) => {
                                self.be
                                    .nemo_linear_q_rcsqr_down(
                                        q,
                                        self.a.moe_sh_act.into(),
                                        self.a.moe_sh_out.into(),
                                        nt,
                                        self.hp.relu_clamp,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                            _ => {
                                self.be
                                    .nemo_relu_clamp_sqr(
                                        self.a.moe_sh_act.into(),
                                        nt * nff_exp,
                                        self.hp.relu_clamp,
                                    )
                                    .map_err(|e| e.to_string())?;
                                moe.ffn_down_shexp.linear(
                                    &mut self.be,
                                    self.a.moe_sh_act.into(),
                                    self.a.moe_sh_out.into(),
                                    nt,
                                )?;
                            }
                        }
                        self.be
                            .nemo_hc_write_add(
                                self.a.streams.into(),
                                layer.hc_ffn_mix.unwrap().into(),
                                layer.hc_ffn_write.unwrap().into(),
                                self.a.u.into(),
                                self.a.moe_sh_out.into(),
                                nt,
                                ne,
                                ns,
                            )
                            .map_err(|e| e.to_string())?;
                    }
                }

                if matches!(layer.ffn, DevFfn::Dense(_)) {
                    self.be
                        .nemo_hc_write(
                            self.a.streams.into(),
                            layer.hc_ffn_mix.unwrap().into(),
                            layer.hc_ffn_write.unwrap().into(),
                            self.a.u.into(),
                            nt,
                            ne,
                            ns,
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
        }

        self.n_past = n_kv;

        if want_logits {
            // Read last token's streams -> output_norm -> output.weight
            let last_streams = self.a.streams.at_f32((nt - 1) * ns * ne);
            self.be
                .nemo_hc_read_norm(
                    last_streams,
                    self.hc_head_read.into(),
                    self.output_norm.into(),
                    self.a.x.into(),
                    1,
                    ne,
                    ns,
                    eps_rms,
                )
                .map_err(|e| e.to_string())?;
            self.output
                .linear(&mut self.be, self.a.x.into(), self.a.logits.into(), 1)?;
        }

        Ok(())
    }
    fn eval_inner(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("eval requires at least one token".into());
        }
        if self.n_past + tokens.len() > self.n_ctx {
            return Err(format!(
                "context length {} exceeded (n_past={}, adding {})",
                self.n_ctx,
                self.n_past,
                tokens.len()
            ));
        }
        let multi = tokens.len() > 1;
        if multi {
            self.be.set_replay_paused(true).map_err(|e| e.to_string())?;
        }
        let res = (|| {
            let mut pos = 0;
            while pos < tokens.len() {
                let end = (pos + MAX_CHUNK).min(tokens.len());
                self.run_chunk(&tokens[pos..end], end == tokens.len())?;
                pos = end;
            }
            Ok(())
        })();
        if multi {
            let _ = self.be.set_replay_paused(false);
        }
        res
    }
}

impl<B: Backend + Send> Forward for NemoChonkGpu<B> {
    fn n_vocab(&self) -> usize {
        self.hp.n_vocab
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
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
        let ch = self.hp.ssm_conv_channels();
        let conv_bytes = ch * (self.hp.ssm_d_conv - 1) * 4;
        let ssm_bytes = self.hp.ssm_n_group * self.hp.ssm_v_head() * self.hp.ssm_d_state * 4;
        for st in &self.states {
            if let DevLayerState::Gdp { conv, ssm } = st {
                let _ = self.be.zero((*conv).into(), conv_bytes);
                let _ = self.be.zero((*ssm).into(), ssm_bytes);
            }
        }
        self.n_past = 0;
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        let ch = self.hp.ssm_conv_channels();
        let conv_bytes = ch * (self.hp.ssm_d_conv - 1) * 4;
        let ssm_bytes = self.hp.ssm_n_group * self.hp.ssm_v_head() * self.hp.ssm_d_state * 4;
        let kv_bytes = self.n_past * self.hp.head_dim * 2;
        let idx_bytes = self.n_past * self.hp.indexer_head_size * 4;
        let mut layers = Vec::with_capacity(self.states.len());
        for st in &self.states {
            match st {
                DevLayerState::Gdp { conv, ssm } => {
                    let cb = self.be.alloc(conv_bytes.max(16)).map_err(|e| e.to_string())?;
                    let sb = self.be.alloc(ssm_bytes.max(16)).map_err(|e| e.to_string())?;
                    if conv_bytes > 0 {
                        self.be.copy((*conv).into(), cb.into(), conv_bytes).map_err(|e| e.to_string())?;
                    }
                    if ssm_bytes > 0 {
                        self.be.copy((*ssm).into(), sb.into(), ssm_bytes).map_err(|e| e.to_string())?;
                    }
                    layers.push(SnapLayer::Gdp { conv: cb, ssm: sb });
                }
                DevLayerState::Mqa { k_cache, v_cache, idx_k_cache } => {
                    let kb = self.be.alloc(kv_bytes.max(16)).map_err(|e| e.to_string())?;
                    let vb = self.be.alloc(kv_bytes.max(16)).map_err(|e| e.to_string())?;
                    let ib = self.be.alloc(idx_bytes.max(16)).map_err(|e| e.to_string())?;
                    if kv_bytes > 0 {
                        self.be.copy((*k_cache).into(), kb.into(), kv_bytes).map_err(|e| e.to_string())?;
                        self.be.copy((*v_cache).into(), vb.into(), kv_bytes).map_err(|e| e.to_string())?;
                    }
                    if idx_bytes > 0 {
                        self.be.copy((*idx_k_cache).into(), ib.into(), idx_bytes).map_err(|e| e.to_string())?;
                    }
                    layers.push(SnapLayer::Mqa { k: kb, v: vb, idx_k: ib });
                }
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        self.snaps.insert(id, Snapshot { n_past: self.n_past, layers });
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        let snap = self.snaps.get(&id).ok_or_else(|| format!("unknown snapshot {id}"))?;
        let ch = self.hp.ssm_conv_channels();
        let conv_bytes = ch * (self.hp.ssm_d_conv - 1) * 4;
        let ssm_bytes = self.hp.ssm_n_group * self.hp.ssm_v_head() * self.hp.ssm_d_state * 4;
        let kv_bytes = snap.n_past * self.hp.head_dim * 2;
        let idx_bytes = snap.n_past * self.hp.indexer_head_size * 4;
        for (dst, src) in self.states.iter().zip(&snap.layers) {
            match (dst, src) {
                (DevLayerState::Gdp { conv, ssm }, SnapLayer::Gdp { conv: sc, ssm: ss }) => {
                    if conv_bytes > 0 {
                        self.be.copy((*sc).into(), (*conv).into(), conv_bytes).map_err(|e| e.to_string())?;
                    }
                    if ssm_bytes > 0 {
                        self.be.copy((*ss).into(), (*ssm).into(), ssm_bytes).map_err(|e| e.to_string())?;
                    }
                }
                (
                    DevLayerState::Mqa { k_cache, v_cache, idx_k_cache },
                    SnapLayer::Mqa { k, v, idx_k },
                ) => {
                    if kv_bytes > 0 {
                        self.be.copy((*k).into(), (*k_cache).into(), kv_bytes).map_err(|e| e.to_string())?;
                        self.be.copy((*v).into(), (*v_cache).into(), kv_bytes).map_err(|e| e.to_string())?;
                    }
                    if idx_bytes > 0 {
                        self.be.copy((*idx_k).into(), (*idx_k_cache).into(), idx_bytes).map_err(|e| e.to_string())?;
                    }
                }
                _ => unreachable!("snapshot layer mismatch"),
            }
        }
        self.n_past = snap.n_past;
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        if let Some(snap) = self.snaps.remove(&id) {
            for l in snap.layers {
                match l {
                    SnapLayer::Gdp { conv, ssm } => {
                        let _ = self.be.free(conv);
                        let _ = self.be.free(ssm);
                    }
                    SnapLayer::Mqa { k, v, idx_k } => {
                        let _ = self.be.free(k);
                        let _ = self.be.free(v);
                        let _ = self.be.free(idx_k);
                    }
                }
            }
        }
    }
}
