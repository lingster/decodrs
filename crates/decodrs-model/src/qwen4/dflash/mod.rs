//! DFlash2 speculative drafter for `qwen4exp` (RadixArk/Qwen4-35B-A3B-Dflash2).
//!
//! Architecture:
//! - Target aux hidden states from `target_layer_ids` (captured at `l + 1`, right
//!   after `hc_attn` mix) are concatenated `[N, 5 * H]`, projected by `fc` + `hidden_norm`,
//!   and materialized into a 5-layer sliding-window f16 KV ring buffer (`W = 2048`).
//! - Each draft step runs an 8-token block `[anchor, mask * 7]` through 5 transformer
//!   layers with 2-tap causal dynamic grouped convolutions (`attention_conv`, `mlp_conv`),
//!   borrows the target `lm_head` on slots `1..8` (7 rows) with GPU partial top-16, and
//!   walks the host-resident BF16 `CandidateSelector` codebook lattice to propose 7 tokens.

pub mod session;

use std::path::Path;
use std::sync::Arc;

use decodrs_gguf::{GgufFile, MetaArray, MetaValue, TensorInfo};
use decodrs_gpu::host::{bf16_to_f32, f32_bytes};
use decodrs_gpu::q4::{DFlashAttn, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16, Qwen4Ops};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{Buf, QMat, View};

use super::batch::memory::dev;
use super::Qwen4Model;

const TOPK_CTAS: usize = 64;

#[derive(Clone, Debug)]
pub struct DFlashHparams {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
    /// Block indices in `Qwen4Batch` where `hc_mixed_attn` is captured (`target_layer_id + 1`).
    pub capture_layers: Vec<usize>,
}

impl DFlashHparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != "dflash2" {
            return Err(format!("dflash2: expected architecture 'dflash2', got '{arch}'"));
        }
        let u = |k: &str| -> Result<usize, String> { g.meta_u64(k).map(|v| v as usize).ok_or_else(|| format!("dflash2: missing {k}")) };
        let f = |k: &str| -> Result<f32, String> { g.meta_f32(k).ok_or_else(|| format!("dflash2: missing {k}")) };
        let target_layer_ids: Vec<usize> = match g.meta("dflash2.target_layer_ids") {
            Some(MetaValue::Array(MetaArray::U32(v))) => v.iter().map(|&x| x as usize).collect(),
            Some(MetaValue::Array(MetaArray::I32(v))) => v.iter().map(|&x| x as usize).collect(),
            Some(MetaValue::Array(MetaArray::U64(v))) => v.iter().map(|&x| x as usize).collect(),
            _ => return Err("dflash2: missing dflash2.target_layer_ids".into()),
        };
        let capture_layers = target_layer_ids.iter().map(|&l| l + 1).collect();
        Ok(Self {
            num_layers: u("dflash2.num_layers")?,
            hidden_size: u("dflash2.hidden_size")?,
            intermediate_size: u("dflash2.intermediate_size")?,
            num_heads: u("dflash2.num_heads")?,
            num_kv_heads: u("dflash2.num_kv_heads")?,
            head_dim: u("dflash2.head_dim")?,
            vocab_size: u("dflash2.vocab_size")?,
            block_size: u("dflash2.block_size")?,
            mask_token_id: u("dflash2.mask_token_id")? as u32,
            sliding_window: u("dflash2.sliding_window")?,
            rope_theta: f("dflash2.rope_theta")?,
            rms_norm_eps: f("dflash2.rms_norm_eps")?,
            conv_kernel_size: u("dflash2.conv_kernel_size")?,
            conv_group_size: u("dflash2.conv_group_size")?,
            selector_rank: u("dflash2.selector_rank")?,
            selector_top_k: u("dflash2.selector_top_k")?,
            target_layer_ids,
            capture_layers,
        })
    }
}

/// Host-resident DFlash2 GGUF (keeps the two 121 MiB BF16 codebooks mmap'd on host RAM).
pub struct DFlashModel {
    pub gguf: Arc<GgufFile>,
    pub hp: DFlashHparams,
    pred_info: TensorInfo,
    succ_info: TensorInfo,
}

impl DFlashModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let gguf = Arc::new(GgufFile::open(path.as_ref()).map_err(|e| e.to_string())?);
        let hp = DFlashHparams::from_gguf(&gguf)?;
        let pred_info = gguf.tensor("selector.pred_codebook").ok_or("dflash2: missing selector.pred_codebook")?.clone();
        let succ_info = gguf.tensor("selector.succ_codebook").ok_or("dflash2: missing selector.succ_codebook")?.clone();
        Ok(Self { gguf, hp, pred_info, succ_info })
    }

    /// Decode one `[selector_rank]` row of a BF16 codebook into `out`.
    fn decode_codebook_row(&self, info: &TensorInfo, token_id: u32, out: &mut [f32]) {
        let r = self.hp.selector_rank;
        let bytes = self.gguf.tensor_bytes(info);
        let off = (token_id as usize) * r * 2;
        let row = &bytes[off..off + r * 2];
        for i in 0..r {
            out[i] = bf16_to_f32(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
        }
    }

    pub fn pred_row(&self, tok: u32, out: &mut [f32]) {
        self.decode_codebook_row(&self.pred_info, tok, out);
    }

    pub fn succ_row(&self, tok: u32, out: &mut [f32]) {
        self.decode_codebook_row(&self.succ_info, tok, out);
    }
}

struct DevDraftLayer {
    attn_norm: Buf,
    ffn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    attn_qkv: QMat,
    attn_kv: QMat,
    attn_out: QMat,
    ffn_glu: QMat,
    ffn_down: QMat,
    attn_conv_base: Buf,
    attn_conv_proj: QMat,
    mlp_conv_base: Buf,
    mlp_conv_proj: QMat,
    k_cache: Buf,
    v_cache: Buf,
}

/// Snapshot of the 5-layer DFlash2 ring KV cache (~20 MiB) for O(1) multi-turn prefix reuse.
pub struct DraftKvSnap {
    k_cache: Vec<Buf>,
    v_cache: Vec<Buf>,
    pub ctx_len: usize,
}

/// GPU-resident DFlash2 drafter weights (~277 MiB), 5-layer ring KV cache (~5 MiB), and scratch.
pub struct DFlashDevice {
    pub hp: DFlashHparams,
    fc: QMat,
    hidden_norm: Buf,
    norm: Buf,
    sel_hidden_proj: QMat,
    inv_freq: Buf,
    layers: Vec<DevDraftLayer>,
    // Scratch buffers
    max_ctx_rows: usize,
    ctx_proj: Buf,
    ctx_normed: Buf,
    ctx_kv: Buf,
    // Draft block scratch (block_size = 8)
    res: Buf,
    x: Buf,
    x_conv: Buf,
    delta: Buf,
    qkv: Buf,
    q: Buf,
    k_blk: Buf,
    v_blk: Buf,
    attn_o: Buf,
    sub_out: Buf,
    mlp_act: Buf,
    // Candidate selector scratch (block_size - 1 = 7)
    logits: Buf,
    /// Single contiguous output buffer holding `[topk_vals | topk_ids | hproj]`
    /// so all three return in one D2H copy per draft step.
    draft_out: Buf,
    /// Pre-allocated host receive buffer for `draft_out`.
    draft_out_host: Vec<u8>,
    /// Cached host embedding buffer (`[bs, h]`): rows `1..bs` stay filled with `mask_token_id`.
    emb_buf: Vec<f32>,
    emb_mask_init: bool,
    /// Number of committed context tokens currently in the draft KV cache.
    pub ctx_len: usize,
    /// Bytes uploaded to GPU.
    pub bytes: usize,
}

impl DFlashDevice {
    pub fn upload<B: Qwen4Ops>(be: &mut B, model: &DFlashModel, max_ctx_rows: usize) -> Result<Self, String> {
        let hp = model.hp.clone();
        let g = &model.gguf;
        let mut bytes = 0usize;

        let load_f32 = |be: &mut B, name: &str, bytes: &mut usize| -> Result<Buf, String> {
            let t = g.tensor(name).ok_or_else(|| format!("dflash2: missing {name}"))?;
            let v = g.dequantize_f32(t).map_err(|e| e.to_string())?;
            let b = be.q4_load_dense(f32_bytes(&v)).map_err(dev)?;
            *bytes += v.len() * 4;
            Ok(b)
        };
        let load_q8 = |be: &mut B, name: &str, rows: usize, cols: usize, bytes: &mut usize| -> Result<QMat, String> {
            let t = g.tensor(name).ok_or_else(|| format!("dflash2: missing {name}"))?;
            let fmt = QFmt::from_ggml(t.ggml_type).ok_or_else(|| format!("dflash2: {name} unsupported type {}", t.ggml_type))?;
            let raw = g.tensor_bytes(t);
            *bytes += raw.len();
            be.set_upload_label(name);
            be.load_qmat(fmt, raw, rows, cols, 1, None).map_err(dev)
        };
        let load_glu = |be: &mut B, gname: &str, uname: &str, nff: usize, cols: usize, bytes: &mut usize| -> Result<QMat, String> {
            let tg = g.tensor(gname).ok_or_else(|| format!("dflash2: missing {gname}"))?;
            let tu = g.tensor(uname).ok_or_else(|| format!("dflash2: missing {uname}"))?;
            let fmt = QFmt::from_ggml(tg.ggml_type).ok_or_else(|| format!("dflash2: {gname} unsupported type {}", tg.ggml_type))?;
            let (bg, bu) = (g.tensor_bytes(tg), g.tensor_bytes(tu));
            *bytes += bg.len() + bu.len();
            be.set_upload_label(gname);
            be.load_qmat_glu(fmt, bg, bu, nff, cols, 1).map_err(dev)
        };

        let (h, inter, nh, nkv, hd, win, bs) = (hp.hidden_size, hp.intermediate_size, hp.num_heads, hp.num_kv_heads, hp.head_dim, hp.sliding_window, hp.block_size);
        let nf = hp.target_layer_ids.len();
        let ng = h / hp.conv_group_size;

        let fc = load_q8(be, "fc.weight", h, nf * h, &mut bytes)?;
        let hidden_norm = load_f32(be, "hidden_norm.weight", &mut bytes)?;
        let norm = load_f32(be, "norm.weight", &mut bytes)?;
        let sel_hidden_proj = load_q8(be, "selector.hidden_proj.weight", hp.selector_rank, h, &mut bytes)?;
        let inv_vec: Vec<f32> = (0..hd / 2).map(|j| (hp.rope_theta as f64).powf(-((2 * j) as f64) / hd as f64) as f32).collect();
        let inv_freq = be.q4_load_dense(f32_bytes(&inv_vec)).map_err(dev)?;

        let mut layers = Vec::with_capacity(hp.num_layers);
        for i in 0..hp.num_layers {
            let bp = format!("blk.{i}");
            let kv_bytes = win * nkv * hd * 2;
            let k_cache = be.alloc(kv_bytes).map_err(dev)?;
            let v_cache = be.alloc(kv_bytes).map_err(dev)?;
            bytes += 2 * kv_bytes;
            layers.push(DevDraftLayer {
                attn_norm: load_f32(be, &format!("{bp}.attn_norm.weight"), &mut bytes)?,
                ffn_norm: load_f32(be, &format!("{bp}.ffn_norm.weight"), &mut bytes)?,
                q_norm: load_f32(be, &format!("{bp}.attn_q_norm.weight"), &mut bytes)?,
                k_norm: load_f32(be, &format!("{bp}.attn_k_norm.weight"), &mut bytes)?,
                attn_qkv: load_q8(be, &format!("{bp}.attn_qkv.weight"), (nh + 2 * nkv) * hd, h, &mut bytes)?,
                attn_kv: load_q8(be, &format!("{bp}.attn_kv.weight"), 2 * nkv * hd, h, &mut bytes)?,
                attn_out: load_q8(be, &format!("{bp}.attn_out.weight"), h, nh * hd, &mut bytes)?,
                ffn_glu: load_glu(be, &format!("{bp}.ffn_gate.weight"), &format!("{bp}.ffn_up.weight"), inter, h, &mut bytes)?,
                ffn_down: load_q8(be, &format!("{bp}.ffn_down.weight"), h, inter, &mut bytes)?,
                attn_conv_base: load_f32(be, &format!("{bp}.attn_conv_base.weight"), &mut bytes)?,
                attn_conv_proj: load_q8(be, &format!("{bp}.attn_conv_proj.weight"), 4 * ng, h, &mut bytes)?,
                mlp_conv_base: load_f32(be, &format!("{bp}.mlp_conv_base.weight"), &mut bytes)?,
                mlp_conv_proj: load_q8(be, &format!("{bp}.mlp_conv_proj.weight"), 4 * ng, h, &mut bytes)?,
                k_cache,
                v_cache,
            });
        }

        let alloc_f32 = |be: &mut B, n: usize| -> Result<Buf, String> { be.alloc((n * 4).max(16)).map_err(dev) };
        let n_pred = bs - 1;
        let vocab_size = hp.vocab_size;
        let selector_rank = hp.selector_rank;
        let n_part = n_pred * TOPK_CTAS * 16;
        let out_floats = 2 * n_part + n_pred * selector_rank;
        Ok(Self {
            hp,
            fc,
            hidden_norm,
            norm,
            sel_hidden_proj,
            inv_freq,
            layers,
            max_ctx_rows,
            ctx_proj: alloc_f32(be, max_ctx_rows * h)?,
            ctx_normed: alloc_f32(be, max_ctx_rows * h)?,
            ctx_kv: alloc_f32(be, max_ctx_rows * 2 * nkv * hd)?,
            res: alloc_f32(be, bs * h)?,
            x: alloc_f32(be, bs * h)?,
            x_conv: alloc_f32(be, bs * h)?,
            delta: alloc_f32(be, bs * 4 * ng)?,
            qkv: alloc_f32(be, bs * (nh + 2 * nkv) * hd)?,
            q: alloc_f32(be, bs * nh * hd)?,
            k_blk: alloc_f32(be, bs * nkv * hd)?,
            v_blk: alloc_f32(be, bs * nkv * hd)?,
            attn_o: alloc_f32(be, bs * nh * hd)?,
            sub_out: alloc_f32(be, bs * h)?,
            mlp_act: alloc_f32(be, bs * inter)?,
            logits: alloc_f32(be, n_pred * vocab_size)?,
            draft_out: alloc_f32(be, out_floats)?,
            draft_out_host: vec![0u8; out_floats * 4],
            emb_buf: vec![0.0f32; bs * h],
            emb_mask_init: false,
            ctx_len: 0,
            bytes,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    /// Allocate a reusable snapshot buffer for this drafter's ring KV cache.
    pub fn alloc_kv_snap<B: Qwen4Ops>(&self, be: &mut B) -> Result<DraftKvSnap, String> {
        let kv_bytes = self.hp.sliding_window * self.hp.num_kv_heads * self.hp.head_dim * 2;
        let mut k_cache = Vec::with_capacity(self.layers.len());
        let mut v_cache = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            k_cache.push(be.alloc(kv_bytes).map_err(dev)?);
            v_cache.push(be.alloc(kv_bytes).map_err(dev)?);
        }
        Ok(DraftKvSnap { k_cache, v_cache, ctx_len: 0 })
    }

    /// Copy the current ring KV cache into `snap`.
    pub fn save_kv_snap<B: Qwen4Ops>(&self, be: &mut B, snap: &mut DraftKvSnap) -> Result<(), String> {
        let kv_bytes = self.hp.sliding_window * self.hp.num_kv_heads * self.hp.head_dim * 2;
        for (i, l) in self.layers.iter().enumerate() {
            be.copy(l.k_cache.into(), snap.k_cache[i].into(), kv_bytes).map_err(dev)?;
            be.copy(l.v_cache.into(), snap.v_cache[i].into(), kv_bytes).map_err(dev)?;
        }
        snap.ctx_len = self.ctx_len;
        Ok(())
    }

    /// Restore the ring KV cache from `snap`.
    pub fn restore_kv_snap<B: Qwen4Ops>(&mut self, be: &mut B, snap: &DraftKvSnap) -> Result<(), String> {
        let kv_bytes = self.hp.sliding_window * self.hp.num_kv_heads * self.hp.head_dim * 2;
        for (i, l) in self.layers.iter().enumerate() {
            be.copy(snap.k_cache[i].into(), l.k_cache.into(), kv_bytes).map_err(dev)?;
            be.copy(snap.v_cache[i].into(), l.v_cache.into(), kv_bytes).map_err(dev)?;
        }
        self.ctx_len = snap.ctx_len;
        Ok(())
    }

    /// Project `n_rows` target aux hidden states (`[n_rows, nf * H]`) and write K/V
    /// into the 5-layer ring buffer at positions `pos0 .. pos0 + n_rows`.
    pub fn ingest_ctx<B: Qwen4Ops>(&mut self, be: &mut B, aux: View, n_rows: usize, pos0: usize) -> Result<(), String> {
        if n_rows == 0 {
            return Ok(());
        }
        assert!(n_rows <= self.max_ctx_rows);
        // Enable CUDA-graph pass replay for small decode commits (<= 16 rows);
        // large prompt prefill chunks stay direct automatically.
        be.q4_begin_pass(n_rows).map_err(dev)?;
        let h = self.hp.hidden_size;
        be.linear_q(&self.fc, aux, self.ctx_proj.into(), n_rows).map_err(dev)?;
        be.dflash_rms_norm(&DFlashRmsNorm {
            x: self.ctx_proj.into(),
            res: None,
            w: self.hidden_norm.into(),
            out: self.ctx_normed.into(),
            rows: n_rows,
            h,
            eps: self.hp.rms_norm_eps,
        })
        .map_err(dev)?;
        for l in &self.layers {
            be.linear_q(&l.attn_kv, self.ctx_normed.into(), self.ctx_kv.into(), n_rows).map_err(dev)?;
            be.dflash_kv_write(&DFlashKvWrite {
                kv: self.ctx_kv.into(),
                k_norm: l.k_norm.into(),
                inv_freq: self.inv_freq.into(),
                k_cache: l.k_cache.into(),
                v_cache: l.v_cache.into(),
                rows: n_rows,
                pos0,
                n_kv: self.hp.num_kv_heads,
                hd: self.hp.head_dim,
                win: self.hp.sliding_window,
                eps: self.hp.rms_norm_eps,
            })
            .map_err(dev)?;
        }
        self.ctx_len = pos0 + n_rows;
        Ok(())
    }

    /// Run the 5-layer DFlash2 forward pass on `[anchor_token, mask * (block_size - 1)]`
    /// and return `block_size - 1` (7) greedy drafted tokens via `CandidateSelector`.
    pub fn draft_greedy<B: Qwen4Ops>(
        &mut self,
        be: &mut B,
        draft_model: &DFlashModel,
        target_model: &Qwen4Model,
        target_head: &QMat,
        anchor_token: u32,
    ) -> Result<Vec<u32>, String> {
        let (h, nh, nkv, hd, bs, gs) = (
            self.hp.hidden_size,
            self.hp.num_heads,
            self.hp.num_kv_heads,
            self.hp.head_dim,
            self.hp.block_size,
            self.hp.conv_group_size,
        );
        // 1. Embed [anchor, mask, mask, ...] on host using target token_embd
        //    (rows 1..bs are constant mask_token_id and cached once).
        let te = &target_model.weights().token_embd;
        te.decode_row(anchor_token as usize, &mut self.emb_buf[0..h]);
        if !self.emb_mask_init {
            let mask_id = self.hp.mask_token_id as usize;
            te.decode_row(mask_id, &mut self.emb_buf[h..2 * h]);
            for r in 2..bs {
                self.emb_buf.copy_within(h..2 * h, r * h);
            }
            self.emb_mask_init = true;
        }
        be.upload_f32(self.res.into(), &self.emb_buf).map_err(dev)?;
        // Record the entire fixed-shape bs-row draft pass (~65 launches) as one CUDA graph
        // (only the 10 ctx_len scalar nodes update in place per step).
        be.q4_begin_pass(bs).map_err(dev)?;

        // 2. Five DFlash2 decoder layers
        let scale = (hd as f32).powf(-0.5);
        for (li, l) in self.layers.iter().enumerate() {
            if li == 0 {
                be.dflash_rms_norm(&DFlashRmsNorm { x: self.res.into(), res: None, w: l.attn_norm.into(), out: self.x.into(), rows: bs, h, eps: self.hp.rms_norm_eps })
                    .map_err(dev)?;
            } else {
                // Fold previous layer's mlp_fin into residual + input_layernorm
                be.dflash_rms_norm(&DFlashRmsNorm { x: self.sub_out.into(), res: Some(self.res.into()), w: l.attn_norm.into(), out: self.x.into(), rows: bs, h, eps: self.hp.rms_norm_eps })
                    .map_err(dev)?;
            }
            // Attention conv prepare
            be.linear_q(&l.attn_conv_proj, self.x.into(), self.delta.into(), bs).map_err(dev)?;
            be.dflash_grouped_conv(&DFlashConv { x: self.x.into(), delta: self.delta.into(), base: l.attn_conv_base.into(), out: self.x_conv.into(), rows: bs, h, side: 0, block_size: bs, group_size: gs })
                .map_err(dev)?;
            // QKV + prep + causal SWA attention + O proj
            be.linear_q(&l.attn_qkv, self.x_conv.into(), self.qkv.into(), bs).map_err(dev)?;
            be.dflash_qkv_prep(&DFlashQkvPrep {
                qkv: self.qkv.into(),
                q_norm: l.q_norm.into(),
                k_norm: l.k_norm.into(),
                inv_freq: self.inv_freq.into(),
                q_out: self.q.into(),
                k_out: self.k_blk.into(),
                v_out: self.v_blk.into(),
                rows: bs,
                pos0: self.ctx_len,
                n_head: nh,
                n_kv: nkv,
                hd,
                eps: self.hp.rms_norm_eps,
            })
            .map_err(dev)?;
            be.dflash_attn(&DFlashAttn {
                q: self.q.into(),
                k_blk: self.k_blk.into(),
                v_blk: self.v_blk.into(),
                k_cache: l.k_cache.into(),
                v_cache: l.v_cache.into(),
                out: self.attn_o.into(),
                rows: bs,
                ctx_len: self.ctx_len,
                n_head: nh,
                n_kv: nkv,
                hd,
                win: self.hp.sliding_window,
                scale,
            })
            .map_err(dev)?;
            be.linear_q(&l.attn_out, self.attn_o.into(), self.x_conv.into(), bs).map_err(dev)?;
            // Attention conv finish -> residual add + post_attention_layernorm
            be.dflash_grouped_conv(&DFlashConv { x: self.x_conv.into(), delta: self.delta.into(), base: l.attn_conv_base.into(), out: self.sub_out.into(), rows: bs, h, side: 1, block_size: bs, group_size: gs })
                .map_err(dev)?;
            be.dflash_rms_norm(&DFlashRmsNorm { x: self.sub_out.into(), res: Some(self.res.into()), w: l.ffn_norm.into(), out: self.x.into(), rows: bs, h, eps: self.hp.rms_norm_eps })
                .map_err(dev)?;
            // MLP conv prepare + SwiGLU + MLP conv finish
            be.linear_q(&l.mlp_conv_proj, self.x.into(), self.delta.into(), bs).map_err(dev)?;
            be.dflash_grouped_conv(&DFlashConv { x: self.x.into(), delta: self.delta.into(), base: l.mlp_conv_base.into(), out: self.x_conv.into(), rows: bs, h, side: 0, block_size: bs, group_size: gs })
                .map_err(dev)?;
            be.linear_q_glu(&l.ffn_glu, self.x_conv.into(), self.mlp_act.into(), bs).map_err(dev)?;
            be.linear_q(&l.ffn_down, self.mlp_act.into(), self.x_conv.into(), bs).map_err(dev)?;
            be.dflash_grouped_conv(&DFlashConv { x: self.x_conv.into(), delta: self.delta.into(), base: l.mlp_conv_base.into(), out: self.sub_out.into(), rows: bs, h, side: 1, block_size: bs, group_size: gs })
                .map_err(dev)?;
        }

        // 3. Final norm -> hidden[0..bs]; slots 1..bs (n_pred = 7 rows) predict drafts
        be.dflash_rms_norm(&DFlashRmsNorm { x: self.sub_out.into(), res: Some(self.res.into()), w: self.norm.into(), out: self.x.into(), rows: bs, h, eps: self.hp.rms_norm_eps })
            .map_err(dev)?;
        let n_pred = bs - 1;
        let pred_view = View::from(self.x).add_f32(h);

        // 4. Borrow target lm_head on 7 rows + GPU partial top-16 + hidden_projection
        let n_part = n_pred * TOPK_CTAS * 16;
        let topk_vals_v = View::from(self.draft_out);
        let topk_ids_v = topk_vals_v.add_f32(n_part);
        let hproj_v = topk_ids_v.add_f32(n_part);
        be.linear_q(target_head, pred_view, self.logits.into(), n_pred).map_err(dev)?;
        be.dflash_topk16_part(&DFlashTopk16 {
            logits: self.logits.into(),
            vals: topk_vals_v,
            ids: topk_ids_v,
            rows: n_pred,
            vocab: self.hp.vocab_size,
            n_ctas: TOPK_CTAS,
        })
        .map_err(dev)?;
        be.linear_q(&self.sel_hidden_proj, pred_view, hproj_v, n_pred).map_err(dev)?;

        // Download all three outputs in ONE contiguous D2H transfer (flushes + replays graph)
        be.download(self.draft_out.into(), &mut self.draft_out_host).map_err(dev)?;
        let vals_bytes = &self.draft_out_host[..n_part * 4];
        let ids_bytes = &self.draft_out_host[n_part * 4..2 * n_part * 4];
        let hproj_bytes = &self.draft_out_host[2 * n_part * 4..];

        // 5. Reduce to global top-K per slot and walk CandidateSelector greedy path on host
        let topk = self.hp.selector_top_k;
        let rank = self.hp.selector_rank;
        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut ph = vec![0.0f32; rank];
        let mut prev_tok = anchor_token;
        let mut drafts = Vec::with_capacity(n_pred);

        for slot in 0..n_pred {
            let base = slot * TOPK_CTAS * 16;
            let mut cands: Vec<(f32, u32)> = (0..TOPK_CTAS * 16)
                .map(|j| {
                    let o = (base + j) * 4;
                    let v = f32::from_le_bytes([vals_bytes[o], vals_bytes[o + 1], vals_bytes[o + 2], vals_bytes[o + 3]]);
                    let id = u32::from_le_bytes([ids_bytes[o], ids_bytes[o + 1], ids_bytes[o + 2], ids_bytes[o + 3]]);
                    (v, id)
                })
                .collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            cands.truncate(topk);

            draft_model.pred_row(prev_tok, &mut pred_vec);
            let hp_off = slot * rank * 4;
            for r in 0..rank {
                let o = hp_off + r * 4;
                let hval = f32::from_le_bytes([hproj_bytes[o], hproj_bytes[o + 1], hproj_bytes[o + 2], hproj_bytes[o + 3]]);
                ph[r] = pred_vec[r] * hval;
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_tok = cands[0].1;
            for &(unary, cid) in &cands {
                draft_model.succ_row(cid, &mut succ_vec);
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += ph[r] * succ_vec[r];
                }
                let score = unary + dot;
                if score > best_score {
                    best_score = score;
                    best_tok = cid;
                }
            }
            drafts.push(best_tok);
            prev_tok = best_tok;
        }
        Ok(drafts)
    }
}
