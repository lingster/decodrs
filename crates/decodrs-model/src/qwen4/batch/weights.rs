//! The model's tensors on a backend, each on the part (card) of its block:
//! quantized matrices through `load_qmat` (gate/up pairs of one format
//! stacked with `load_qmat_glu`), small dense matrices as stored (F32 /
//! BF16; other types as F32), vectors as f32, all through
//! [`Qwen4Ops::q4_load_dense`]. Read through the CPU reference's
//! [`Qwen4Weights`], which checks every shape. `token_embd` and the n-gram
//! table stay on the host (spec 9).

use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{Buf, DType, QMat};

use super::super::hparams::Qwen4Hparams;
use super::super::weights::{BlockWeights, Mixer, MtpWeights, Qwen4Weights};
use super::memory::dev;
use super::paged_exp::PagedExperts;
use super::upload::Up;

/// A small dense matrix `[rows][cols]` of `dtype`.
#[derive(Clone, Copy, Debug)]
pub struct Dense {
    pub buf: Buf,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
}

/// A gate/up pair: one stacked matrix when both have one format, else two.
pub enum Glu {
    Fused(QMat),
    Split { gate: QMat, up: QMat },
}

/// A hyper-connection mixer's projections: dense (F32 / BF16, the fused
/// `q4_mix`) or quantized (Qwen4-35B-A3B's Q8_0 / Q6_K, `q4_mix_q`).
pub enum HcProj {
    Dense { down: Buf, up: Buf, inject: Option<Buf>, dtype: DType },
    Quant { down: QMat, up: QMat, inject: Option<QMat> },
}

pub struct DevHc {
    pub norm: Buf,
    pub proj: HcProj,
}

pub struct DevGdn {
    pub qkv: QMat,
    pub gate: QMat,
    pub alpha: Dense,
    pub beta: Dense,
    pub taps: Buf,
    pub dt_bias: Buf,
    pub a: Buf,
    pub norm: Buf,
    pub out: QMat,
}

pub struct DevIdx {
    pub q_proj: Dense,
    pub k_proj: Dense,
    pub q_norm: Buf,
    pub k_norm: Buf,
}

pub struct DevAttn {
    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wo: QMat,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub idx: Option<DevIdx>,
}

pub enum DevMixer {
    Gdn(DevGdn),
    Attn(DevAttn),
}

/// A projection kept quantized (`linear_q`) or dense (F32 / BF16, `q4_linear_small`).
pub enum Proj {
    Q(QMat),
    D(Dense),
}

pub struct DevPle {
    pub key: Proj,
    pub value: Dense,
    pub norm_key: Buf,
    pub norm_query: Buf,
    pub norm_conv: Buf,
    pub taps: Buf,
}

pub struct DevMoe {
    /// `[n_expert][n_embd]` and `[n_embd]` of `dtype`.
    pub router: Buf,
    pub shared_gate: Buf,
    pub dtype: DType,
    pub experts: Glu,
    pub down: QMat,
    /// Optional host-backed LRU expert cache (`DECODRS_Q4_EXPERT_CACHE=<slots>`).
    pub paged: Option<PagedExperts>,
    /// Shared expert gate, up (always two matrices: `linear_q_glu_down`) and down.
    pub sh_gate: QMat,
    pub sh_up: QMat,
    pub shared_down: QMat,
}

pub struct DevBlock {
    pub hc_attn: DevHc,
    pub hc_ffn: DevHc,
    pub mixer: DevMixer,
    pub ple: Option<DevPle>,
    pub moe: DevMoe,
}

pub struct DevWeights {
    pub blocks: Vec<DevBlock>,
    pub hc_head: DevHc,
    pub output: QMat,
    /// RoPE table of each part in use, `[n_ctx][n_rot / 2][2]`.
    pub rope: Vec<Buf>,
    /// Bytes uploaded.
    pub bytes: usize,
    /// True if any MoE layer uses host-backed LRU paged experts.
    pub has_paged_experts: bool,
}

impl DevWeights {
    /// Upload every weight, block `il` to part `il >= split`. Uploads are
    /// verified unless `DECODRS_VERIFY_UPLOAD=0`.
    pub fn upload<B: Qwen4Ops>(be: &mut B, hp: &Qwen4Hparams, w: &Qwen4Weights, split: usize, n_ctx: usize) -> Result<DevWeights, String> {
        Self::upload_with_cache(be, hp, w, split, n_ctx, None)
    }

    /// Like [`Self::upload`], with optional per-layer GPU LRU expert cache `expert_cache_slots`
    /// (`Some(slots)` where `k <= slots < n_expert` keeps only `slots` experts/layer on GPU).
    pub fn upload_with_cache<B: Qwen4Ops>(
        be: &mut B,
        hp: &Qwen4Hparams,
        w: &Qwen4Weights,
        split: usize,
        n_ctx: usize,
        expert_cache_slots: Option<usize>,
    ) -> Result<DevWeights, String> {
        let verify = std::env::var("DECODRS_VERIFY_UPLOAD").map_or(true, |v| v != "0");
        be.set_verify_uploads(verify);
        let before = decodrs_gpu::verify::mismatches();
        let t = std::time::Instant::now();
        let mut up = Up { be, bytes: 0, verify };
        let cache = expert_cache_slots.filter(|&s| s >= hp.n_expert_used && s < hp.n_expert);
        let r = Self::upload_all(&mut up, hp, w, split, n_ctx, cache);
        let bytes = up.bytes;
        be.set_verify_uploads(false);
        let found = decodrs_gpu::verify::mismatches() - before;
        if r.is_ok() {
            let paged_msg = match cache {
                Some(s) => format!(", paged experts: {s}/{} slots per layer", hp.n_expert),
                None => String::new(),
            };
            eprintln!(
                "qwen4: weights uploaded, {:.2} GiB in {:.1} s ({}; {found} chunk(s) arrived wrong and were re-uploaded{paged_msg})",
                bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f64(),
                if verify { "verified" } else { "not verified: DECODRS_VERIFY_UPLOAD=0" }
            );
        }
        r.map(|mut d| {
            d.bytes = bytes;
            d
        })
    }

    fn upload_block<B: Qwen4Ops>(
        up: &mut Up<'_, B>,
        hp: &Qwen4Hparams,
        b: &BlockWeights,
        expert_cache_slots: Option<usize>,
    ) -> Result<DevBlock, String> {
        let mixer = match &b.mixer {
            Mixer::Gdn(g) => DevMixer::Gdn(DevGdn {
                qkv: up.qmat(&g.qkv, 1)?,
                gate: up.qmat(&g.gate, 1)?,
                alpha: up.dense(&g.alpha)?,
                beta: up.dense(&g.beta)?,
                taps: up.vec(&g.conv)?,
                dt_bias: up.vec(&g.dt_bias)?,
                a: up.vec(&g.a)?,
                norm: up.vec(&g.norm)?,
                out: up.qmat(&g.out, 1)?,
            }),
            Mixer::Attn(a) => DevMixer::Attn(DevAttn {
                wq: up.qmat(&a.wq, 1)?,
                wk: up.qmat(&a.wk, 1)?,
                wv: up.qmat(&a.wv, 1)?,
                wo: up.qmat(&a.wo, 1)?,
                q_norm: up.vec(&a.q_norm)?,
                k_norm: up.vec(&a.k_norm)?,
                idx: match &a.indexer {
                    Some(i) => Some(DevIdx { q_proj: up.dense(&i.q_proj)?, k_proj: up.dense(&i.k_proj)?, q_norm: up.vec(&i.q_norm)?, k_norm: up.vec(&i.k_norm)? }),
                    None => None,
                },
            }),
        };
        let ple = match &b.ple {
            Some(p) => Some(DevPle {
                key: up.proj(&p.key)?,
                value: up.dense(&p.value)?,
                norm_key: up.vec(&p.norm_key)?,
                norm_query: up.vec(&p.norm_query)?,
                norm_conv: up.vec(&p.norm_conv)?,
                taps: up.vec(&p.conv)?,
            }),
            None => None,
        };
        let m = &b.moe;
        let (router, shared_gate, dtype) = up.router(&m.gate_inp, &m.gate_inp_sh)?;
        let can_page = m.gate.ggml_type() == m.up.ggml_type()
            && match (&m.gate_scale, &m.up_scale) {
                (None, None) => true,
                (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                _ => false,
            };
        let (experts, down, paged) = if let (Some(slots), true) = (expert_cache_slots, can_page) {
            let pe = PagedExperts::build(
                up.be,
                &m.gate,
                &m.up,
                &m.down,
                hp.n_ff_exp,
                hp.n_expert,
                slots,
                m.gate_scale.as_deref(),
                m.up_scale.as_deref(),
                m.down_scale.as_deref(),
            )?;
            up.bytes += pe.dev_bytes;
            let (glu, down) = (Glu::Fused(pe.glu), pe.down);
            (glu, down, Some(pe))
        } else {
            let experts = up.glu(&m.gate, &m.up, hp.n_ff_exp, hp.n_expert, m.gate_scale.as_deref(), m.up_scale.as_deref())?;
            let down = up.qmat_scaled(&m.down, hp.n_expert, m.down_scale.as_deref())?;
            (experts, down, None)
        };
        let moe = DevMoe {
            router,
            shared_gate,
            dtype,
            experts,
            down,
            paged,
            sh_gate: up.qmat(&m.gate_sh, 1)?,
            sh_up: up.qmat(&m.up_sh, 1)?,
            shared_down: up.qmat(&m.down_sh, 1)?,
        };
        Ok(DevBlock { hc_attn: up.hc(&b.hc_attn)?, hc_ffn: up.hc(&b.hc_ffn)?, mixer, ple, moe })
    }

    /// Upload the built-in MTP block (`blk.{n_layer}.*`) onto `part`, reusing
    /// the target's `output` head and `rope` table with zero duplicate VRAM.
    pub fn upload_mtp<B: Qwen4Ops>(
        be: &mut B,
        hp: &Qwen4Hparams,
        mtp: &MtpWeights,
        part: usize,
        output: QMat,
        rope: Buf,
        expert_cache_slots: Option<usize>,
    ) -> Result<(DevWeights, Buf, Buf, QMat, usize), String> {
        let verify = std::env::var("DECODRS_VERIFY_UPLOAD").map_or(true, |v| v != "0");
        be.set_verify_uploads(verify);
        let mut up = Up { be, bytes: 0, verify };
        let cache = expert_cache_slots.filter(|&s| s >= hp.n_expert_used && s < hp.n_expert);
        let res = (|| -> Result<(DevWeights, Buf, Buf, QMat), String> {
            up.be.place_hint(part, 2).map_err(dev)?;
            let enorm = up.vec(&mtp.enorm)?;
            let hnorm = up.vec(&mtp.hnorm)?;
            let eh_proj = up.qmat(&mtp.eh_proj, 1)?;
            let block = Self::upload_block(&mut up, hp, &mtp.block, cache)?;
            let hc_head = up.hc(&mtp.hc_head)?;
            let has_paged_experts = block.moe.paged.is_some();
            let dw = DevWeights { blocks: vec![block], hc_head, output, rope: vec![rope], bytes: up.bytes, has_paged_experts };
            Ok((dw, enorm, hnorm, eh_proj))
        })();
        let bytes = up.bytes;
        be.set_verify_uploads(false);
        let (mut dw, enorm, hnorm, eh_proj) = res?;
        dw.bytes = bytes;
        Ok((dw, enorm, hnorm, eh_proj, bytes))
    }

    fn upload_all<B: Qwen4Ops>(
        up: &mut Up<'_, B>,
        hp: &Qwen4Hparams,
        w: &Qwen4Weights,
        split: usize,
        n_ctx: usize,
        expert_cache_slots: Option<usize>,
    ) -> Result<DevWeights, String> {
        let table = decodrs_gpu::q4::rope_table(n_ctx, hp.n_rot, hp.rope_freq_base);
        let parts = if split >= hp.n_layer { 1 } else { 2 };
        let mut rope = Vec::with_capacity(parts);
        for p in 0..parts {
            up.be.place_hint(p, 2).map_err(dev)?;
            rope.push(up.vec(&table)?);
        }
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for (il, b) in w.blocks.iter().enumerate() {
            up.be.place_hint((il >= split) as usize, 2).map_err(dev)?;
            blocks.push(Self::upload_block(up, hp, b, expert_cache_slots)?);
        }
        up.be.place_hint(parts - 1, 2).map_err(dev)?;
        let hc_head = up.hc(&w.hc_head)?;
        let output = up.qmat(&w.output, 1)?;
        let has_paged_experts = blocks.iter().any(|b| b.moe.paged.is_some());
        Ok(DevWeights { blocks, hc_head, output, rope, bytes: 0, has_paged_experts })
    }
}

/// The format of a quantized matrix.
pub fn qfmt(ty: u32, name: &str) -> Result<QFmt, String> {
    QFmt::from_ggml(ty).ok_or_else(|| format!("qwen4 batch: {name}: ggml type {ty} has no device format"))
}
