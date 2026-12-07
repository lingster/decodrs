//! The tensors of a `qwen4exp` GGUF (both shards), with the shapes upstream's
//! `load_arch_tensors` asks for. Matrices stay packed in the mmap ([`Mat`],
//! rows decoded on demand, experts included); norms, conv taps and the
//! per-head scalars are read into `Vec<f32>`.

use crate::hparams::ModelError;
use crate::inkling::mat::{load_vec, Mat};

use super::hparams::Qwen4Hparams;
use super::split::Shards;

/// One hyper-connection mixer: grouped norm gamma `[hc][n_embd]`, `down`
/// (hc*n_embd -> low rank), `up` (low rank -> hc*n_embd), and the `inject`
/// rows (hc*n_embd -> hc) of the per-stream scatter weights (absent on the
/// output mixer).
pub struct HcWeights {
    pub norm: Vec<f32>,
    pub down: Mat,
    pub up: Mat,
    pub inject: Option<Mat>,
}

pub struct GdnWeights {
    /// `[q | k | v]` input projection (n_embd -> conv channels).
    pub qkv: Mat,
    /// Output gate `z` (n_embd -> d_inner).
    pub gate: Mat,
    pub beta: Mat,
    pub alpha: Mat,
    /// Depthwise conv taps `[channel][kernel]`, tap `kernel-1` = current token.
    pub conv: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `-exp(A_log)` per value head.
    pub a: Vec<f32>,
    pub norm: Vec<f32>,
    pub out: Mat,
}

pub struct IndexerWeights {
    pub q_proj: Mat,
    pub k_proj: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct AttnWeights {
    /// Per head `[query(head_dim) | gate(head_dim)]`.
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Present on blocks with a compress ratio (QSA).
    pub indexer: Option<IndexerWeights>,
}

pub struct PleWeights {
    /// n_embd -> hc*n_embd.
    pub key: Mat,
    pub value: Mat,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// Depthwise conv taps `[channel][kernel]` (hc*n_embd channels).
    pub conv: Vec<f32>,
}

pub enum Mixer {
    Gdn(GdnWeights),
    Attn(AttnWeights),
}

pub struct MoeWeights {
    pub gate_inp: Mat,
    /// Expert tensors, `[n_expert]` stacked; use [`Mat::expert`].
    pub up: Mat,
    pub gate: Mat,
    pub down: Mat,
    /// Optional per-expert output scales (length `n_expert`, e.g. NVFP4 `weight_scale_2`).
    pub up_scale: Option<Vec<f32>>,
    pub gate_scale: Option<Vec<f32>>,
    pub down_scale: Option<Vec<f32>>,
    pub up_sh: Mat,
    pub gate_sh: Mat,
    pub down_sh: Mat,
    /// One logit per token: `sigmoid(gate_inp_sh . x)` scales the shared expert.
    pub gate_inp_sh: Vec<f32>,
}

pub struct BlockWeights {
    pub hc_attn: HcWeights,
    pub hc_ffn: HcWeights,
    pub mixer: Mixer,
    pub ple: Option<PleWeights>,
    pub moe: MoeWeights,
}

pub struct Qwen4Weights {
    pub token_embd: Mat,
    pub output: Mat,
    pub hc_head: HcWeights,
    /// The n-gram table `[rows][head_dim]` (second shard).
    pub ple_table: Option<Mat>,
    pub blocks: Vec<BlockWeights>,
}

/// Built-in Qwen4 NextN / MTP layer weights (`blk.{n_layer}.*`), loaded on demand
/// when `--spec-type draft-mtp` is enabled.
pub struct MtpWeights {
    pub block: BlockWeights,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: Mat,
    pub hc_head: HcWeights,
}

impl MtpWeights {
    pub fn load(s: &Shards, hp: &Qwen4Hparams) -> Result<Option<Self>, ModelError> {
        if hp.nextn_predict_layers == 0 {
            return Ok(None);
        }
        let il = hp.n_layer;
        let b = |name: &str| format!("blk.{il}.{name}");
        if s.find(&b("nextn.eh_proj.weight")).is_none() {
            return Ok(None);
        }
        let l = Loader { s };
        let ne = hp.n_embd;
        let hd = hp.hc_dim();
        let block = load_block_with(&l, hp, il, false, hp.mtp_compress, false)?;
        let enorm = l.vec(&b("nextn.enorm.weight"), ne)?;
        let hnorm = l.vec(&b("nextn.hnorm.weight"), hd)?;
        let eh_proj = l.mat(&b("nextn.eh_proj.weight"), 2 * ne, ne)?;
        let hc_head = l.hc(&b("nextn.hc_head"), hp, false)?;
        Ok(Some(Self { block, enorm, hnorm, eh_proj, hc_head }))
    }
}

struct Loader<'a> {
    s: &'a Shards,
}

impl Loader<'_> {
    fn mat(&self, name: &str, n_in: usize, n_out: usize) -> Result<Mat, ModelError> {
        Mat::load(self.s.get(name)?.0, name, n_in, n_out)
    }
    fn experts(&self, name: &str, n_in: usize, n_out: usize, n: usize) -> Result<Mat, ModelError> {
        Mat::load_experts(self.s.get(name)?.0, name, n_in, n_out, n)
    }
    fn vec(&self, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
        load_vec(self.s.get(name)?.0, name, len)
    }
    fn vec_opt(&self, name: &str, len: usize) -> Result<Option<Vec<f32>>, ModelError> {
        match self.s.find(name) {
            Some((g, _)) => load_vec(g, name, len).map(Some),
            None => Ok(None),
        }
    }
    /// Two projections of one input: stored apart (`a`, `b`) or fused (`ab`,
    /// the rows of `a` then those of `b`, upstream's `create_merged`).
    fn pair(&self, ab: &str, a: &str, b: &str, n_in: usize, n_a: usize, n_b: usize) -> Result<(Mat, Mat), ModelError> {
        if self.s.find(ab).is_some() {
            let m = self.mat(ab, n_in, n_a + n_b)?;
            return Ok((m.rows(0, n_a), m.rows(n_a, n_b)));
        }
        Ok((self.mat(a, n_in, n_a)?, self.mat(b, n_in, n_b)?))
    }
    fn hc(&self, p: &str, hp: &Qwen4Hparams, inject: bool) -> Result<HcWeights, ModelError> {
        let (d, lr) = (hp.hc_dim(), hp.hc_low_rank);
        let w = |s: &str| format!("{p}_{s}.weight");
        let (down, inject) = if inject {
            let (dn, inj) = self.pair(&w("down_inject"), &w("down"), &w("inject"), d, lr, hp.hc)?;
            (dn, Some(inj))
        } else {
            (self.mat(&w("down"), d, lr)?, None)
        };
        Ok(HcWeights { norm: self.vec(&w("norm"), d)?, down, up: self.mat(&w("up"), lr, d)?, inject })
    }
}

impl Qwen4Weights {
    pub fn load(s: &Shards, hp: &Qwen4Hparams) -> Result<Self, ModelError> {
        let l = Loader { s };
        let ne = hp.n_embd;
        let output = if s.find("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let ple_table = match &hp.ple {
            None => None,
            Some(p) => {
                let (_, t) = s.get("per_layer_token_embd.weight")?;
                let rows = t.dims[1] as usize;
                let need = (0..p.n_heads()).map(|h| p.head_offsets[h] + p.head_vocab_sizes[h]).max().unwrap_or(0);
                if (rows as u64) < need {
                    return Err(ModelError::Unsupported(format!("PLE table has {rows} rows, heads need {need}")));
                }
                if s.find("per_layer_token_embd.scale").is_some() {
                    return Err(ModelError::Unsupported("scaled (FP8) PLE table".into()));
                }
                Some(l.mat("per_layer_token_embd.weight", p.head_dim, rows)?)
            }
        };
        let blocks = (0..hp.n_layer).map(|il| load_block(&l, hp, il)).collect::<Result<_, _>>()?;
        Ok(Qwen4Weights {
            token_embd: l.mat("token_embd.weight", ne, hp.n_vocab)?,
            output: l.mat(output, ne, hp.n_vocab)?,
            hc_head: l.hc("output_hc", hp, false)?,
            ple_table,
            blocks,
        })
    }
}

fn load_block(l: &Loader<'_>, hp: &Qwen4Hparams, il: usize) -> Result<BlockWeights, ModelError> {
    load_block_with(l, hp, il, hp.recurrent[il], hp.compress[il], hp.ple.as_ref().is_some_and(|p| p.layer == il))
}

fn load_block_with(l: &Loader<'_>, hp: &Qwen4Hparams, il: usize, is_recr: bool, compress: usize, has_ple: bool) -> Result<BlockWeights, ModelError> {
    let b = |s: &str| format!("blk.{il}.{s}");
    let ne = hp.n_embd;
    let mixer = if is_recr {
        let (conv_dim, nv, inner) = (hp.gdn_conv_dim(), hp.gdn_v_heads(), hp.ssm_d_inner);
        let (qkv, gate) = l.pair(&b("attn_qkv_gate.weight"), &b("attn_qkv.weight"), &b("attn_gate.weight"), ne, conv_dim, inner)?;
        let (beta, alpha) = l.pair(&b("ssm_beta_alpha.weight"), &b("ssm_beta.weight"), &b("ssm_alpha.weight"), ne, nv, nv)?;
        Mixer::Gdn(GdnWeights {
            qkv,
            gate,
            beta,
            alpha,
            conv: l.vec(&b("ssm_conv1d.weight"), conv_dim * hp.ssm_d_conv)?,
            dt_bias: l.vec(&b("ssm_dt.bias"), nv)?,
            a: l.vec(&b("ssm_a"), nv)?,
            norm: l.vec(&b("ssm_norm.weight"), hp.gdn_head_dim())?,
            out: l.mat(&b("ssm_out.weight"), inner, ne)?,
        })
    } else {
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let indexer = if compress > 0 {
            let id = hp.idx_head_dim;
            Some(IndexerWeights {
                q_proj: l.mat(&b("indexer.q_proj.weight"), ne, hp.idx_n_head * id)?,
                k_proj: l.mat(&b("indexer.k_proj.weight"), ne, id)?,
                q_norm: l.vec(&b("indexer.q_norm.weight"), id)?,
                k_norm: l.vec(&b("indexer.k_norm.weight"), id)?,
            })
        } else {
            None
        };
        Mixer::Attn(AttnWeights {
            wq: l.mat(&b("attn_q.weight"), ne, 2 * nh * hd)?,
            wk: l.mat(&b("attn_k.weight"), ne, nkv * hd)?,
            wv: l.mat(&b("attn_v.weight"), ne, nkv * hd)?,
            wo: l.mat(&b("attn_output.weight"), nh * hd, ne)?,
            q_norm: l.vec(&b("attn_q_norm.weight"), hd)?,
            k_norm: l.vec(&b("attn_k_norm.weight"), hd)?,
            indexer,
        })
    };
    let ple = match &hp.ple {
        Some(p) if has_ple => Some(PleWeights {
            key: l.mat(&b("ple_key.weight"), ne, hp.hc_dim())?,
            value: l.mat(&b("ple_value.weight"), ne, ne)?,
            norm_key: l.vec(&b("ple_norm_key.weight"), hp.hc_dim())?,
            norm_query: l.vec(&b("ple_norm_query.weight"), hp.hc_dim())?,
            norm_conv: l.vec(&b("ple_norm_conv.weight"), hp.hc_dim())?,
            conv: l.vec(&b("ple_conv1d.weight"), hp.hc_dim() * p.conv_kernel)?,
        }),
        _ => None,
    };
    let (nff, nsh, nx) = (hp.n_ff_exp, hp.n_ff_shexp, hp.n_expert);
    let gu_scale = l.vec_opt(&b("ffn_gate_up_exps.scale"), nx)?;
    let gate_scale = l.vec_opt(&b("ffn_gate_exps.scale"), nx)?.or_else(|| gu_scale.clone());
    let up_scale = l.vec_opt(&b("ffn_up_exps.scale"), nx)?.or(gu_scale);
    let down_scale = l.vec_opt(&b("ffn_down_exps.scale"), nx)?;
    let moe = MoeWeights {
        gate_inp: l.mat(&b("ffn_gate_inp.weight"), ne, nx)?,
        up: l.experts(&b("ffn_up_exps.weight"), ne, nff, nx)?,
        gate: l.experts(&b("ffn_gate_exps.weight"), ne, nff, nx)?,
        down: l.experts(&b("ffn_down_exps.weight"), nff, ne, nx)?,
        up_scale,
        gate_scale,
        down_scale,
        up_sh: l.mat(&b("ffn_up_shexp.weight"), ne, nsh)?,
        gate_sh: l.mat(&b("ffn_gate_shexp.weight"), ne, nsh)?,
        down_sh: l.mat(&b("ffn_down_shexp.weight"), nsh, ne)?,
        gate_inp_sh: l.vec(&b("ffn_gate_inp_shexp.weight"), ne)?,
    };
    Ok(BlockWeights { hc_attn: l.hc(&b("hc_attn"), hp, true)?, hc_ffn: l.hc(&b("hc_ffn"), hp, true)?, mixer, ple, moe })
}
