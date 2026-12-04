//! The tensors of a `qwen3` file, shapes checked against upstream's
//! `llama_model_qwen3::load_arch_tensors`. Matrices stay packed in the mmap
//! ([`Mat`]: F32, F16, BF16 or Q8_0), vectors are read as f32.

use std::sync::Arc;

use decodrs_gguf::GgufFile;

use super::hparams::Qwen3Hparams;
use crate::hparams::ModelError;
use crate::inkling::mat::{load_vec, Mat};

pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    /// `[n_head * hd][n_embd]`, `[n_head_kv * hd][n_embd]` x 2.
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    /// `[n_embd][n_head * hd]`.
    pub wo: Mat,
    /// `[hd]` per-head RMS norm weights of the queries and keys.
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    /// `[n_ff][n_embd]` x 2, `[n_embd][n_ff]`.
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

pub struct Weights {
    /// `[n_vocab][n_embd]`.
    pub tok_embd: Mat,
    pub output_norm: Vec<f32>,
    /// `[n_vocab][n_embd]`: `token_embd` itself when the file ties them.
    pub output: Mat,
    pub layers: Vec<LayerWeights>,
}

impl Weights {
    pub fn load(g: &Arc<GgufFile>, hp: &Qwen3Hparams) -> Result<Self, ModelError> {
        let (ne, nq, nkv, nff, hd) = (hp.n_embd, hp.n_embd_q(), hp.n_embd_kv(), hp.n_ff, hp.head_dim);
        let tok_embd = Mat::load(g, "token_embd.weight", ne, hp.n_vocab)?;
        let output = if hp.tied_output { tok_embd.clone() } else { Mat::load(g, "output.weight", ne, hp.n_vocab)? };
        let layers = (0..hp.n_layer)
            .map(|il| {
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                Ok(LayerWeights {
                    attn_norm: load_vec(g, &n("attn_norm"), ne)?,
                    wq: Mat::load(g, &n("attn_q"), ne, nq)?,
                    wk: Mat::load(g, &n("attn_k"), ne, nkv)?,
                    wv: Mat::load(g, &n("attn_v"), ne, nkv)?,
                    wo: Mat::load(g, &n("attn_output"), nq, ne)?,
                    q_norm: load_vec(g, &n("attn_q_norm"), hd)?,
                    k_norm: load_vec(g, &n("attn_k_norm"), hd)?,
                    ffn_norm: load_vec(g, &n("ffn_norm"), ne)?,
                    gate: Mat::load(g, &n("ffn_gate"), ne, nff)?,
                    up: Mat::load(g, &n("ffn_up"), ne, nff)?,
                    down: Mat::load(g, &n("ffn_down"), nff, ne)?,
                })
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(Weights { tok_embd, output_norm: load_vec(g, "output_norm.weight", ne)?, output, layers })
    }
}
