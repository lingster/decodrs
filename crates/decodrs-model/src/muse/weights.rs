//! Tensors of a `muse-glimmer` GGUF, checked against upstream
//! `llama_model_muse_glimmer::load_arch_tensors`.

use std::sync::Arc;

use decodrs_gguf::GgufFile;

use super::hparams::MuseHparams;
use crate::hparams::ModelError;
use crate::inkling::mat::{load_vec, load_vec_opt, Mat};

pub struct MuseLayerWeights {
    pub attn_norm: Vec<f32>,
    pub attn_post_norm: Vec<f32>,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wgate: Mat,
    pub wo: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_post_norm: Vec<f32>,
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

pub struct MuseWeights {
    pub tok_embd: Mat,
    pub output_norm: Vec<f32>,
    pub output: Mat,
    pub layers: Vec<MuseLayerWeights>,
}

/// Load a 2-D matrix `[n_in, n_out]`, picking up an optional scalar `.scale`
/// tensor (used by NVFP4 GGUFs) if present.
fn load_mat(g: &Arc<GgufFile>, base: &str, n_in: usize, n_out: usize) -> Result<Mat, ModelError> {
    let mut m = Mat::load(g, &format!("{base}.weight"), n_in, n_out)?;
    if let Some(sc) = load_vec_opt(g, &format!("{base}.scale"), 1)? {
        m.scale = sc[0];
    }
    Ok(m)
}

impl MuseWeights {
    pub fn load(g: &Arc<GgufFile>, hp: &MuseHparams) -> Result<Self, ModelError> {
        let (ne, nq, nkv, nff, hd) = (
            hp.n_embd,
            hp.n_embd_q(),
            hp.n_embd_kv(),
            hp.n_ff,
            hp.head_dim,
        );
        let tok_embd = load_mat(g, "token_embd", ne, hp.n_vocab)?;
        let output = load_mat(g, "output", ne, hp.n_vocab)?;
        let output_norm = load_vec(g, "output_norm.weight", ne)?;
        let layers = (0..hp.n_layer)
            .map(|il| {
                let p = |s: &str| format!("blk.{il}.{s}");
                Ok(MuseLayerWeights {
                    attn_norm: load_vec(g, &format!("{}.weight", p("attn_norm")), ne)?,
                    attn_post_norm: load_vec(
                        g,
                        &format!("{}.weight", p("post_attention_norm")),
                        ne,
                    )?,
                    wq: load_mat(g, &p("attn_q"), ne, nq)?,
                    wk: load_mat(g, &p("attn_k"), ne, nkv)?,
                    wv: load_mat(g, &p("attn_v"), ne, nkv)?,
                    wgate: load_mat(g, &p("attn_gate"), ne, nq)?,
                    wo: load_mat(g, &p("attn_output"), nq, ne)?,
                    q_norm: load_vec(g, &format!("{}.weight", p("attn_q_norm")), hd)?,
                    k_norm: load_vec(g, &format!("{}.weight", p("attn_k_norm")), hd)?,
                    ffn_norm: load_vec(g, &format!("{}.weight", p("ffn_norm")), ne)?,
                    ffn_post_norm: load_vec(g, &format!("{}.weight", p("post_ffw_norm")), ne)?,
                    gate: load_mat(g, &p("ffn_gate"), ne, nff)?,
                    up: load_mat(g, &p("ffn_up"), ne, nff)?,
                    down: load_mat(g, &p("ffn_down"), nff, ne)?,
                })
            })
            .collect::<Result<_, ModelError>>()?;
        Ok(MuseWeights {
            tok_embd,
            output_norm,
            output,
            layers,
        })
    }
}
