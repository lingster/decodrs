//! The model's tensors on a backend: 16-bit matrices as stored
//! (`q3_load_half`), Q8_0 matrices through `load_qmat`, vectors as f32, and
//! the RoPE table. `attn_q|k|v` become one matrix (their rows
//! concatenated), `ffn_gate|up` one GLU matrix.

use decodrs_gguf::ggml_type;
use decodrs_gpu::q3::{Q3Mat, Qwen3Ops};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{Buf, DType};

use super::super::hparams::Qwen3Hparams;
use super::super::weights::{LayerWeights, Weights};
use crate::inkling::mat::Mat;
use crate::ops::rope_table;

pub(crate) fn dev(e: decodrs_gpu::Error) -> String {
    e.to_string()
}

pub struct DevLayer {
    pub attn_norm: Buf,
    /// `[nq + 2 nkv][n_embd]`: q, k, v rows.
    pub qkv: Q3Mat,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub wo: Q3Mat,
    pub ffn_norm: Buf,
    /// GLU: gate, up.
    pub gate_up: Q3Mat,
    pub down: Q3Mat,
}

pub struct DevWeights {
    pub tok_embd: Q3Mat,
    pub output_norm: Buf,
    /// `tok_embd` itself when tied.
    pub output: Q3Mat,
    pub layers: Vec<DevLayer>,
    /// f32 `[n_pos][hd / 2][2]`.
    pub rope: Buf,
    pub n_pos: usize,
    /// Bytes uploaded (matrices as stored in the file, once).
    pub bytes: usize,
}

/// The 16-bit type of a ggml type, if it is one.
fn half_type(t: u32) -> Option<DType> {
    match t {
        ggml_type::F16 => Some(DType::F16),
        ggml_type::BF16 => Some(DType::BF16),
        _ => None,
    }
}

struct Up<'a, B: Qwen3Ops> {
    be: &'a mut B,
    bytes: usize,
}

impl<B: Qwen3Ops> Up<'_, B> {
    fn vec(&mut self, v: &[f32]) -> Result<Buf, String> {
        self.bytes += v.len() * 4;
        self.be.alloc_f32(v).map_err(dev)
    }

    /// Matrices `ms` (same type and width) as one: their rows concatenated,
    /// or a GLU pair.
    fn mat(&mut self, ms: &[&Mat], glu: bool) -> Result<Q3Mat, String> {
        let t = ms[0].ggml_type();
        let cols = ms[0].n_in;
        if ms.iter().any(|m| m.ggml_type() != t || m.n_in != cols) {
            return Err(format!("qwen3 batch: {} and its partners differ in type or width", ms[0].name()));
        }
        let bytes: Vec<&[u8]> = ms.iter().map(|m| m.tensor_bytes()).collect();
        self.bytes += bytes.iter().map(|b| b.len()).sum::<usize>();
        if let Some(dt) = half_type(t) {
            return self.be.q3_load_half(dt, &bytes, cols, glu).map(Q3Mat::Half).map_err(dev);
        }
        if t != ggml_type::Q8_0 {
            return Err(format!("qwen3 batch: {} has ggml type {t}; F16, BF16 or Q8_0 expected", ms[0].name()));
        }
        let load = |be: &mut B, b: &[u8], rows: usize| be.load_qmat(QFmt::Q8_0, b, rows, cols, 1, None).map_err(dev);
        if glu {
            return Ok(Q3Mat::Q8Glu(load(self.be, bytes[0], ms[0].n_out)?, load(self.be, bytes[1], ms[1].n_out)?));
        }
        let all: Vec<u8> = bytes.concat();
        let rows = ms.iter().map(|m| m.n_out).sum();
        Ok(Q3Mat::Q8(load(self.be, &all, rows)?))
    }

    fn layer(&mut self, l: &LayerWeights) -> Result<DevLayer, String> {
        Ok(DevLayer {
            attn_norm: self.vec(&l.attn_norm)?,
            qkv: self.mat(&[&l.wq, &l.wk, &l.wv], false)?,
            q_norm: self.vec(&l.q_norm)?,
            k_norm: self.vec(&l.k_norm)?,
            wo: self.mat(&[&l.wo], false)?,
            ffn_norm: self.vec(&l.ffn_norm)?,
            gate_up: self.mat(&[&l.gate, &l.up], true)?,
            down: self.mat(&[&l.down], false)?,
        })
    }
}

impl DevWeights {
    /// Upload every weight; the RoPE table covers positions `0..n_pos`.
    pub fn upload<B: Qwen3Ops>(be: &mut B, w: &Weights, hp: &Qwen3Hparams, n_pos: usize) -> Result<DevWeights, String> {
        let mut up = Up { be, bytes: 0 };
        let tok_embd = up.mat(&[&w.tok_embd], false)?;
        let output = if hp.tied_output { tok_embd } else { up.mat(&[&w.output], false)? };
        let output_norm = up.vec(&w.output_norm)?;
        let layers = w.layers.iter().map(|l| up.layer(l)).collect::<Result<Vec<_>, _>>()?;
        let mut table = Vec::with_capacity(n_pos * hp.head_dim);
        for p in 0..n_pos {
            table.extend(rope_table(p, hp.head_dim, hp.rope_freq_base).into_iter().flat_map(|(c, s)| [c, s]));
        }
        let bytes = up.bytes;
        let rope = be_alloc(up.be, &table)?;
        Ok(DevWeights { tok_embd, output_norm, output, layers, rope, n_pos, bytes })
    }
}

fn be_alloc<B: Qwen3Ops>(be: &mut B, v: &[f32]) -> Result<Buf, String> {
    be.alloc_f32(v).map_err(dev)
}
