//! A tiny random `qwen3` GGUF: 2 layers, width 256, 4 query heads and 2 KV
//! heads of 128 (the device kernels' head shape), FFN 384, vocabulary 300,
//! BF16 matrices (or Q8_0 with `q8`), untied output head.
#![allow(dead_code)]

use std::path::PathBuf;

use decodrs_gpu::host::Rng;
use decodrs_gpu::qmat::{random_matrix, QFmt};

use super::{Builder, Kv, Tensor};

pub const NE: usize = 256;
pub const NH: usize = 4;
pub const NKV: usize = 2;
pub const HD: usize = 128;
pub const NFF: usize = 384;
pub const VOCAB: usize = 300;
pub const N_LAYER: usize = 2;

fn mat(b: &mut Builder, rng: &mut Rng, q8: bool, name: &str, n_in: usize, n_out: usize) {
    let (ggml_type, data) = if q8 {
        let mut d = random_matrix(QFmt::Q8_0, rng, n_out, n_in, 1);
        // tame scales: |d| ~ 1 / (127 sqrt(n_in)) so outputs stay O(1)
        for blk in d.chunks_exact_mut(34) {
            let s = (0.5 + rng.uniform().abs()) / (127.0 * (n_in as f32).sqrt());
            blk[..2].copy_from_slice(&decodrs_gguf::quant::f32_to_f16(s).to_le_bytes());
        }
        (8, d)
    } else {
        let scale = 1.0 / (n_in as f32).sqrt();
        (30, (0..n_in * n_out).flat_map(|_| decodrs_gguf::quant::f32_to_bf16(rng.normal() * scale).to_le_bytes()).collect())
    };
    b.tensors.insert(name.into(), Tensor { dims: vec![n_in as u64, n_out as u64], ggml_type, data });
}

fn vecf(b: &mut Builder, rng: &mut Rng, name: &str, n: usize) {
    let v: Vec<f32> = (0..n).map(|_| 1.0 + 0.1 * rng.normal()).collect();
    b.f32_tensor(name, &[n], &v);
}

/// Write the model; `seed` varies the weights.
pub fn tiny_qwen3(seed: u64, q8: bool) -> PathBuf {
    let mut rng = Rng(0x0123_4567_89AB_CDEF ^ seed);
    let mut b = Builder::default();
    let a = "qwen3";
    b.kv("general.architecture", Kv::Str(a.into()));
    for (k, v) in [("context_length", 4096), ("embedding_length", NE), ("block_count", N_LAYER), ("feed_forward_length", NFF), ("attention.head_count", NH), ("attention.head_count_kv", NKV), ("attention.key_length", HD), ("attention.value_length", HD)] {
        b.kv(&format!("{a}.{k}"), Kv::U32(v as u32));
    }
    b.kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Kv::F32(1e-6));
    b.kv(&format!("{a}.rope.freq_base"), Kv::F32(1e6));
    let r = &mut rng;
    mat(&mut b, r, q8, "token_embd.weight", NE, VOCAB);
    mat(&mut b, r, q8, "output.weight", NE, VOCAB);
    vecf(&mut b, r, "output_norm.weight", NE);
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        vecf(&mut b, r, &n("attn_norm"), NE);
        vecf(&mut b, r, &n("ffn_norm"), NE);
        vecf(&mut b, r, &n("attn_q_norm"), HD);
        vecf(&mut b, r, &n("attn_k_norm"), HD);
        mat(&mut b, r, q8, &n("attn_q"), NE, NH * HD);
        mat(&mut b, r, q8, &n("attn_k"), NE, NKV * HD);
        mat(&mut b, r, q8, &n("attn_v"), NE, NKV * HD);
        mat(&mut b, r, q8, &n("attn_output"), NH * HD, NE);
        mat(&mut b, r, q8, &n("ffn_gate"), NE, NFF);
        mat(&mut b, r, q8, &n("ffn_up"), NE, NFF);
        mat(&mut b, r, q8, &n("ffn_down"), NFF, NE);
    }
    b.write(if q8 { "qwen3-q8" } else { "qwen3" })
}
