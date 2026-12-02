//! Tiny random `gemma4` GGUFs for model-free tests (`gemma4_synthetic.rs`,
//! and the device pass's tests in the next wave).
//!
//! The shape mimics the real file at a small scale: sliding-window layers
//! with an `attn_v`, full layers without one (V is the K projection) and
//! with proportional-RoPE `rope_freqs`, different head dims / kv heads /
//! RoPE bases per kind, a window smaller than the test sequences, a tied
//! LM head, per-layer `layer_output_scale`, and weights in Q4_K, Q5_K,
//! Q6_K, F16 and F32 (random but valid blocks).
#![allow(dead_code)]

use std::path::PathBuf;

use super::{Builder, Kv, Rng, Tensor};
use bonsai_gguf::quant::f32_to_f16;

pub const G_VOCAB: usize = 64;
pub const G_EMBD: usize = 256;
pub const G_FF: usize = 512;
pub const G_HEAD: usize = 4;
/// Sliding-window layers: 2 kv heads of 64, n_rot 64, base 1e4.
pub const G_KV_SWA: usize = 2;
pub const G_HD_SWA: usize = 64;
/// Full layers: 1 kv head of 128, n_rot 128, base 1e6, `rope_freqs`.
pub const G_KV_FULL: usize = 1;
pub const G_HD_FULL: usize = 128;
/// Pairs of a full layer's head that rotate (the rest get factor 1e30).
pub const G_ROT_PAIRS_FULL: usize = 16;
pub const G_SWA: usize = 5;
pub const G_SOFTCAP: f32 = 30.0;

/// Layer kinds of the default synthetic model: `true` = sliding window.
/// Layers 2 and 5 are full, like every 6th layer of the real model.
pub const G_PATTERN: [bool; 6] = [true, true, false, true, true, false];

/// Options for [`gemma_model_with`].
#[derive(Clone, Debug)]
pub struct GemmaSpec {
    pub pattern: Vec<bool>,
    pub n_swa: usize,
    /// Write `final_logit_softcapping` (else the loader's default, 30, applies).
    pub softcap_key: bool,
    /// `ffn_gate` and `ffn_up` in the same K-quant format (as in the real
    /// file), so that a device pass can stack them.
    pub ffn_same_type: bool,
}

impl Default for GemmaSpec {
    fn default() -> Self {
        GemmaSpec {
            pattern: G_PATTERN.to_vec(),
            n_swa: G_SWA,
            softcap_key: true,
            ffn_same_type: false,
        }
    }
}

fn f16_bytes(v: f32) -> [u8; 2] {
    f32_to_f16(v).to_le_bytes()
}

/// Random but valid K-quant blocks (`[n_in, n_out]`, `n_in % 256 == 0`)
/// with a weight scale of about `1/sqrt(n_in)` and roughly zero mean.
pub fn kquant_tensor(
    b: &mut Builder,
    name: &str,
    ty: u32,
    n_in: usize,
    n_out: usize,
    rng: &mut Rng,
) {
    assert_eq!(n_in % 256, 0, "{name}");
    let n_blocks = n_in / 256 * n_out;
    let amp = 1.0 / (n_in as f32).sqrt();
    let mut data = Vec::new();
    for _ in 0..n_blocks {
        match ty {
            // Q4_K: d, dmin, 12 scale bytes, 128 nibbles; w = d*sc*q - dmin*m
            12 => {
                let d = amp / 144.0;
                data.extend_from_slice(&f16_bytes(d));
                data.extend_from_slice(&f16_bytes(d * 7.5));
                (0..12 + 128).for_each(|_| data.push(rng.next() as u8));
            }
            // Q5_K: d, dmin, 12 scale bytes, 32 high-bit bytes, 128 nibbles
            13 => {
                let d = amp / 288.0;
                data.extend_from_slice(&f16_bytes(d));
                data.extend_from_slice(&f16_bytes(d * 15.5));
                (0..12 + 32 + 128).for_each(|_| data.push(rng.next() as u8));
            }
            // Q6_K: 128 ql, 64 qh, 16 i8 scales, d; w = d*sc*(q-32)
            14 => {
                (0..192).for_each(|_| data.push(rng.next() as u8));
                (0..16).for_each(|_| data.push(((rng.next() % 127) as i32 - 63) as i8 as u8));
                data.extend_from_slice(&f16_bytes(amp / 650.0));
            }
            other => panic!("kquant_tensor: type {other}"),
        }
    }
    b.tensors.insert(
        name.to_string(),
        Tensor {
            dims: vec![n_in as u64, n_out as u64],
            ggml_type: ty,
            data,
        },
    );
}

fn f16_tensor(b: &mut Builder, name: &str, n_in: usize, n_out: usize, rng: &mut Rng) {
    let amp = 1.0 / (n_in as f32).sqrt();
    let data = (0..n_in * n_out)
        .flat_map(|_| f16_bytes(rng.uniform() * 1.7 * amp))
        .collect();
    b.tensors.insert(
        name.to_string(),
        Tensor {
            dims: vec![n_in as u64, n_out as u64],
            ggml_type: 1,
            data,
        },
    );
}

/// The default synthetic Gemma 4 model ([`GemmaSpec::default`]).
pub fn gemma_model(seed: u64) -> PathBuf {
    gemma_model_with(seed, &GemmaSpec::default())
}

pub fn gemma_model_with(seed: u64, spec: &GemmaSpec) -> PathBuf {
    let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x6a09e667);
    let n_layer = spec.pattern.len();
    let mut b = Builder::default();
    let a = "gemma4";
    b.kv("general.architecture", Kv::Str(a.into()));
    b.kv(&format!("{a}.block_count"), Kv::U32(n_layer as u32));
    b.kv(&format!("{a}.context_length"), Kv::U32(4096));
    b.kv(&format!("{a}.embedding_length"), Kv::U32(G_EMBD as u32));
    b.kv(&format!("{a}.feed_forward_length"), Kv::U32(G_FF as u32));
    b.kv(&format!("{a}.attention.head_count"), Kv::U32(G_HEAD as u32));
    b.kv(
        &format!("{a}.attention.head_count_kv"),
        Kv::I32Arr(
            spec.pattern
                .iter()
                .map(|&s| if s { G_KV_SWA as i32 } else { G_KV_FULL as i32 })
                .collect(),
        ),
    );
    b.kv(&format!("{a}.rope.freq_base"), Kv::F32(1e6));
    b.kv(&format!("{a}.rope.freq_base_swa"), Kv::F32(1e4));
    b.kv(
        &format!("{a}.attention.layer_norm_rms_epsilon"),
        Kv::F32(1e-6),
    );
    b.kv(
        &format!("{a}.attention.key_length"),
        Kv::U32(G_HD_FULL as u32),
    );
    b.kv(
        &format!("{a}.attention.value_length"),
        Kv::U32(G_HD_FULL as u32),
    );
    if spec.softcap_key {
        b.kv(&format!("{a}.final_logit_softcapping"), Kv::F32(G_SOFTCAP));
    }
    b.kv(
        &format!("{a}.attention.sliding_window"),
        Kv::U32(spec.n_swa as u32),
    );
    b.kv(&format!("{a}.attention.shared_kv_layers"), Kv::U32(0));
    b.kv(&format!("{a}.embedding_length_per_layer_input"), Kv::U32(0));
    b.kv(
        &format!("{a}.attention.sliding_window_pattern"),
        Kv::BoolArr(spec.pattern.clone()),
    );
    b.kv(
        &format!("{a}.attention.key_length_swa"),
        Kv::U32(G_HD_SWA as u32),
    );
    b.kv(
        &format!("{a}.attention.value_length_swa"),
        Kv::U32(G_HD_SWA as u32),
    );
    b.kv(
        &format!("{a}.rope.dimension_count"),
        Kv::U32(G_HD_FULL as u32),
    );
    b.kv(
        &format!("{a}.rope.dimension_count_swa"),
        Kv::U32(G_HD_SWA as u32),
    );
    b.kv("tokenizer.ggml.bos_token_id", Kv::U32(2));
    b.kv("tokenizer.ggml.eos_token_id", Kv::U32(1));
    b.kv("tokenizer.ggml.add_bos_token", Kv::Bool(true));

    // embedding (also the tied LM head): Q6_K, rows of n_embd
    kquant_tensor(&mut b, "token_embd.weight", 14, G_EMBD, G_VOCAB, &mut rng);
    b.f32_tensor(
        "output_norm.weight",
        &[G_EMBD],
        &rng.vec(G_EMBD, 0.3)
            .iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    let mut ff = vec![1e30f32; G_HD_FULL / 2];
    ff[..G_ROT_PAIRS_FULL].iter_mut().for_each(|v| *v = 1.0);
    b.f32_tensor("rope_freqs.weight", &[G_HD_FULL / 2], &ff);

    let norm = |rng: &mut Rng, n: usize, base: f32| -> Vec<f32> {
        rng.vec(n, 0.3).iter().map(|v| base + v).collect()
    };
    for (il, &swa) in spec.pattern.iter().enumerate() {
        let n = |s: &str| format!("blk.{il}.{s}");
        let (hd, nkv) = if swa {
            (G_HD_SWA, G_KV_SWA)
        } else {
            (G_HD_FULL, G_KV_FULL)
        };
        let (nq, nk) = (G_HEAD * hd, nkv * hd);
        // weight types rotate over the layers so every format meets every role
        let t = |k: usize| [12u32, 13, 14][(il + k) % 3];
        b.f32_tensor(
            &n("attn_norm.weight"),
            &[G_EMBD],
            &norm(&mut rng, G_EMBD, 1.0),
        );
        kquant_tensor(&mut b, &n("attn_q.weight"), t(0), G_EMBD, nq, &mut rng);
        kquant_tensor(&mut b, &n("attn_k.weight"), t(1), G_EMBD, nk, &mut rng);
        if swa {
            kquant_tensor(&mut b, &n("attn_v.weight"), t(2), G_EMBD, nk, &mut rng);
        }
        if il == 1 {
            f16_tensor(&mut b, &n("attn_output.weight"), nq, G_EMBD, &mut rng);
        } else {
            kquant_tensor(&mut b, &n("attn_output.weight"), t(1), nq, G_EMBD, &mut rng);
        }
        // attention scale is 1.0 on RMS-normed q and k: with unit norm
        // weights q.k would have a spread of sqrt(head_dim) and the softmax
        // would be one-hot; weights around 0.4 keep scores at a few units
        let qk =
            |rng: &mut Rng| -> Vec<f32> { (0..hd).map(|_| 0.4 + 0.1 * rng.uniform()).collect() };
        let (qn, kn) = (qk(&mut rng), qk(&mut rng));
        b.f32_tensor(&n("attn_q_norm.weight"), &[hd], &qn);
        b.f32_tensor(&n("attn_k_norm.weight"), &[hd], &kn);
        b.f32_tensor(
            &n("post_attention_norm.weight"),
            &[G_EMBD],
            &norm(&mut rng, G_EMBD, 0.6),
        );
        b.f32_tensor(
            &n("ffn_norm.weight"),
            &[G_EMBD],
            &norm(&mut rng, G_EMBD, 1.0),
        );
        kquant_tensor(&mut b, &n("ffn_gate.weight"), t(2), G_EMBD, G_FF, &mut rng);
        kquant_tensor(&mut b, &n("ffn_up.weight"), if spec.ffn_same_type { t(2) } else { t(0) }, G_EMBD, G_FF, &mut rng);
        if il == 3 {
            let w = rng.vec(G_FF * G_EMBD, 1.7 / (G_FF as f32).sqrt());
            b.f32_tensor(&n("ffn_down.weight"), &[G_FF, G_EMBD], &w);
        } else {
            kquant_tensor(&mut b, &n("ffn_down.weight"), t(1), G_FF, G_EMBD, &mut rng);
        }
        b.f32_tensor(
            &n("post_ffw_norm.weight"),
            &[G_EMBD],
            &norm(&mut rng, G_EMBD, 0.6),
        );
        b.f32_tensor(
            &n("layer_output_scale.weight"),
            &[1],
            &[0.6 + 0.4 * rng.uniform().abs()],
        );
    }
    b.write("gemma4")
}
