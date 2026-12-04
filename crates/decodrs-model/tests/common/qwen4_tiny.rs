#![allow(dead_code)]
//! A tiny random `qwen4exp` GGUF with every feature of the real one on:
//! hyper-connections (4 streams), GDN blocks, attention blocks with the
//! indexer and a top-k budget small enough to exceed (4 pools: sparse from
//! position 19), the n-gram block at layer 1 with its table in the same
//! file, MoE with a shared expert, gate/up pairs of one format (stacked)
//! and of two formats (split), and most weight formats of both builds.
//! Head and indexer geometry as the real model (head 256 with 12 query heads
//! per KV head, 4 indexer heads of 128, GDN heads of 128), the device
//! kernels' shapes; fewer heads.

use std::path::PathBuf;

use decodrs_gpu::host::Rng;
use decodrs_gpu::qmat::{random_matrix, QFmt};

use super::{Builder, Kv, Tensor};

pub const NE: usize = 256;
pub const HC: usize = 4;
pub const RANK: usize = 128;
pub const NH: usize = 12;
pub const NKV: usize = 1;
pub const HD: usize = 256;
pub const IH: usize = 4;
pub const ID: usize = 128;
pub const TOP_K: usize = 16;
pub const RATIO: usize = 4;
pub const GD: usize = 128;
pub const GHK: usize = 2;
pub const GHV: usize = 4;
pub const NX: usize = 8;
pub const NUSED: usize = 3;
pub const NFF: usize = 256;
pub const VOCAB: usize = 512;
pub const N_LAYER: usize = 8;
pub const EOS: u32 = 7;
const SIZES: [usize; 4] = [97, 89, 83, 79];

fn q(b: &mut Builder, rng: &mut Rng, name: &str, fmt: QFmt, n_in: usize, n_out: usize, n_mat: usize) {
    let mut dims = vec![n_in as u64, n_out as u64];
    if n_mat > 1 {
        dims.push(n_mat as u64);
    }
    let data = random_matrix(fmt, rng, n_out, n_in, n_mat);
    b.tensors.insert(name.into(), Tensor { dims, ggml_type: fmt.ggml_type(), data });
}

fn half(b: &mut Builder, rng: &mut Rng, name: &str, dims: &[usize], scale: f32, bf: bool) {
    let n: usize = dims.iter().product();
    let data = (0..n)
        .flat_map(|_| {
            let x = rng.normal() * scale;
            if bf { decodrs_gguf::quant::f32_to_bf16(x) } else { decodrs_gguf::quant::f32_to_f16(x) }.to_le_bytes()
        })
        .collect();
    b.tensors.insert(name.into(), Tensor { dims: dims.iter().map(|&d| d as u64).collect(), ggml_type: if bf { 30 } else { 1 }, data });
}

fn f32v(b: &mut Builder, rng: &mut Rng, name: &str, dims: &[usize], base: f32, scale: f32) {
    let n = dims.iter().product();
    let v: Vec<f32> = (0..n).map(|_| base + rng.normal() * scale).collect();
    b.f32_tensor(name, dims, &v);
}

fn metadata(b: &mut Builder, a3b: bool) {
    let a = "qwen4exp";
    b.kv("general.architecture", Kv::Str(a.into()));
    let u = |b: &mut Builder, k: &str, v: usize| b.kv(&format!("{a}.{k}"), Kv::U32(v as u32));
    for (k, v) in [
        ("block_count", N_LAYER + a3b as usize),
        ("nextn_predict_layers", a3b as usize),
        ("embedding_length", NE),
        ("attention.head_count", NH),
        ("attention.head_count_kv", NKV),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
        ("rope.dimension_count", 64),
        ("expert_count", NX),
        ("expert_used_count", NUSED),
        ("expert_feed_forward_length", NFF),
        ("expert_shared_feed_forward_length", NFF),
        ("ssm.conv_kernel", 4),
        ("ssm.inner_size", GHV * GD),
        ("ssm.state_size", GD),
        ("ssm.group_count", GHK),
        ("ssm.time_step_rank", GHV),
        ("hyper_connection.count", HC),
        ("hyper_connection.low_rank", RANK),
        ("attention.indexer.head_count", IH),
        ("attention.indexer.key_length", ID),
        ("attention.indexer.top_k", TOP_K),
        ("full_attention_interval", 4),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 2),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", EOS as usize),
        ("ple.image_token_id", 9),
        ("embedding_length_per_layer_input", NE / 4),
    ] {
        u(b, k, v);
    }
    b.kv(&format!("{a}.rope.freq_base"), Kv::F32(1e7));
    b.kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Kv::F32(1e-6));
    b.kv(&format!("{a}.rope.dimension_sections"), Kv::I32Arr(vec![11, 11, 10, 0]));
    b.kv(&format!("{a}.attention.compress_ratios"), Kv::I32Arr((0..N_LAYER).map(|il| if (il + 1) % 4 == 0 { RATIO as i32 } else { 0 }).collect()));
    b.kv(&format!("{a}.ple.layers"), Kv::I32Arr(vec![1]));
    b.kv(&format!("{a}.ple.layer_multipliers"), Kv::I32Arr(vec![1_000_003, 2_000_029, 3_000_017]));
    let mut off = 0;
    let offs: Vec<i32> = SIZES.iter().map(|&s| {
        off += s;
        (off - s) as i32
    }).collect();
    b.kv(&format!("{a}.ple.head_offsets"), Kv::I32Arr(offs));
    b.kv(&format!("{a}.ple.head_vocab_sizes"), Kv::I32Arr(SIZES.iter().map(|&s| s as i32).collect()));
}

/// A mixer's tensors: BF16 down / inject / up (Flash-Next), or, with `quant`,
/// Q8_0 and down + inject fused into one `_down_inject` tensor (35B-A3B).
fn hc(b: &mut Builder, r: &mut Rng, p: &str, inject: bool, quant: bool) {
    f32v(b, r, &format!("{p}_norm.weight"), &[HC * NE], 1.0, 0.1);
    if quant {
        match inject {
            true => q(b, r, &format!("{p}_down_inject.weight"), QFmt::Q8_0, HC * NE, RANK + HC, 1),
            false => q(b, r, &format!("{p}_down.weight"), QFmt::Q8_0, HC * NE, RANK, 1),
        }
        q(b, r, &format!("{p}_up.weight"), QFmt::Q8_0, RANK, HC * NE, 1);
        return;
    }
    half(b, r, &format!("{p}_down.weight"), &[HC * NE, RANK], 0.05, true);
    half(b, r, &format!("{p}_up.weight"), &[RANK, HC * NE], 0.3, true);
    if inject {
        half(b, r, &format!("{p}_inject.weight"), &[HC * NE, HC], 0.05, true);
    }
}

/// Write the model; `seed` varies the weights.
pub fn tiny_qwen4(seed: u64) -> PathBuf {
    build(seed, false)
}

/// The same geometry stored as Qwen4-35B-A3B stores it: quantized (Q8_0)
/// mixers with fused down + inject, fused GDN `attn_qkv_gate` and
/// `ssm_beta_alpha`, a BF16 n-gram key, an F32 router, and an MTP block
/// after the last one (`nextn_predict_layers = 1`) that the pass skips.
pub fn tiny_qwen4_a3b(seed: u64) -> PathBuf {
    build(seed, true)
}

fn build(seed: u64, a3b: bool) -> PathBuf {
    let mut rng = Rng(0x5EED_0000_0000_0001 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut b = Builder::default();
    metadata(&mut b, a3b);
    let r = &mut rng;
    q(&mut b, r, "token_embd.weight", QFmt::Q3K, NE, VOCAB, 1);
    q(&mut b, r, "output.weight", QFmt::Q8_0, NE, VOCAB, 1);
    hc(&mut b, r, "output_hc", false, a3b);
    q(&mut b, r, "per_layer_token_embd.weight", QFmt::Iq4Nl, NE / 4, 384, 1);
    let c = 2 * GHK * GD + GHV * GD;
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}");
        hc(&mut b, r, &n("hc_attn"), true, a3b);
        hc(&mut b, r, &n("hc_ffn"), true, a3b);
        if (il + 1) % 4 != 0 {
            let qkv = [QFmt::Q4K, QFmt::Iq4Xs, QFmt::Q2_0][il % 3];
            if a3b {
                q(&mut b, r, &n("attn_qkv_gate.weight"), QFmt::Q5K, NE, c + GHV * GD, 1);
                q(&mut b, r, &n("ssm_beta_alpha.weight"), QFmt::Q8_0, NE, 2 * GHV, 1);
            } else {
                q(&mut b, r, &n("attn_qkv.weight"), qkv, NE, c, 1);
                q(&mut b, r, &n("attn_gate.weight"), QFmt::Q3K, NE, GHV * GD, 1);
                half(&mut b, r, &n("ssm_beta.weight"), &[NE, GHV], 0.1, true);
                half(&mut b, r, &n("ssm_alpha.weight"), &[NE, GHV], 0.1, true);
            }
            f32v(&mut b, r, &n("ssm_conv1d.weight"), &[4, c], 0.0, 0.4);
            f32v(&mut b, r, &n("ssm_dt.bias"), &[GHV], 0.0, 0.5);
            f32v(&mut b, r, &n("ssm_a"), &[GHV], -1.0, 0.3);
            f32v(&mut b, r, &n("ssm_norm.weight"), &[GD], 1.0, 0.1);
            q(&mut b, r, &n("ssm_out.weight"), if il % 2 == 0 { QFmt::Iq4Xs } else { QFmt::Q6K }, GHV * GD, NE, 1);
        } else {
            q(&mut b, r, &n("attn_q.weight"), QFmt::Q3K, NE, 2 * NH * HD, 1);
            q(&mut b, r, &n("attn_k.weight"), QFmt::Iq4Xs, NE, NKV * HD, 1);
            q(&mut b, r, &n("attn_v.weight"), QFmt::Q4K, NE, NKV * HD, 1);
            f32v(&mut b, r, &n("attn_q_norm.weight"), &[HD], 1.0, 0.1);
            f32v(&mut b, r, &n("attn_k_norm.weight"), &[HD], 1.0, 0.1);
            q(&mut b, r, &n("attn_output.weight"), QFmt::Q4K, NH * HD, NE, 1);
            half(&mut b, r, &n("indexer.q_proj.weight"), &[NE, IH * ID], 0.1, true);
            half(&mut b, r, &n("indexer.k_proj.weight"), &[NE, ID], 0.1, true);
            f32v(&mut b, r, &n("indexer.q_norm.weight"), &[ID], 1.0, 0.1);
            f32v(&mut b, r, &n("indexer.k_norm.weight"), &[ID], 1.0, 0.1);
        }
        if il == 1 {
            if a3b {
                half(&mut b, r, &n("ple_key.weight"), &[NE, HC * NE], 0.05, true);
            } else {
                q(&mut b, r, &n("ple_key.weight"), QFmt::Q2_0, NE, HC * NE, 1);
            }
            half(&mut b, r, &n("ple_value.weight"), &[NE, NE], 0.1, true);
            for s in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                f32v(&mut b, r, &n(&format!("{s}.weight")), &[HC * NE], 1.0, 0.1);
            }
            half(&mut b, r, &n("ple_conv1d.weight"), &[4, HC * NE], 0.4, false);
        }
        if a3b {
            f32v(&mut b, r, &n("ffn_gate_inp.weight"), &[NE, NX], 0.0, 0.2);
            f32v(&mut b, r, &n("ffn_gate_inp_shexp.weight"), &[NE], 0.0, 0.1);
        } else {
            half(&mut b, r, &n("ffn_gate_inp.weight"), &[NE, NX], 0.2, true);
            half(&mut b, r, &n("ffn_gate_inp_shexp.weight"), &[NE], 0.1, true);
        }
        // block 5: gate and up of different formats (the split path), i-quants
        let (eg, eu, ed) = if il == 5 { (QFmt::Iq2S, QFmt::Iq3S, QFmt::Iq3Xxs) } else { (QFmt::Q2_0, QFmt::Q2_0, if il == 6 { QFmt::Iq4Nl } else { QFmt::Q2_0 }) };
        q(&mut b, r, &n("ffn_gate_exps.weight"), eg, NE, NFF, NX);
        q(&mut b, r, &n("ffn_up_exps.weight"), eu, NE, NFF, NX);
        q(&mut b, r, &n("ffn_down_exps.weight"), ed, NFF, NE, NX);
        let (sg, su) = if il % 2 == 0 { (QFmt::Q3K, QFmt::Q4K) } else { (QFmt::Q5K, QFmt::Q5K) };
        q(&mut b, r, &n("ffn_gate_shexp.weight"), sg, NE, NFF, 1);
        q(&mut b, r, &n("ffn_up_shexp.weight"), su, NE, NFF, 1);
        let sd = [QFmt::Q2_0, QFmt::Q4_0, QFmt::Q5_0, QFmt::Iq4Nl, QFmt::Q8_0][il % 5];
        q(&mut b, r, &n("ffn_down_shexp.weight"), sd, NFF, NE, 1);
    }
    if a3b {
        // the MTP block's tensors exist and are never read
        f32v(&mut b, r, &format!("blk.{N_LAYER}.nextn.enorm.weight"), &[NE], 1.0, 0.1);
    }
    b.write(&format!("qwen4-{}{seed}", if a3b { "a3b-" } else { "" }))
}
