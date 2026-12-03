//! A tiny random `inkling2_loop` GGUF with every feature of the real one
//! on: loop passes, sliding and full slots, more tokens than the window, a
//! relative extent shorter than the context, `tau > 1`, static and dynamic
//! conv taps, MoE with NVFP4 (scaled) and Q8_0 experts, BF16 small linears.

use std::path::PathBuf;

use decodrs_gpu::host::Rng;
use decodrs_gpu::qmat::{random_matrix, QFmt};

use super::{Builder, Kv, Tensor};

pub const NE: usize = 256;
pub const NH: usize = 6;
pub const NKV: usize = 2;
pub const HD: usize = 128;
pub const NREL: usize = 16;
pub const NCONV: usize = 4;
pub const NEXP: usize = 8;
pub const NUSED: usize = 3;
pub const NFF: usize = 128;
pub const VOCAB: usize = 300;
pub const VOCAB_PAD: usize = 320;
pub const N_LAYER: usize = 6;
pub const BLOCK: usize = 2;
pub const LOOP: (usize, usize, usize) = (2, 4, 3);
pub const RANK: usize = 16;
pub const SWA: usize = 16;
pub const EXTENT: usize = 12;
pub const LOG_FLOOR: usize = 16;
/// Layers 1, 3 and 5 are full attention (3 is in the loop: 5 full slots of 10).
pub const SWA_PATTERN: [i32; N_LAYER] = [1, 0, 1, 0, 1, 0];

/// `gain` multiplies every Q8_0 block scale (the weights shrink by as much).
#[allow(clippy::too_many_arguments)]
fn q(b: &mut Builder, rng: &mut Rng, gain: f32, name: &str, fmt: QFmt, n_in: usize, n_out: usize, n_mat: usize) {
    let mut dims = vec![n_in as u64, n_out as u64];
    if n_mat > 1 {
        dims.push(n_mat as u64);
    }
    let mut data = random_matrix(fmt, rng, n_out, n_in, n_mat);
    if fmt == QFmt::Q8_0 && gain != 1.0 {
        for blk in data.chunks_exact_mut(34) {
            let d = decodrs_gguf::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * gain;
            blk[..2].copy_from_slice(&decodrs_gguf::quant::f32_to_f16(d).to_le_bytes());
        }
    }
    let ggml_type = if fmt == QFmt::Q8_0 { 8 } else { 40 };
    b.tensors.insert(name.into(), Tensor { dims, ggml_type, data });
}

fn bf16(b: &mut Builder, rng: &mut Rng, name: &str, n_in: usize, n_out: usize, scale: f32) {
    let data = (0..n_in * n_out).flat_map(|_| decodrs_gguf::quant::f32_to_bf16(rng.normal() * scale).to_le_bytes()).collect();
    b.tensors.insert(name.into(), Tensor { dims: vec![n_in as u64, n_out as u64], ggml_type: 30, data });
}

fn f32v(b: &mut Builder, rng: &mut Rng, name: &str, dims: &[usize], base: f32, scale: f32) {
    let n = dims.iter().product();
    let v: Vec<f32> = (0..n).map(|_| base + rng.normal() * scale).collect();
    b.f32_tensor(name, dims, &v);
}

fn metadata(b: &mut Builder) {
    let a = "inkling2_loop";
    let u = |b: &mut Builder, k: &str, v: usize| b.kv(&format!("{a}.{k}"), Kv::U32(v as u32));
    let f = |b: &mut Builder, k: &str, v: f32| b.kv(&format!("{a}.{k}"), Kv::F32(v));
    b.kv("general.architecture", Kv::Str(a.into()));
    for (k, v) in [
        ("vocab_size", VOCAB_PAD),
        ("vocab_size_unpadded", VOCAB),
        ("context_length", 4096),
        ("embedding_length", NE),
        ("block_count", N_LAYER),
        ("attention.head_count", NH),
        ("attention.head_count_kv", NKV),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
        ("attention.relative_length", NREL),
        ("attention.relative_extent", EXTENT),
        ("attention.log_scale_floor", LOG_FLOOR),
        ("attention.sliding_window", SWA),
        ("shortconv.l_cache", NCONV),
        ("attn_res.block_size", BLOCK),
        ("expert_count", NEXP),
        ("expert_used_count", NUSED),
        ("expert_feed_forward_length", NFF),
        ("loop.start", LOOP.0),
        ("loop.end", LOOP.1),
        ("loop.count", LOOP.2),
        ("loop.gate_rank", RANK),
    ] {
        u(b, k, v);
    }
    for (k, v) in [
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("attention.qk_clip", 22.627417),
        ("attention.relative_clip", 8.0),
        ("attention.log_scale_alpha", 0.1),
        ("activation.situ_beta", 4.0),
        ("activation.situ_linear_beta", 25.0),
        ("expert_weights_scale", 8.0),
        ("final_logit_softcapping", 30.0),
    ] {
        f(b, k, v);
    }
    b.kv(&format!("{a}.attention.sliding_window_pattern"), Kv::I32Arr(SWA_PATTERN.to_vec()));
}

/// Write the model; `seed` varies the weights.
pub fn tiny_inkling(seed: u64) -> PathBuf {
    tiny_inkling_gain(seed, 1.0)
}

/// [`tiny_inkling`] with every Q8_0 matrix scaled by `gain` (a gentler,
/// less chaotic network for rounding-level comparisons).
pub fn tiny_inkling_gain(seed: u64, gain: f32) -> PathBuf {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed);
    let mut b = Builder::default();
    metadata(&mut b);
    let r = &mut rng;
    q(&mut b, r, gain, "token_embd.weight", QFmt::Q8_0, NE, VOCAB_PAD, 1);
    q(&mut b, r, gain, "output.weight", QFmt::Q8_0, NE, VOCAB_PAD, 1);
    for n in ["token_embd_norm", "output_norm"] {
        f32v(&mut b, r, &format!("{n}.weight"), &[NE], 1.0, 0.1);
    }
    f32v(&mut b, r, "output_res_query.weight", &[NE], 0.0, 0.5);
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        let swa = SWA_PATTERN[il] != 0;
        if swa {
            f32v(&mut b, r, &n("attn_norm"), &[NE], 1.0, 0.1);
        } else {
            for s in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"] {
                f32v(&mut b, r, &n(s), &[NE], 1.0, 0.1);
            }
            bf16(&mut b, r, &n("attn_k_conv_proj"), NE, NCONV * NKV, 0.05);
            bf16(&mut b, r, &n("attn_v_conv_proj"), NE, NCONV * NKV, 0.05);
        }
        for (s, out) in [("attn_q", NH * HD), ("attn_gate", NH * HD), ("attn_k", NKV * HD), ("attn_v", NKV * HD), ("attn_rel", NH * NREL)] {
            q(&mut b, r, gain, &n(s), QFmt::Q8_0, NE, out, 1);
        }
        q(&mut b, r, gain, &n("attn_output"), QFmt::Q8_0, NH * HD, NE, 1);
        bf16(&mut b, r, &n("attn_sink_proj"), NE, NH, 0.1);
        f32v(&mut b, r, &n("attn_q_clip"), &[HD, NH], 1.0, 0.2);
        f32v(&mut b, r, &n("attn_rel_clip"), &[NREL, NH], 1.0, 0.2);
        f32v(&mut b, r, &n("attn_rel_bias"), &[NREL, if swa { SWA } else { EXTENT }], 0.0, 0.5);
        for (s, ch) in [("attn_k_conv", NKV * HD), ("attn_v_conv", NKV * HD), ("attn_post_conv", NE), ("ffn_post_conv", NE)] {
            f32v(&mut b, r, &n(s), &[NCONV, ch], 0.0, 0.3);
        }
        if il > 0 {
            f32v(&mut b, r, &n("attn_res_query"), &[NE, if swa { 1 } else { 3 }], 0.0, 0.5);
        }
        f32v(&mut b, r, &n("ffn_res_query"), &[NE], 0.0, 0.5);
        f32v(&mut b, r, &n("ffn_norm"), &[NE], 1.0, 0.1);
        f32v(&mut b, r, &n("ffn_gate_inp"), &[NE, NEXP], 0.0, 0.1);
        f32v(&mut b, r, &format!("blk.{il}.exp_probs_b.bias"), &[NEXP], 0.0, 0.1);
        let fmt = if il < 4 { QFmt::Nvfp4 } else { QFmt::Q8_0 };
        q(&mut b, r, gain, &n("ffn_gate_up_exps"), fmt, NE, 2 * NFF, NEXP);
        q(&mut b, r, gain, &n("ffn_down_exps"), fmt, NFF, NE, NEXP);
        if fmt == QFmt::Nvfp4 {
            f32v(&mut b, r, &format!("blk.{il}.ffn_gate_up_exps.scale"), &[NEXP], 0.05, 0.01);
            f32v(&mut b, r, &format!("blk.{il}.ffn_down_exps.scale"), &[NEXP], 0.05, 0.01);
        }
        if (LOOP.0..LOOP.1).contains(&il) {
            f32v(&mut b, r, &n("loop_msg_query"), &[NE, 4], 0.0, 0.5);
            for c in ["q", "k", "v", "ffn"] {
                f32v(&mut b, r, &n(&format!("loop_{c}_ctrl_down")), &[2 * NE, RANK], 0.0, 0.1);
                f32v(&mut b, r, &n(&format!("loop_{c}_ctrl_gain")), &[RANK, NE], 0.0, 0.3);
                f32v(&mut b, r, &n(&format!("loop_{c}_ctrl_forget")), &[RANK, NE], 0.0, 0.3);
            }
        }
    }
    b.write(&format!("inkling-{seed}"))
}
