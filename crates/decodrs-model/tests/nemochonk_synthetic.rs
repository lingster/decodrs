//! Synthetic end-to-end tests for `nemochonk`:
//! - 2 layers: layer 0 = Householder-3 GDP + dense ReLU²-softcap FFN,
//!   layer 1 = MQA + Lightning Indexer (`top_k = 4`) + 4-expert latent MoE (`top_k = 2`).
//! - Verifies prefill batch matches token-by-token decode across 7 tokens
//!   (crossing `indexer_top_k = 4`) and snapshot/restore consistency.

mod common;

use common::{Builder, Kv, TempModel};
use decodrs_api::Forward;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{self, QFmt};
use decodrs_model::nemochonk::{NemoChonkGpu, NemoChonkModel};

const NE: usize = 32;
const NH: usize = 4;
const HD: usize = 16;
const NFF: usize = 48;
const NFF_EXP: usize = 24;
const LATENT: usize = 16;
const N_EXP: usize = 4;
const N_USED: usize = 2;
const IDX_H: usize = 2;
const IDX_D: usize = 8;
const IDX_TOPK: usize = 4;
const SSM_H: usize = 2;
const SSM_D: usize = 8;
const SSM_V: usize = 4; // ssm_d_inner = SSM_H * SSM_V = 8
const SSM_R: usize = 3;
const SSM_K: usize = 4;
const VOCAB: usize = 32;
const NS: usize = 3;

fn f32_mat(b: &mut Builder, rng: &mut Rng, name: &str, n_in: usize, n_out: usize) {
    let sc = 0.2 / (n_in as f32).sqrt();
    let v: Vec<f32> = (0..n_in * n_out).map(|_| rng.normal() * sc).collect();
    b.f32_tensor(name, &[n_in, n_out], &v);
}

fn f32_exps(b: &mut Builder, rng: &mut Rng, name: &str, n_in: usize, n_out: usize, n_exp: usize) {
    let sc = 0.2 / (n_in as f32).sqrt();
    let v: Vec<f32> = (0..n_in * n_out * n_exp).map(|_| rng.normal() * sc).collect();
    b.f32_tensor(name, &[n_in, n_out, n_exp], &v);
}

fn vecf(b: &mut Builder, rng: &mut Rng, name: &str, n: usize, mean: f32) {
    let v: Vec<f32> = (0..n).map(|_| mean + 0.1 * rng.normal()).collect();
    b.f32_tensor(name, &[n], &v);
}

fn tiny_nemochonk(seed: u64) -> TempModel {
    let mut rng = Rng(0xC0DE_5555_1234_9999 ^ seed);
    let mut b = Builder::default();
    let a = "nemochonk";
    b.kv("general.architecture", Kv::Str(a.into()));
    for (k, v) in [
        ("context_length", 64usize),
        ("embedding_length", NE),
        ("block_count", 2),
        ("attention.head_count", NH),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
        ("expert_count", N_EXP),
        ("expert_shared_count", 1),
        ("moe_latent_size", LATENT),
        ("expert_gating_func", 2),
        ("attention.indexer.head_count", IDX_H),
        ("attention.indexer.key_length", IDX_D),
        ("attention.indexer.top_k", IDX_TOPK),
        ("ssm.conv_kernel", SSM_K),
        ("ssm.inner_size", SSM_H * SSM_V),
        ("ssm.state_size", SSM_D),
        ("ssm.time_step_rank", SSM_H),
        ("ssm.group_count", SSM_H),
        ("hyper_connection.count", NS),
    ] {
        b.kv(&format!("{a}.{k}"), Kv::U32(v as u32));
    }
    b.kv(&format!("{a}.attention.head_count_kv"), Kv::I32Arr(vec![0, 1]));
    b.kv(&format!("{a}.feed_forward_length"), Kv::I32Arr(vec![NFF as i32, 0]));
    b.kv(&format!("{a}.expert_feed_forward_length"), Kv::I32Arr(vec![0, NFF_EXP as i32]));
    b.kv(&format!("{a}.expert_used_count"), Kv::I32Arr(vec![N_USED as i32, N_USED as i32]));
    b.kv(&format!("{a}.expert_weights_scale"), Kv::F32(1.5));
    b.kv(&format!("{a}.expert_weights_norm"), Kv::Bool(true));
    b.kv(&format!("{a}.router_bias_space"), Kv::Str("score".into()));
    b.kv(&format!("{a}.ssm.decay_min"), Kv::F32(-4.0));
    b.kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Kv::F32(1e-5));
    b.kv(&format!("{a}.attention.layer_norm_epsilon"), Kv::F32(1e-5));

    f32_mat(&mut b, &mut rng, "token_embd.weight", NE, VOCAB);
    f32_mat(&mut b, &mut rng, "output.weight", NE, VOCAB);
    vecf(&mut b, &mut rng, "output_norm.weight", NE, 1.0);
    vecf(&mut b, &mut rng, "hc_head_read.weight", NS, 0.33);

    // Layer 0: GDP + dense FFN
    {
        let p = "blk.0";
        let d_tot = SSM_H * SSM_D;
        let v_tot = SSM_H * SSM_V;
        let ch = d_tot + SSM_R * (d_tot + v_tot);
        vecf(&mut b, &mut rng, &format!("{p}.attn_norm.weight"), NE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_attn_mix.weight"), NS, NS);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_q.weight"), NE, d_tot);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_k.weight"), NE, d_tot * SSM_R);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_v.weight"), NE, v_tot * SSM_R);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_output.weight"), v_tot, NE);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_gate.weight"), NE, v_tot);
        f32_mat(&mut b, &mut rng, &format!("{p}.ssm_conv1d.weight"), SSM_K, ch);
        f32_mat(&mut b, &mut rng, &format!("{p}.ssm_alpha.weight"), NE, SSM_H);
        f32_mat(&mut b, &mut rng, &format!("{p}.ssm_beta.weight"), NE, SSM_H * SSM_R);
        vecf(&mut b, &mut rng, &format!("{p}.ssm_a"), SSM_H, -0.5);
        vecf(&mut b, &mut rng, &format!("{p}.ssm_dt.bias"), SSM_H, 0.1);
        vecf(&mut b, &mut rng, &format!("{p}.ssm_norm.weight"), v_tot, 1.0);

        vecf(&mut b, &mut rng, &format!("{p}.ffn_norm.weight"), NE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_ffn_mix.weight"), NS, NS);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_up.weight"), NE, NFF);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_down.weight"), NFF, NE);
    }

    // Layer 1: MQA + Lightning Indexer + latent MoE
    {
        let p = "blk.1";
        vecf(&mut b, &mut rng, &format!("{p}.attn_norm.weight"), NE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_attn_mix.weight"), NS, NS);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_q.weight"), NE, NH * HD);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_k.weight"), NE, HD);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_v.weight"), NE, HD);
        f32_mat(&mut b, &mut rng, &format!("{p}.attn_output.weight"), NH * HD, NE);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.q_norm.weight"), NE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.q_norm.bias"), NE, 0.0);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.k_norm.weight"), IDX_D, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.k_norm.bias"), IDX_D, 0.0);
        f32_mat(&mut b, &mut rng, &format!("{p}.indexer.attn_q_b.weight"), NE, IDX_D * IDX_H);
        f32_mat(&mut b, &mut rng, &format!("{p}.indexer.attn_k.weight"), NE, IDX_D);
        f32_mat(&mut b, &mut rng, &format!("{p}.indexer.proj.weight"), NE, IDX_H);

        vecf(&mut b, &mut rng, &format!("{p}.ffn_norm.weight"), NE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_ffn_mix.weight"), NS, NS);
        vecf(&mut b, &mut rng, &format!("{p}.hc_moe_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.ffn_pre_exp_norm.weight"), NE, 1.0);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_gate_inp.weight"), NE, N_EXP);
        vecf(&mut b, &mut rng, &format!("{p}.exp_probs_b.bias"), N_EXP, 0.0);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_latent_down.weight"), NE, LATENT);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_latent_up.weight"), LATENT, NE);
        vecf(&mut b, &mut rng, &format!("{p}.ffn_routed_norm.weight"), LATENT, 1.0);
        f32_exps(&mut b, &mut rng, &format!("{p}.ffn_up_exps.weight"), LATENT, NFF_EXP, N_EXP);
        f32_exps(&mut b, &mut rng, &format!("{p}.ffn_down_exps.weight"), NFF_EXP, LATENT, N_EXP);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_up_shexp.weight"), NE, NFF_EXP);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_down_shexp.weight"), NFF_EXP, NE);
    }

    TempModel(b.write("nemochonk-synth"))
}

#[test]
fn cpu_prefill_matches_decode_and_snapshot() {
    let f = tiny_nemochonk(1);
    let mut m_batch = NemoChonkModel::load(&f.0, 32).unwrap();
    let mut m_step = NemoChonkModel::load(&f.0, 32).unwrap();

    // 7 tokens crosses indexer_top_k = 4 and conv_kernel = 4
    let prompt = [1u32, 5, 12, 3, 27, 8, 19];
    let logits_batch = m_batch.eval(&prompt).unwrap();
    let mut logits_step = Vec::new();
    for &t in &prompt {
        logits_step = m_step.eval(&[t]).unwrap();
    }
    let max_diff = logits_batch
        .iter()
        .zip(&logits_step)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "prefill vs step-by-step max_diff={max_diff}");

    // Snapshot / restore round-trip
    let snap = m_batch.snapshot().unwrap();
    let next_a = m_batch.eval(&[4, 9]).unwrap();
    m_batch.restore(snap).unwrap();
    let next_b = m_batch.eval(&[4, 9]).unwrap();
    assert_eq!(next_a, next_b, "snapshot/restore mismatch");
    m_batch.drop_snapshot(snap);
}

fn qmat_tensor(b: &mut Builder, rng: &mut Rng, name: &str, fmt: QFmt, n_in: usize, n_out: usize) {
    let raw = qmat::random_matrix(fmt, rng, n_out, n_in, 1);
    b.tensors.insert(
        name.to_string(),
        common::Tensor {
            dims: vec![n_in as u64, n_out as u64],
            ggml_type: fmt.ggml_type(),
            data: raw,
        },
    );
}

fn qmat_exps(b: &mut Builder, rng: &mut Rng, name: &str, fmt: QFmt, n_in: usize, n_out: usize, n_exp: usize) {
    let raw = qmat::random_matrix(fmt, rng, n_out, n_in, n_exp);
    b.tensors.insert(
        name.to_string(),
        common::Tensor {
            dims: vec![n_in as u64, n_out as u64, n_exp as u64],
            ggml_type: fmt.ggml_type(),
            data: raw,
        },
    );
}

/// Quantized synthetic NemoChonk (`Q8_0` trunk + `IQ3_XXS` expert stacks) exercising
/// fused GDP QKV, `linear_q`, `linear_q_experts`, lightning indexer sparse MQA, and mHC.
fn quant_nemochonk(seed: u64) -> TempModel {
    const QNE: usize = 256;
    const QNH: usize = 4;
    const QHD: usize = 64;
    const QNFF: usize = 256;
    const QNFF_EXP: usize = 256;
    const QLATENT: usize = 256;
    const QN_EXP: usize = 8;
    const QN_USED: usize = 2;
    const QIDX_H: usize = 4;
    const QIDX_D: usize = 32;
    const QIDX_TOPK: usize = 4;
    const QSSM_H: usize = 4;
    const QSSM_D: usize = 64;
    const QSSM_V: usize = 32; // ssm_d_inner = 128
    const QSSM_R: usize = 3;
    const QSSM_K: usize = 4;
    const QVOCAB: usize = 64;

    let mut rng = Rng(0xABCD_1234_5678_9999 ^ seed);
    let mut b = Builder::default();
    let a = "nemochonk";
    b.kv("general.architecture", Kv::Str(a.into()));
    for (k, v) in [
        ("context_length", 64usize),
        ("embedding_length", QNE),
        ("block_count", 2),
        ("attention.head_count", QNH),
        ("attention.key_length", QHD),
        ("attention.value_length", QHD),
        ("expert_count", QN_EXP),
        ("expert_shared_count", 1),
        ("moe_latent_size", QLATENT),
        ("expert_gating_func", 2),
        ("attention.indexer.head_count", QIDX_H),
        ("attention.indexer.key_length", QIDX_D),
        ("attention.indexer.top_k", QIDX_TOPK),
        ("ssm.conv_kernel", QSSM_K),
        ("ssm.inner_size", QSSM_H * QSSM_V),
        ("ssm.state_size", QSSM_D),
        ("ssm.time_step_rank", QSSM_H),
        ("ssm.group_count", QSSM_H),
        ("hyper_connection.count", NS),
    ] {
        b.kv(&format!("{a}.{k}"), Kv::U32(v as u32));
    }
    b.kv(&format!("{a}.attention.head_count_kv"), Kv::I32Arr(vec![0, 1]));
    b.kv(&format!("{a}.feed_forward_length"), Kv::I32Arr(vec![QNFF as i32, 0]));
    b.kv(&format!("{a}.expert_feed_forward_length"), Kv::I32Arr(vec![0, QNFF_EXP as i32]));
    b.kv(&format!("{a}.expert_used_count"), Kv::I32Arr(vec![QN_USED as i32, QN_USED as i32]));
    b.kv(&format!("{a}.expert_weights_scale"), Kv::F32(1.5));
    b.kv(&format!("{a}.expert_weights_norm"), Kv::Bool(true));
    b.kv(&format!("{a}.router_bias_space"), Kv::Str("score".into()));
    b.kv(&format!("{a}.ssm.decay_min"), Kv::F32(-4.0));
    b.kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Kv::F32(1e-5));
    b.kv(&format!("{a}.attention.layer_norm_epsilon"), Kv::F32(1e-5));

    qmat_tensor(&mut b, &mut rng, "token_embd.weight", QFmt::Q8_0, QNE, QVOCAB);
    qmat_tensor(&mut b, &mut rng, "output.weight", QFmt::Q8_0, QNE, QVOCAB);
    vecf(&mut b, &mut rng, "output_norm.weight", QNE, 1.0);
    vecf(&mut b, &mut rng, "hc_head_read.weight", NS, 0.33);

    // Layer 0: GDP + dense FFN
    {
        let p = "blk.0";
        let d_tot = QSSM_H * QSSM_D;
        let v_tot = QSSM_H * QSSM_V;
        let ch = d_tot + QSSM_R * (d_tot + v_tot);
        vecf(&mut b, &mut rng, &format!("{p}.attn_norm.weight"), QNE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_attn_mix.weight"), NS, NS);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_q.weight"), QFmt::Q8_0, QNE, d_tot);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_k.weight"), QFmt::Q8_0, QNE, d_tot * QSSM_R);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_v.weight"), QFmt::Q8_0, QNE, v_tot * QSSM_R);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_output.weight"), QFmt::Q8_0, v_tot, QNE);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_gate.weight"), QFmt::Q8_0, QNE, v_tot);
        f32_mat(&mut b, &mut rng, &format!("{p}.ssm_conv1d.weight"), QSSM_K, ch);
        f32_mat(&mut b, &mut rng, &format!("{p}.ssm_alpha.weight"), QNE, QSSM_H);
        f32_mat(&mut b, &mut rng, &format!("{p}.ssm_beta.weight"), QNE, QSSM_H * QSSM_R);
        vecf(&mut b, &mut rng, &format!("{p}.ssm_a"), QSSM_H, -0.5);
        vecf(&mut b, &mut rng, &format!("{p}.ssm_dt.bias"), QSSM_H, 0.1);
        vecf(&mut b, &mut rng, &format!("{p}.ssm_norm.weight"), v_tot, 1.0);

        vecf(&mut b, &mut rng, &format!("{p}.ffn_norm.weight"), QNE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_ffn_mix.weight"), NS, NS);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.ffn_up.weight"), QFmt::Q4K, QNE, QNFF);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.ffn_down.weight"), QFmt::Q4K, QNFF, QNE);
    }

    // Layer 1: MQA + Lightning Indexer + IQ3_XXS latent MoE
    {
        let p = "blk.1";
        vecf(&mut b, &mut rng, &format!("{p}.attn_norm.weight"), QNE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_attn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_attn_mix.weight"), NS, NS);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_q.weight"), QFmt::Q8_0, QNE, QNH * QHD);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_k.weight"), QFmt::Q8_0, QNE, QHD);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_v.weight"), QFmt::Q8_0, QNE, QHD);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.attn_output.weight"), QFmt::Q8_0, QNH * QHD, QNE);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.q_norm.weight"), QNE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.q_norm.bias"), QNE, 0.0);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.k_norm.weight"), QIDX_D, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.indexer.k_norm.bias"), QIDX_D, 0.0);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.indexer.attn_q_b.weight"), QFmt::Q8_0, QNE, QIDX_D * QIDX_H);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.indexer.attn_k.weight"), QFmt::Q8_0, QNE, QIDX_D);
        f32_mat(&mut b, &mut rng, &format!("{p}.indexer.proj.weight"), QNE, QIDX_H);

        vecf(&mut b, &mut rng, &format!("{p}.ffn_norm.weight"), QNE, 1.0);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.hc_ffn_write.weight"), NS, 0.33);
        f32_mat(&mut b, &mut rng, &format!("{p}.hc_ffn_mix.weight"), NS, NS);
        vecf(&mut b, &mut rng, &format!("{p}.hc_moe_read.weight"), NS, 0.33);
        vecf(&mut b, &mut rng, &format!("{p}.ffn_pre_exp_norm.weight"), QNE, 1.0);
        f32_mat(&mut b, &mut rng, &format!("{p}.ffn_gate_inp.weight"), QNE, QN_EXP);
        vecf(&mut b, &mut rng, &format!("{p}.exp_probs_b.bias"), QN_EXP, 0.0);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.ffn_latent_down.weight"), QFmt::Q8_0, QNE, QLATENT);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.ffn_latent_up.weight"), QFmt::Q8_0, QLATENT, QNE);
        vecf(&mut b, &mut rng, &format!("{p}.ffn_routed_norm.weight"), QLATENT, 1.0);
        qmat_exps(&mut b, &mut rng, &format!("{p}.ffn_up_exps.weight"), QFmt::Iq3Xxs, QLATENT, QNFF_EXP, QN_EXP);
        qmat_exps(&mut b, &mut rng, &format!("{p}.ffn_down_exps.weight"), QFmt::Iq3Xxs, QNFF_EXP, QLATENT, QN_EXP);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.ffn_up_shexp.weight"), QFmt::Q4K, QNE, QNFF_EXP);
        qmat_tensor(&mut b, &mut rng, &format!("{p}.ffn_down_shexp.weight"), QFmt::Q4K, QNFF_EXP, QNE);
    }

    TempModel(b.write("nemochonk-quant-synth"))
}

#[test]
fn gpu_matches_cpu_prefill_decode_and_snapshot() {
    let f = quant_nemochonk(7);
    let prompt = [1u32, 17, 42, 3, 55, 8, 29];

    let mut cpu_ref = NemoChonkModel::load(&f.0, 32).unwrap();
    let ref_logits = cpu_ref.eval(&prompt).unwrap();

    // 1. NemoChonkGpu<CpuBackend> vs NemoChonkModel (CPU oracle)
    let mut cpu_gpu = NemoChonkGpu::load(&f.0, CpuBackend::new(), 32).unwrap();
    let cg_logits = cpu_gpu.eval(&prompt).unwrap();
    let diff_cg = ref_logits.iter().zip(&cg_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("nemochonk_synthetic: CPU vs NemoChonkGpu<CpuBackend> max_diff = {diff_cg:.6}");
    assert!(diff_cg < 5e-3, "NemoChonkGpu<CpuBackend> mismatch: {diff_cg}");

    // 2. NemoChonkGpu<NvBackend> vs NemoChonkGpu<CpuBackend> (batch prefill, step decode, snapshot)
    let Some(be) = NvBackend::try_new() else {
        eprintln!("no CUDA GPU available; skipping NvBackend check");
        return;
    };
    let mut nv_batch = NemoChonkGpu::load(&f.0, be, 32).unwrap();
    let nv_logits = nv_batch.eval(&prompt).unwrap();
    let diff_nv = cg_logits.iter().zip(&nv_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_mag = cg_logits.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    let rel_nv = diff_nv / max_mag;
    eprintln!("nemochonk_synthetic: CpuBackend vs NvBackend max_diff = {diff_nv:.6} (max_mag = {max_mag:.3}, rel = {rel_nv:.5})");
    assert!(rel_nv < 2e-2, "NvBackend vs CpuBackend relative mismatch: {rel_nv}");

    // Step-by-step decode matches batch prefill on GPU
    let mut nv_step = NemoChonkGpu::load(&f.0, NvBackend::new().unwrap(), 32).unwrap();
    let mut step_logits = Vec::new();
    for &t in &prompt {
        step_logits = nv_step.eval(&[t]).unwrap();
    }
    let diff_step = nv_logits.iter().zip(&step_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("nemochonk_synthetic: NvBackend prefill vs step decode max_diff = {diff_step:.6}");
    assert!(diff_step < 5e-4, "NvBackend prefill vs decode mismatch: {diff_step}");

    // Snapshot / restore round-trip on GPU
    let snap = nv_batch.snapshot().unwrap();
    let next_a = nv_batch.eval(&[11, 23]).unwrap();
    nv_batch.restore(snap).unwrap();
    let next_b = nv_batch.eval(&[11, 23]).unwrap();
    assert_eq!(next_a, next_b, "GPU snapshot/restore mismatch");
    nv_batch.drop_snapshot(snap);
}
