//! End-to-end synthetic tests for `muse-glimmer`:
//! - `MuseModel` (CPU reference) vs `MuseGpu<CpuBackend>` vs `MuseGpu<NvBackend>`
//! - 4 layers (3 SWA+RoPE + 1 full+NoPE), `Q4_K` weights, `n_head = 32`,
//!   `n_head_kv = 2`, `head_dim = 128`, `n_swa = 8`
//! - Prefill batch crossing the SWA boundary (`15` tokens > `n_swa = 8`),
//!   followed by 5 single-token decode steps, plus `eval_k` and `snapshot`/`restore`.

mod common;

use common::{Builder, Kv, TempModel, Tensor};
use decodrs_api::{Forward, Logits};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_model::muse::{MuseGpu, MuseModel, MuseNumerics};

const NE: usize = 256;
const NH: usize = 32;
const NKV: usize = 2;
const HD: usize = 128;
const NFF: usize = 512;
const VOCAB: usize = 256;
const N_LAYER: usize = 4;
const N_SWA: usize = 8;

fn q4k_mat(b: &mut Builder, rng: &mut Rng, name: &str, n_in: usize, n_out: usize) {
    let mut d = random_matrix(QFmt::Q4K, rng, n_out, n_in, 1);
    // Keep d/dmin modest so activations and logits stay unsaturated (< softcap 20)
    let scale = 0.004 / (n_in as f32).sqrt();
    for blk in d.chunks_exact_mut(144) {
        let s = scale * (0.5 + rng.uniform().abs());
        let sm = scale * 0.2 * rng.uniform().abs();
        blk[0..2].copy_from_slice(&decodrs_gguf::quant::f32_to_f16(s).to_le_bytes());
        blk[2..4].copy_from_slice(&decodrs_gguf::quant::f32_to_f16(sm).to_le_bytes());
    }
    b.tensors.insert(
        name.into(),
        Tensor {
            dims: vec![n_in as u64, n_out as u64],
            ggml_type: QFmt::Q4K.ggml_type(),
            data: d,
        },
    );
}

fn vecf(b: &mut Builder, rng: &mut Rng, name: &str, n: usize, mean: f32) {
    let v: Vec<f32> = (0..n).map(|_| mean + 0.1 * rng.normal()).collect();
    b.f32_tensor(name, &[n], &v);
}

fn tiny_muse(seed: u64) -> TempModel {
    let mut rng = Rng(0xA5A5_1234_5678_9ABC ^ seed);
    let mut b = Builder::default();
    let a = "muse-glimmer";
    b.kv("general.architecture", Kv::Str(a.into()));
    for (k, v) in [
        ("context_length", 128),
        ("embedding_length", NE),
        ("block_count", N_LAYER),
        ("feed_forward_length", NFF),
        ("attention.head_count", NH),
        ("attention.head_count_kv", NKV),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
        ("attention.sliding_window", N_SWA),
        ("rope.dimension_count", HD),
    ] {
        b.kv(&format!("{a}.{k}"), Kv::U32(v as u32));
    }
    b.kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Kv::F32(1e-5));
    b.kv(&format!("{a}.rope.freq_base"), Kv::F32(500000.0));
    b.kv(&format!("{a}.rope.freq_base_swa"), Kv::F32(500000.0));
    b.kv(&format!("{a}.logit_scale"), Kv::F32(0.19611613));
    b.kv(&format!("{a}.final_logit_softcapping"), Kv::F32(20.0));
    b.kv(
        &format!("{a}.attention.sliding_window_pattern"),
        Kv::I32Arr(vec![1, 1, 1, 0]),
    );

    let r = &mut rng;
    q4k_mat(&mut b, r, "token_embd.weight", NE, VOCAB);
    q4k_mat(&mut b, r, "output.weight", NE, VOCAB);
    vecf(&mut b, r, "output_norm.weight", NE, 1.0);
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        vecf(&mut b, r, &n("attn_norm"), NE, 1.0);
        vecf(&mut b, r, &n("post_attention_norm"), NE, 1.0);
        vecf(&mut b, r, &n("attn_q_norm"), HD, 3.87);
        vecf(&mut b, r, &n("attn_k_norm"), HD, 1.0);
        q4k_mat(&mut b, r, &n("attn_q"), NE, NH * HD);
        q4k_mat(&mut b, r, &n("attn_k"), NE, NKV * HD);
        q4k_mat(&mut b, r, &n("attn_v"), NE, NKV * HD);
        q4k_mat(&mut b, r, &n("attn_gate"), NE, NH * HD);
        q4k_mat(&mut b, r, &n("attn_output"), NH * HD, NE);
        vecf(&mut b, r, &n("ffn_norm"), NE, 1.0);
        vecf(&mut b, r, &n("post_ffw_norm"), NE, 1.0);
        q4k_mat(&mut b, r, &n("ffn_gate"), NE, NFF);
        q4k_mat(&mut b, r, &n("ffn_up"), NE, NFF);
        q4k_mat(&mut b, r, &n("ffn_down"), NFF, NE);
    }
    TempModel(b.write("muse-tiny"))
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap()
}

#[test]
fn muse_gpu_matches_cpu_reference() {
    let file = tiny_muse(42);
    let ref_model = MuseModel::load(&file.0).unwrap().with_numerics(MuseNumerics::F16Cache);
    let mut cpu_gpu = MuseGpu::load(&file.0, CpuBackend::new(), 64).unwrap();
    let mut nv_gpu = MuseGpu::load(&file.0, NvBackend::new().expect("CUDA GPU"), 64).unwrap();

    // Prompt of 15 tokens (crosses SWA = 8 boundary), then 5 decode steps
    let prompt: Vec<u32> = (0..15).map(|i| (i * 13 + 7) % VOCAB as u32).collect();
    let mut ref_st = ref_model.new_state();
    let ref_p = ref_model.eval(&mut ref_st, &prompt);
    let cpu_p = cpu_gpu.eval(&prompt).unwrap();
    let nv_p = nv_gpu.eval(&prompt).unwrap();

    // MuseGpu<CpuBackend> vs MuseModel(F16Cache): exact f32 math (except int8 Q4K activation quant on CpuBackend)
    let d_cpu_ref = max_diff(&cpu_p, &ref_p);
    let d_nv_cpu = max_diff(&nv_p, &cpu_p);
    let rms = (ref_p.iter().map(|x| x * x).sum::<f32>() / ref_p.len() as f32).sqrt();
    eprintln!(
        "prefill(15): max|cpu_gpu - ref|={d_cpu_ref:.4e}, max|nv_gpu - cpu_gpu|={d_nv_cpu:.4e}, rms={rms:.4}, argmax ref={} cpu={} nv={}",
        argmax(&ref_p),
        argmax(&cpu_p),
        argmax(&nv_p)
    );
    assert!(d_cpu_ref < 0.05 * rms.max(1.0), "cpu_gpu vs ref diff too high: {d_cpu_ref}");
    assert!(d_nv_cpu < 1e-2, "nv_gpu vs cpu_gpu diff too high: {d_nv_cpu}");
    assert_eq!(argmax(&cpu_p), argmax(&nv_p));

    // Take a snapshot after prompt, then decode 5 tokens
    let snap = nv_gpu.snapshot().unwrap();
    let mut tok = argmax(&nv_p) as u32;
    let mut step_logits = Vec::new();
    for step in 0..5 {
        let rl = ref_model.eval(&mut ref_st, &[tok]);
        let cl = cpu_gpu.eval(&[tok]).unwrap();
        let nl = nv_gpu.eval(&[tok]).unwrap();
        let dn = max_diff(&nl, &cl);
        let dr = max_diff(&cl, &rl);
        eprintln!(
            "decode step {step}: max|nv - cpu|={dn:.4e}, max|cpu - ref|={dr:.4e}, argmax ref={} cpu={} nv={}",
            argmax(&rl),
            argmax(&cl),
            argmax(&nl)
        );
        assert!(dn < 1e-2, "step {step}: nv vs cpu diff {dn}");
        assert_eq!(argmax(&cl), argmax(&nl));
        step_logits.push(nl);
        tok = argmax(&cl) as u32;
    }

    // Verify restore + eval_k matches the exact same step 0 logits
    nv_gpu.restore(snap).unwrap();
    let first_tok = argmax(&nv_p) as u32;
    match nv_gpu.eval_k(&[first_tok], 5).unwrap() {
        Logits::Sparse(cands) => {
            let best = cands.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            assert_eq!(best.0 as usize, argmax(&step_logits[0]));
            assert!((best.1 - step_logits[0][best.0 as usize]).abs() < 1e-5);
        }
        Logits::Dense(_) => panic!("expected Sparse logits for k=5"),
    }
    nv_gpu.drop_snapshot(snap);
}
