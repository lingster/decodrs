//! Checks against the original llama.cpp fork (`llama-server`, commit 285542d,
//! `-ngl 0 -c 4096`) for the real model. Skipped unless `DECODRS_MODEL` points
//! at `Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf`:
//!
//! ```text
//! DECODRS_MODEL=/path/to/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
//!     cargo test --release -p decodrs-model --test reference -- --nocapture
//! ```
//!
//! The fixtures below were captured from the reference server with
//! `POST /tokenize {"content": .., "parse_special": true}` and
//! `POST /completion {"prompt": [ids], "n_predict": 1, "temperature": 0,
//! "n_probs": 20, "cache_prompt": false, "post_sampling_probs": false}`
//! (`tokens_evaluated` confirmed that no BOS is prepended).
//!
//! Tolerances: the reference quantises activations to 8 bits before every
//! ternary mat-vec, which makes its logprobs noisy at the 1e-2 level (see the
//! crate docs, "Numerics"); deep-tail tokens (logprob < -7) are noisier still.

mod common;

use std::sync::OnceLock;

use decodrs_model::{CpuModel, Numerics};
use common::fixtures::*;

/// The model, loaded once for the whole test binary; `None` when
/// `DECODRS_MODEL` is unset (tests then pass trivially).
fn model() -> Option<&'static CpuModel> {
    static MODEL: OnceLock<Option<CpuModel>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let Some(path) = std::env::var_os("DECODRS_MODEL") else {
                eprintln!("DECODRS_MODEL not set; skipping real-model tests");
                return None;
            };
            Some(CpuModel::load(path).expect("load DECODRS_MODEL"))
        })
        .as_ref()
}

/// log-softmax over the full vocabulary, in f64.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max
        + logits
            .iter()
            .map(|&l| (l as f64 - max).exp())
            .sum::<f64>()
            .ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

fn top_ids(logits: &[f32], n: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    idx.truncate(n);
    idx
}

struct Agreement {
    top1_delta: f64,
    mean_abs: f64,
    max_abs: f64,
    overlap: usize,
}

fn compare(fx: &Fixture, logits: &[f32], label: &str) -> Agreement {
    let lp = log_softmax(logits);
    let mine = top_ids(logits, fx.top.len());
    assert_eq!(
        mine[0], fx.top[0].0,
        "{} ({label}): argmax differs from the reference",
        fx.name
    );
    let deltas: Vec<f64> = fx
        .top
        .iter()
        .map(|&(id, r)| lp[id as usize] - r as f64)
        .collect();
    let a = Agreement {
        top1_delta: deltas[0],
        mean_abs: deltas.iter().map(|d| d.abs()).sum::<f64>() / deltas.len() as f64,
        max_abs: deltas.iter().map(|d| d.abs()).fold(0.0, f64::max),
        overlap: fx.top.iter().filter(|(id, _)| mine.contains(id)).count(),
    };
    eprintln!(
        "{:<11} {:>3} tokens ({label}): argmax {} ok, top-20 overlap {}/20, top-1 dlogprob {:+.5}, \
         mean|d| {:.5}, max|d| {:.5}",
        fx.name,
        fx.tokens.len(),
        mine[0],
        a.overlap,
        a.top1_delta,
        a.mean_abs,
        a.max_abs
    );
    a
}

fn assert_close(a: &Agreement, fx: &Fixture) {
    assert!(a.overlap >= 18, "{}: top-20 overlap {}", fx.name, a.overlap);
    assert!(
        a.top1_delta.abs() < 0.02,
        "{}: top-1 logprob off by {}",
        fx.name,
        a.top1_delta
    );
    assert!(
        a.mean_abs < 0.06,
        "{}: mean |dlogprob| {}",
        fx.name,
        a.mean_abs
    );
    assert!(
        a.max_abs < 0.15,
        "{}: max |dlogprob| {}",
        fx.name,
        a.max_abs
    );
}

#[test]
fn hparams_of_the_real_model() {
    let Some(model) = model() else { return };
    let hp = model.hparams();
    assert_eq!(hp.arch, "qwen35");
    assert_eq!((hp.n_vocab, hp.n_embd, hp.n_ff), (248320, 5120, 17408));
    assert_eq!((hp.n_layer, hp.n_layer_all, hp.n_layer_nextn), (64, 65, 1));
    assert_eq!((hp.n_head, hp.n_head_kv), (24, 4));
    assert_eq!(
        (hp.n_embd_head_k, hp.n_embd_head_v, hp.n_rot),
        (256, 256, 64)
    );
    assert_eq!(hp.rope_sections, [11, 11, 10, 0]);
    assert_eq!(hp.rope_freq_base, 1e7);
    assert_eq!(hp.f_norm_rms_eps, 1e-6);
    assert_eq!(
        (
            hp.ssm_d_conv,
            hp.ssm_d_state,
            hp.ssm_n_group,
            hp.ssm_dt_rank,
            hp.ssm_d_inner
        ),
        (4, 128, 16, 48, 6144)
    );
    assert_eq!(hp.full_attention_interval, 4);
    for il in 0..64 {
        assert_eq!(hp.is_recurrent(il), il % 4 != 3, "layer {il}");
    }
    assert_eq!((hp.n_embd_attn(), hp.n_embd_kv()), (6144, 1024));
    assert_eq!(
        (hp.gdn_key_dim(), hp.gdn_value_dim(), hp.gdn_conv_dim()),
        (2048, 6144, 10240)
    );
    assert_eq!((hp.conv_state_len(), hp.gdn_state_len()), (30720, 786432));
    assert_eq!(
        (hp.bos_token_id, hp.eos_token_id, hp.add_bos_token),
        (Some(248044), Some(248046), false)
    );
    let h = hp.hadamard.as_ref().expect("prism.hadamard metadata");
    assert_eq!(h.block_size, 1024);
    assert_eq!(h.weight_names.len(), 401);
    assert!(
        h.inverse_weight_names.contains("token_embd.weight") && h.inverse_weight_names.len() == 1
    );
    assert!(h.gdn_v_grouped);
    let mut widths: Vec<usize> = h.signs.keys().cloned().collect();
    widths.sort();
    assert_eq!(widths, vec![5120, 6144, 17408]);
}

/// Prompts of 1, 17, 23 and 217 tokens, each evaluated as one batch.
#[test]
fn matches_reference_server() {
    let Some(model) = model() else { return };
    for fx in [&ONE_TOKEN, &CHAT_SHORT, &PLAIN_TEXT, &CHAT_LONG] {
        let t0 = std::time::Instant::now();
        let logits = model.eval(&mut model.new_state(), fx.tokens);
        let a = compare(fx, &logits, "one batch");
        eprintln!(
            "            evaluated in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        assert_close(&a, fx);
    }
}

/// Token-by-token and chunked evaluation must reproduce the single-batch
/// result (recurrent conv/delta-net state, KV cache, RoPE positions) and
/// therefore the reference too.
#[test]
fn stepwise_matches_batch_and_reference() {
    let Some(model) = model() else { return };
    let fx = &PLAIN_TEXT;

    let batch = model.eval(&mut model.new_state(), fx.tokens);

    let mut state = model.new_state();
    let mut step = Vec::new();
    for &t in fx.tokens {
        step = model.eval(&mut state, &[t]);
    }
    assert_eq!(state.n_past, fx.tokens.len());

    let mut state = model.new_state();
    model.eval(&mut state, &fx.tokens[..9]);
    let chunked = model.eval(&mut state, &fx.tokens[9..]);

    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let (d_step, d_chunk) = (max_diff(&batch, &step), max_diff(&batch, &chunked));
    eprintln!(
        "{}: max |dlogit| over the whole vocab: stepwise vs batch {d_step:.2e}, 9+14 chunks vs batch {d_chunk:.2e}",
        fx.name
    );
    assert!(
        d_step < 5e-3,
        "stepwise logits differ from batch by {d_step}"
    );
    assert!(
        d_chunk < 5e-3,
        "chunked logits differ from batch by {d_chunk}"
    );
    assert_close(&compare(fx, &step, "token by token"), fx);
}

/// The emulation of the reference CPU backend's lossy arithmetic stays within
/// the same noise band (it cannot be bit-identical; see the crate docs).
#[test]
fn ggml_cpu_numerics_within_noise_band() {
    let Some(path) = std::env::var_os("DECODRS_MODEL") else {
        return;
    };
    let emu = CpuModel::load_with(path, Numerics::GgmlCpu).unwrap();
    for fx in [&ONE_TOKEN, &CHAT_SHORT] {
        let logits = emu.eval(&mut emu.new_state(), fx.tokens);
        let a = compare(fx, &logits, "ggml-cpu numerics");
        assert!(
            a.overlap >= 18 && a.top1_delta.abs() < 0.05 && a.mean_abs < 0.1 && a.max_abs < 0.25
        );
    }
}
