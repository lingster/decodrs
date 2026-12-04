//! The CPU reference (`qwen4::Qwen4Model`) on Qwen4-35B-A3B (`qwen4exp`, 40
//! blocks plus an MTP block the forward pass skips; fused, quantized mixer
//! and GDN projections) against the reference llama-server's GPU fixtures
//! (`fixtures/qwen4_35b/`, from /data/cache/bonsai/qwen4-35b-ref, made by the
//! reference agent's `tools/fx_completions.py`). Skipped unless
//! `DECODRS_QWEN4_35B_MODEL` points at the first shard:
//!
//! ```text
//! DECODRS_QWEN4_35B_MODEL=/path/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
//!     cargo test --release -p decodrs-model --test qwen4_35b_reference -- --nocapture --test-threads=1
//! ```
//!
//! K/V and indexer keys are rounded to f16 as cached (the reference's cache).
//!
//! Tolerances from this model's own reference noise: llama.cpp's CPU backend
//! (`-ngl 0 --device none`, `fixtures/qwen4_35b/ggml_cpu_next_token_top20.json`)
//! against its GPU oracle on these prompts, over the tokens both top-20 lists
//! hold: head max |d| up to 0.830 (p100_code), mean up to 0.461 (p700_chat),
//! and its argmax differs on p700_prose (1436 vs 424, an oracle gap of 0.41).
//! Limits: head 1.0, mean 0.5.

#[path = "common/qwen4.rs"]
mod q4;

use std::sync::OnceLock;

use decodrs_model::qwen4::Qwen4Model;
use q4::{check_top, ids, top_of};

/// Largest |logprob difference| of a confident (> -6) reference token.
const HEAD_TOL: f64 = 1.0;
/// Mean |difference| over the reference's top-20 above -10.
const MEAN_TOL: f64 = 0.5;
use serde_json::Value;

fn model() -> Option<&'static Qwen4Model> {
    static M: OnceLock<Option<Qwen4Model>> = OnceLock::new();
    M.get_or_init(|| {
        let Some(p) = std::env::var_os("DECODRS_QWEN4_35B_MODEL") else {
            eprintln!("DECODRS_QWEN4_35B_MODEL not set; skipping");
            return None;
        };
        Some(Qwen4Model::load(p).unwrap_or_else(|e| panic!("load: {e}")))
    })
    .as_ref()
}

fn case(name: &str) -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    let f = F.get_or_init(|| serde_json::from_str(include_str!("fixtures/qwen4_35b/next_token_top20.json")).unwrap());
    &f["cases"][name]
}

/// llama.cpp's CPU backend on the same prompt, when measured.
fn cpu_case(name: &str) -> Option<Vec<(u32, f64)>> {
    static F: OnceLock<Value> = OnceLock::new();
    let f = F.get_or_init(|| serde_json::from_str(include_str!("fixtures/qwen4_35b/ggml_cpu_next_token_top20.json")).unwrap());
    let c = &f["cases"][name];
    (!c.is_null()).then(|| top_of(&c["top20"]))
}

fn gate_b(name: &str) {
    let Some(m) = model() else { return };
    let c = case(name);
    let toks = ids(&c["prompt_ids"]);
    let mut st = m.new_state();
    st.f16_cache = true;
    let t0 = std::time::Instant::now();
    let logits = m.eval(&mut st, &toks);
    eprintln!("{name}: {} prompt tokens in {:.1} s", toks.len(), t0.elapsed().as_secs_f64());
    check_top(name, &logits, &top_of(&c["top20"]), cpu_case(name), (HEAD_TOL, MEAN_TOL));
}

#[test]
fn hparams_skip_the_mtp_block() {
    let Some(m) = model() else { return };
    let hp = m.hparams();
    assert_eq!((hp.n_layer, hp.n_embd, hp.n_head, hp.n_head_kv, hp.n_expert, hp.n_expert_used, hp.hc_low_rank), (40, 2048, 16, 2, 256, 8, 256));
    assert_eq!(hp.recurrent.iter().filter(|r| !**r).count(), 10);
    assert_eq!((hp.gdn_v_heads(), hp.gdn_k_heads(), hp.ple.as_ref().map(|p| p.head_dim)), (32, 16, Some(128)));
}

#[test]
fn next_p1_one_token() {
    gate_b("p1_one_token");
}

#[test]
fn next_p10_english() {
    gate_b("p10_english");
}

#[test]
fn next_p100_prose() {
    gate_b("p100_prose");
}

#[test]
fn next_p100_code() {
    gate_b("p100_code");
}

#[test]
fn next_p700_chat() {
    gate_b("p700_chat");
}

#[test]
fn next_p700_prose() {
    gate_b("p700_prose");
}

/// Measurement, not a gate (`--ignored measure_all_prompts`): head / mean
/// |d| of the CPU reference against the CUDA fixture on every next-token
/// prompt, smallest first (about 9 tokens/s: the 14 prompts up to 5,000
/// tokens take about an hour). `DECODRS_Q4_MEASURE_MAX` caps the prompt length,
/// `DECODRS_Q4_MEASURE_ONLY` names one prompt (and lists its reference tokens),
/// `DECODRS_Q4_MEASURE_F32_CACHE=1` keeps the cache unrounded.
#[test]
#[ignore]
fn measure_all_prompts() {
    let Some(m) = model() else { return };
    let max = std::env::var("DECODRS_Q4_MEASURE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    // one prompt only, with its 20 reference tokens; the cache kept in f32 instead of rounded to f16
    let only = std::env::var("DECODRS_Q4_MEASURE_ONLY").ok();
    let f32_cache = std::env::var("DECODRS_Q4_MEASURE_F32_CACHE").is_ok_and(|v| v == "1");
    let mut cases: Vec<(&String, &Value)> = all_cases().iter().collect();
    cases.sort_by_key(|(_, c)| c["prompt_ids"].as_array().unwrap().len());
    for (name, c) in cases {
        let toks = ids(&c["prompt_ids"]);
        if toks.len() > max {
            continue;
        }
        if only.as_ref().is_some_and(|o| o != name) {
            continue;
        }
        let mut st = m.new_state();
        st.f16_cache = !f32_cache;
        let t0 = std::time::Instant::now();
        let logits = m.eval(&mut st, &toks);
        let top = top_of(&c["top20"]);
        let lp = q4::log_softmax(&logits);
        let (head, mean) = q4::distance(&lp, &top);
        eprintln!("measure {name}: {} tokens in {:.0} s; top1 ref {} mine {}; head max |d| {head:.4}, mean |d| {mean:.4}", toks.len(), t0.elapsed().as_secs_f64(), top[0].0, q4::argmax(&logits));
        if only.is_some() {
            for (id, r) in &top {
                eprintln!("measure {name}:   token {id}: reference {r:.4}, mine {:.4}", lp[*id as usize]);
            }
        }
    }
}

fn all_cases() -> &'static serde_json::Map<String, Value> {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| serde_json::from_str(include_str!("fixtures/qwen4_35b/next_token_top20.json")).unwrap())["cases"].as_object().unwrap()
}
