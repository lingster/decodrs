#![allow(dead_code)]
//! Shared pieces of the qwen4exp real-model gates: the model (loaded once
//! per test binary), the fixtures, and the top-20 comparison.

use std::sync::OnceLock;

use decodrs_model::qwen4::Qwen4Model;
use serde_json::Value;

/// Largest |logprob difference| allowed per top-20 token of the reference
/// whose reference logprob is above `TAIL` (the confident head). General
/// build: llama.cpp's CPU backend vs its GPU oracle reaches 0.70.
pub const HEAD_TOL: f64 = 0.8;
/// Mean |difference| over the top-20 tokens with a reference logprob above
/// `DEEP`. General build: the reference's own CPU-vs-GPU mean reaches 0.46.
pub const MEAN_TOL: f64 = 0.5;
/// The coder build (2-3 bit i-quant experts) amplifies rounding more: on
/// `p100_code` llama.cpp's CPU backend differs from its GPU oracle by 0.79 /
/// 0.72 (head / mean) and this reference from the CPU backend by 0.90 / 0.43;
/// a layer-by-layer `llama-eval-callback` comparison (examples/qwen4_trace)
/// shows drift, no step.
pub const CODER_HEAD_TOL: f64 = 1.3;
pub const CODER_MEAN_TOL: f64 = 0.8;
/// Coder greedy near-tie: teacher-forced on the GPU oracle's `p100_code`
/// continuation, llama.cpp's own CPU backend picks a different token than the
/// oracle at steps 69 and 75 (oracle gaps 0.15, 0.03) and shrinks the
/// oracle's 0.63 gap at step 96 to 0.44, where we differ.
pub const CODER_TIE: f64 = 0.8;

/// The greedy near-tie limit of a fixture kind.
pub fn tie(kind: &str) -> f64 {
    if kind.starts_with("coder_") {
        CODER_TIE
    } else {
        TIE
    }
}

/// Qwen4-35B-A3B (`a3b_` fixtures): llama.cpp's own CPU backend against its
/// GPU oracle reaches head 0.830 / mean 0.461 on this model
/// (`qwen4_35b_reference.rs`).
/// The device gates add the per-prompt reference spread to these
/// (`common/q4_a3b.rs`, rule 1).
pub const A3B_HEAD_TOL: f64 = 1.0;
pub const A3B_MEAN_TOL: f64 = 0.5;

/// `(head, mean)` tolerances of a fixture kind.
pub fn tolerances(kind: &str) -> (f64, f64) {
    if kind.starts_with("coder_") {
        (CODER_HEAD_TOL, CODER_MEAN_TOL)
    } else if kind.starts_with("a3b_") {
        (A3B_HEAD_TOL, A3B_MEAN_TOL)
    } else {
        (HEAD_TOL, MEAN_TOL)
    }
}
/// Reference logprobs below this are "tail": checked only by the mean.
pub const TAIL: f64 = -6.0;
/// Below this the reference's own backends disagree by whole units: not compared.
pub const DEEP: f64 = -10.0;
/// A greedy step (or an argmax) may differ only at a near-tie: the
/// reference's own top-2 gap there is below `TIE` (general build).
pub const TIE: f64 = 0.5;
/// Greedy steps may differ only at the oracle's near-ties, and at most at
/// this share of them (at least one): a coin flip per near-tie would differ
/// at about half.
pub const MAX_TIE_SHARE: f64 = 0.5;

/// The general build (`DECODRS_QWEN4_MODEL`), loaded once per test binary.
pub fn model() -> Option<&'static Qwen4Model> {
    static M: OnceLock<Option<Qwen4Model>> = OnceLock::new();
    load(&M, "DECODRS_QWEN4_MODEL")
}

/// The coder build (`DECODRS_QWEN4_CODER_MODEL`).
pub fn coder_model() -> Option<&'static Qwen4Model> {
    static M: OnceLock<Option<Qwen4Model>> = OnceLock::new();
    load(&M, "DECODRS_QWEN4_CODER_MODEL")
}

fn load(cell: &'static OnceLock<Option<Qwen4Model>>, env: &str) -> Option<&'static Qwen4Model> {
    cell.get_or_init(|| {
        let Some(p) = std::env::var_os(env) else {
            eprintln!("{env} not set; skipping");
            return None;
        };
        Some(Qwen4Model::load(p).unwrap_or_else(|e| panic!("load {env}: {e}")))
    })
    .as_ref()
}

fn fixture(kind: &str) -> &'static Value {
    static F: OnceLock<[Value; 11]> = OnceLock::new();
    let all = F.get_or_init(|| {
        [
            include_str!("../fixtures/qwen4exp/next_token_top20.json"),
            include_str!("../fixtures/qwen4exp/greedy_300.json"),
            include_str!("../fixtures/qwen4exp/coder_next_token_top20.json"),
            include_str!("../fixtures/qwen4exp/coder_greedy_300.json"),
            include_str!("../fixtures/qwen4exp/ggml_cpu_next_token_top20.json"),
            include_str!("../fixtures/qwen4exp/coder_ggml_cpu_next_token_top20.json"),
            include_str!("../fixtures/qwen4_35b/next_token_top20.json"),
            include_str!("../fixtures/qwen4_35b/greedy_300.json"),
            include_str!("../fixtures/qwen4_35b/ggml_cpu_next_token_top20.json"),
            include_str!("../fixtures/qwen4_35b/ggml_cpu_greedy_forced_top5.json"),
            include_str!("../fixtures/qwen4_35b/ggml_cpu_greedy_one_batch.json"),
        ]
        .map(|s| serde_json::from_str(s).unwrap())
    });
    let i = ["next_token_top20", "greedy_300", "coder_next_token_top20", "coder_greedy_300", "ggml_cpu_next_token_top20", "coder_ggml_cpu_next_token_top20", "a3b_next_token_top20", "a3b_greedy_300", "a3b_ggml_cpu_next_token_top20", "a3b_ggml_cpu_greedy_forced_top5", "a3b_ggml_cpu_greedy_one_batch"]
        .iter()
        .position(|&k| k == kind)
        .unwrap_or_else(|| panic!("no fixture {kind}"));
    &all[i]
}

/// `kind` = `[coder_]next_token_top20`, `[coder_]greedy_300`, or
/// `[coder_]ggml_cpu_next_token_top20` (llama.cpp's own CPU backend on the general
/// build's next-token prompts: the measure of the reference's noise).
pub fn case(kind: &str, name: &str) -> &'static Value {
    let c = &fixture(kind)["cases"][name];
    assert!(!c.is_null(), "no {kind} fixture {name}");
    c
}

/// [`case`], or `None` when the fixture lacks it.
pub fn case_opt(kind: &str, name: &str) -> Option<&'static Value> {
    let c = &fixture(kind)["cases"][name];
    (!c.is_null()).then_some(c)
}

pub fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

pub fn top_of(v: &Value) -> Vec<(u32, f64)> {
    v.as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap())).collect()
}

pub fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    l.iter().map(|&x| x as f64 - lse).collect()
}

pub fn argmax(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap() as u32
}

/// `(head max |d|, mean |d|)` of logprobs `lp` against a top-20 list.
pub fn distance(lp: &[f64], top: &[(u32, f64)]) -> (f64, f64) {
    let d: Vec<(f64, f64)> = top.iter().map(|&(id, r)| (r, (lp[id as usize] - r).abs())).collect();
    let head_max = d.iter().filter(|(r, _)| *r > TAIL).map(|&(_, x)| x).fold(0.0, f64::max);
    let kept: Vec<f64> = d.iter().filter(|(r, _)| *r > DEEP).map(|&(_, x)| x).collect();
    (head_max, kept.iter().sum::<f64>() / kept.len() as f64)
}

/// Compare our next-token distribution with the reference top-20.
pub fn check_top(name: &str, logits: &[f32], top: &[(u32, f64)], cpu: Option<Vec<(u32, f64)>>, (head_tol, mean_tol): (f64, f64)) {
    let lp = log_softmax(logits);
    let (head_max, mean) = distance(&lp, top);
    if let Some(cpu) = cpu {
        let (h, m) = distance(&lp, &cpu);
        eprintln!("{name}: against llama.cpp's CPU backend: head max |d| {h:.4}, mean |d| {m:.4}");
    }
    let mine = argmax(logits);
    eprintln!(
        "{name}: top1 ref {} ({:.4}) mine {} ({:.4}), head max |d| {head_max:.4}, mean |d| {mean:.4}",
        top[0].0, top[0].1, mine, lp[mine as usize]
    );
    for &(id, r) in top.iter().filter(|&&(id, r)| r > DEEP && (lp[id as usize] - r).abs() > 0.3) {
        eprintln!("{name}:   token {id}: reference {r:.4}, mine {:.4}", lp[id as usize]);
    }
    let near_tie = top.len() > 1 && top[0].1 - top[1].1 < TIE;
    assert!(mine == top[0].0 || near_tie, "{name}: argmax {mine} != reference {}", top[0].0);
    assert!(head_max <= head_tol, "{name}: head |d| {head_max} > {head_tol}");
    assert!(mean <= mean_tol, "{name}: mean |d| {mean} > {mean_tol}");
}
