//! Gates (b) and (c) of the Inkling-2 port: the CPU reference against the
//! reference llama-server (upstream llama.cpp, the oracle the reference
//! agent ran on GPU 0 with `-ngl 99 -fa on`) on the fixture prompts in
//! `fixtures/inkling2/reference.json` (format and provenance in that file's
//! `source` field). Skipped unless `BONSAI_INKLING_MODEL` points at
//! `Inkling-2-Mini-UD-Q4_K_XL.gguf`.
//!
//! ```text
//! BONSAI_INKLING_MODEL=/path/Inkling-2-Mini-UD-Q4_K_XL.gguf \
//!     cargo test --release -p bonsai-model --test inkling_reference -- --nocapture
//! ```
//!
//! Tolerances (see `docs/inkling2-architecture.md`, section 9): the reference
//! quantises activations to 8 bits in front of its Q8_0 / NVFP4 matmuls,
//! keeps K/V in f16 and runs flash attention in f16; the CPU reference is
//! plain f32. Those roundings move log-probabilities by about 1e-2 for
//! confident tokens and more in the tail.

use std::sync::OnceLock;

use bonsai_model::inkling::InklingModel;
use serde_json::Value;

/// Largest |logprob difference| allowed per top-20 token of the reference
/// whose reference logprob is above `TAIL` (the confident head).
const HEAD_TOL: f64 = 0.15;
/// Mean |difference| over all top-20 tokens.
const MEAN_TOL: f64 = 0.08;
/// Reference logprobs below this are "tail": checked only by the mean.
const TAIL: f64 = -6.0;
/// A greedy divergence is accepted only at a near-tie: the two candidates'
/// logprobs differ by less than this in the reference (or in ours).
const TIE: f64 = 0.1;

fn model() -> Option<&'static InklingModel> {
    static M: OnceLock<Option<InklingModel>> = OnceLock::new();
    M.get_or_init(|| {
        let Some(p) = std::env::var_os("BONSAI_INKLING_MODEL") else {
            eprintln!("BONSAI_INKLING_MODEL not set; skipping");
            return None;
        };
        Some(InklingModel::load(p).expect("load BONSAI_INKLING_MODEL"))
    })
    .as_ref()
}

fn fixtures() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| serde_json::from_str(include_str!("fixtures/inkling2/reference.json")).unwrap())
}

/// `kind` = `next_token` or `greedy`.
fn case(kind: &str, name: &str) -> &'static Value {
    let c = &fixtures()[kind]["cases"][name];
    assert!(!c.is_null(), "no {kind} fixture {name}");
    c
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    l.iter().map(|&x| x as f64 - lse).collect()
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap() as u32
}

/// Compare our next-token distribution with the reference top-20.
fn check_top(name: &str, logits: &[f32], top: &[(u32, f64)]) {
    let lp = log_softmax(logits);
    let d: Vec<f64> = top.iter().map(|&(id, r)| lp[id as usize] - r).collect();
    let head_max = top.iter().zip(&d).filter(|((_, r), _)| *r > TAIL).map(|(_, x)| x.abs()).fold(0.0, f64::max);
    let mean = d.iter().map(|x| x.abs()).sum::<f64>() / d.len() as f64;
    let mine = argmax(logits);
    eprintln!(
        "{name}: top1 ref {} ({:.4}) mine {} ({:.4}), head max |d| {head_max:.4}, mean |d| {mean:.4}",
        top[0].0, top[0].1, mine, lp[mine as usize]
    );
    let near_tie = top.len() > 1 && top[0].1 - top[1].1 < TIE;
    assert!(mine == top[0].0 || near_tie, "{name}: argmax {mine} != reference {}", top[0].0);
    assert!(head_max <= HEAD_TOL, "{name}: head |d| {head_max} > {HEAD_TOL}");
    assert!(mean <= MEAN_TOL, "{name}: mean |d| {mean} > {MEAN_TOL}");
}

fn top_of(c: &Value) -> Vec<(u32, f64)> {
    c["top"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap())).collect()
}

/// Gate (b) for one fixture: the next-token distribution after the prompt.
fn gate_b(name: &str) {
    let Some(m) = model() else { return };
    let c = case("next_token", name);
    let toks = ids(&c["tokens"]);
    let mut st = m.new_state();
    let t0 = std::time::Instant::now();
    let logits = m.eval(&mut st, &toks);
    eprintln!("{name}: {} prompt tokens in {:.1} s", toks.len(), t0.elapsed().as_secs_f64());
    check_top(name, &logits, &top_of(&c));
}

/// Gate (c) for one fixture: greedy continuation equals the reference's, or
/// diverges only where the reference itself had a near-tie between the two
/// tokens involved (its recorded top-2 gap at that step is below `TIE`).
fn gate_c(name: &str) {
    let Some(m) = model() else { return };
    let c = case("greedy", name);
    let toks = ids(&c["tokens"]);
    let want = ids(&c["gen"]);
    let top2 = c["top2"].as_array().unwrap();
    let mut st = m.new_state();
    let t0 = std::time::Instant::now();
    let mut logits = m.eval(&mut st, &toks);
    for (i, &w) in want.iter().enumerate() {
        let got = argmax(&logits);
        if got != w {
            let lp = log_softmax(&logits);
            let r: Vec<(u64, f64)> = top2[i].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap(), p[1].as_f64().unwrap())).collect();
            let ref_gap = r[0].1 - r[1].1;
            eprintln!(
                "{name}: greedy step {i}: mine {got} ({:.4}) ref {w} ({:.4} mine, {:.4} ref); ref top-2 {r:?}, gap {ref_gap:.4}",
                lp[got as usize], lp[w as usize], r[0].1
            );
            assert!(
                r[1].0 == got as u64 && ref_gap < TIE,
                "{name}: greedy diverges at step {i} without a near-tie in the reference"
            );
            return;
        }
        if i + 1 < want.len() {
            logits = m.eval(&mut st, &[w]);
        }
    }
    eprintln!("{name}: greedy {} tokens identical ({:.0} s)", want.len(), t0.elapsed().as_secs_f64());
}

// ---- gate (b): next-token top-20, one test per fixture prompt ----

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
fn next_p700_prose() {
    gate_b("p700_prose");
}

#[test]
fn next_p700_chat() {
    gate_b("p700_chat");
}

#[test]
fn next_p1500_prose() {
    gate_b("p1500_prose");
}

#[test]
fn next_p1500_code() {
    gate_b("p1500_code");
}

/// Past the sliding window by far and below the log-scale floor (8192).
#[test]
#[ignore = "about 10 minutes on CPU; run with --ignored"]
fn next_p5000_prose() {
    gate_b("p5000_prose");
}

/// Past the log-scale floor: `tau > 1` on the full-attention layers.
#[test]
#[ignore = "about 25 minutes on CPU; run with --ignored"]
fn next_p10000_prose() {
    gate_b("p10000_prose");
}

#[test]
#[ignore = "about 25 minutes on CPU; run with --ignored"]
fn next_p10000_chat() {
    gate_b("p10000_chat");
}

// ---- gate (c): 300-token greedy continuations ----

#[test]
fn greedy_p10_english() {
    gate_c("p10_english");
}

#[test]
fn greedy_p100_code() {
    gate_c("p100_code");
}

#[test]
fn greedy_p700_chat() {
    gate_c("p700_chat");
}

#[test]
fn greedy_p1500_prose() {
    gate_c("p1500_prose");
}

#[test]
#[ignore = "about 30 minutes on CPU; run with --ignored"]
fn greedy_p10000_chat() {
    gate_c("p10000_chat");
}
