//! The Qwen3-0.6B fixtures (`fixtures/qwen3/`, captured by the reference
//! agent from upstream `llama-server -ngl 99 -fa on` on the bf16 GGUF:
//! `POST /completion` on token ids, `temperature 0`, `n_probs 20`, no BOS)
//! and the distance measures every Qwen3 gate uses.
//!
//! Tolerances, from the reference against itself (`cpu_vs_gpu.json`:
//! llama.cpp's CPU backend against its GPU backend on the same file) on
//! p10 / p100 / p700 / p1500 prose: max |d| over the top-20 0.026 / 0.092 /
//! 0.115 / 0.027, mean 0.010 / 0.026 / 0.029 / 0.010, and a top-1 gap of
//! 0.16 on p1500. Our gates allow about twice that: head (reference
//! logprob above -6) max |d| <= [`HEAD_TOL`], mean over the top-20 above
//! -10 <= [`MEAN_TOL`], the argmax equal unless the reference's top-2 gap
//! is below [`TIE`].

#![allow(dead_code)]

use std::sync::OnceLock;

use serde_json::Value;

pub const HEAD_TOL: f64 = 0.25;
pub const MEAN_TOL: f64 = 0.08;
pub const TAIL: f64 = -6.0;
pub const DEEP: f64 = -10.0;
pub const TIE: f64 = 0.25;

/// `DECODRS_QWEN3_MODEL` (or `DECODRS_QWEN3_Q8`), or `None` and a note.
pub fn model_path(var: &str) -> Option<String> {
    let p = std::env::var(var).ok();
    if p.is_none() {
        eprintln!("{var} not set; skipping");
    }
    p
}

/// Which file the fixtures are of: the bf16 GGUF (`q8 = false`) or the
/// Q8_0 one (`q8_*.json`, captured the same way from the same server build
/// on `qwen3-0.6b-q8_0.gguf`: its activations are rounded to 8 bits in front
/// of every matmul, which moves e.g. the one-token logprobs by up to 1.2, so
/// the bf16 oracle is no oracle for it).
pub fn next_token_of(q8: bool) -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    static Q: OnceLock<Value> = OnceLock::new();
    if q8 {
        Q.get_or_init(|| serde_json::from_str(include_str!("../fixtures/qwen3/q8_next_token_top20.json")).unwrap())
    } else {
        F.get_or_init(|| serde_json::from_str(include_str!("../fixtures/qwen3/next_token_top20.json")).unwrap())
    }
}

pub fn greedy_of(q8: bool) -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    static Q: OnceLock<Value> = OnceLock::new();
    if q8 {
        Q.get_or_init(|| serde_json::from_str(include_str!("../fixtures/qwen3/q8_greedy_300.json")).unwrap())
    } else {
        F.get_or_init(|| serde_json::from_str(include_str!("../fixtures/qwen3/greedy_300.json")).unwrap())
    }
}

pub fn next_token() -> &'static Value {
    next_token_of(false)
}

pub fn greedy() -> &'static Value {
    greedy_of(false)
}

pub fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

pub fn top_of(v: &Value) -> Vec<(u32, f64)> {
    v.as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap())).collect()
}

/// `(prompt ids, reference top-20)` of a next-token case.
pub fn case(name: &str) -> (Vec<u32>, Vec<(u32, f64)>) {
    case_of(false, name)
}

pub fn case_of(q8: bool, name: &str) -> (Vec<u32>, Vec<(u32, f64)>) {
    let c = &next_token_of(q8)["cases"][name];
    assert!(!c.is_null(), "no fixture {name}");
    (ids(&c["prompt_ids"]), top_of(&c["top20"]))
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
    (head_max, kept.iter().sum::<f64>() / kept.len().max(1) as f64)
}

/// Compare a next-token distribution with the reference top-20, scaled
/// tolerances (`scale` = 1 for the 16-bit file).
pub fn check_top(name: &str, logits: &[f32], top: &[(u32, f64)], scale: f64) -> (f64, f64) {
    let lp = log_softmax(logits);
    let (head_max, mean) = distance(&lp, top);
    let mine = argmax(logits);
    eprintln!("{name}: top1 ref {} ({:.4}) mine {} ({:.4}), head max |d| {head_max:.4}, mean |d| {mean:.4}", top[0].0, top[0].1, mine, lp[mine as usize]);
    let near_tie = top.len() > 1 && top[0].1 - top[1].1 < TIE * scale;
    assert!(mine == top[0].0 || near_tie, "{name}: argmax {mine} != reference {}", top[0].0);
    assert!(head_max <= HEAD_TOL * scale, "{name}: head |d| {head_max} > {}", HEAD_TOL * scale);
    assert!(mean <= MEAN_TOL * scale, "{name}: mean |d| {mean} > {}", MEAN_TOL * scale);
    (head_max, mean)
}

/// Teacher-forced greedy check of one step: our argmax must be the
/// reference's token unless the reference's top-2 gap there is below `TIE`.
/// Returns whether the step was a (tolerated) near-tie difference.
pub fn check_step(name: &str, i: usize, logits: &[f32], want: u32, top2: &Value, scale: f64) -> bool {
    let got = argmax(logits);
    if got == want {
        return false;
    }
    let lp = log_softmax(logits);
    let r: Vec<f64> = top2.as_array().unwrap().iter().map(|p| p[1].as_f64().unwrap()).collect();
    let (ref_gap, our_gap) = (r[0] - r[1], lp[got as usize] - lp[want as usize]);
    eprintln!("{name}: step {i}: mine {got}, ref {want}; reference top-2 gap {ref_gap:.4}, our gap {our_gap:.4}");
    assert!(ref_gap < TIE * scale && our_gap < HEAD_TOL * scale, "{name}: step {i} differs without a near-tie");
    true
}
