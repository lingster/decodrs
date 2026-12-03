//! Gates (b) and (c) of the Inkling-2 port: the CPU reference against the
//! reference llama-server (upstream llama.cpp, the oracle the reference
//! agent ran on GPU 0 with `-ngl 99 -fa on`) on the fixture prompts in
//! `fixtures/inkling2/reference.json` (format and provenance in that file's
//! `source` field). Skipped unless `DECODRS_INKLING_MODEL` points at
//! `Inkling-2-Mini-UD-Q4_K_XL.gguf`.
//!
//! ```text
//! DECODRS_INKLING_MODEL=/path/Inkling-2-Mini-UD-Q4_K_XL.gguf \
//!     cargo test --release -p decodrs-model --test inkling_reference -- --nocapture
//! ```
//!
//! Tolerances. The reference is not exact: on the GPU it quantises
//! activations to 8 bits in front of its Q8_0 / NVFP4 matmuls and keeps K/V
//! in f16; the CPU reference is plain f32. In this model that noise does not
//! stay small: the 48 layer visits each route to 8 of 128 experts, and a
//! near-tied 8th expert flips under ~1e-3 of input noise (seen in tensor
//! dumps), so logprobs move by tenths. The measure of what is achievable is
//! llama.cpp against itself: its own CPU backend (`-ngl 0`, top-20 stored in
//! the fixture as `ggml_cpu_top`) differs from the GPU oracle on these
//! prompts by up to 0.61 in a head logprob and 0.32 in the mean (see
//! `distance`), and picks a different argmax on `p10000_prose` (a 0.02
//! near-tie). The limits below allow somewhat more than that, which still
//! fails every deliberate bug tried (swapped controller gain/forget,
//! reversed dynamic conv lags, reversed relative-bias distances, sink sign,
//! GQA mapping: head errors of 2-19). They hardly see a rotated q/k/v
//! message column (0.2-0.5, passes) or a loop bank with one block too many
//! (up to 1.2, fails one prompt of three): those rest on reading the two
//! reference implementations, which agree.

use std::sync::OnceLock;

use decodrs_model::inkling::InklingModel;
use serde_json::Value;

/// Largest |logprob difference| allowed per top-20 token of the reference
/// whose reference logprob is above `TAIL` (the confident head).
const HEAD_TOL: f64 = 0.8;
/// Mean |difference| over the top-20 tokens with a reference logprob above `DEEP`.
const MEAN_TOL: f64 = 0.6;
/// Reference logprobs below this are "tail": checked only by the mean.
const TAIL: f64 = -6.0;
/// Below this (probability < 5e-5) the reference's own backends disagree by
/// whole units (1.4 mean on `p10000_chat`); not compared.
const DEEP: f64 = -10.0;
/// A greedy step (or an argmax) may differ only at a near-tie: the
/// reference's own top-2 gap there is below `TIE`, and our logprobs of the
/// two tokens differ by less than `HEAD_TOL`.
const TIE: f64 = 0.5;
/// At most this fraction of the greedy steps may differ (near-ties or not).
const MAX_TIE_FRACTION: f64 = 0.05;

fn model() -> Option<&'static InklingModel> {
    static M: OnceLock<Option<InklingModel>> = OnceLock::new();
    M.get_or_init(|| {
        let Some(p) = std::env::var_os("DECODRS_INKLING_MODEL") else {
            eprintln!("DECODRS_INKLING_MODEL not set; skipping");
            return None;
        };
        Some(InklingModel::load(p).expect("load DECODRS_INKLING_MODEL"))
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

/// `(head max |d|, mean |d|)` of logprobs `lp` against a top-20 list.
fn distance(lp: &[f64], top: &[(u32, f64)]) -> (f64, f64) {
    let d: Vec<(f64, f64)> = top.iter().map(|&(id, r)| (r, (lp[id as usize] - r).abs())).collect();
    let head_max = d.iter().filter(|(r, _)| *r > TAIL).map(|&(_, x)| x).fold(0.0, f64::max);
    let kept: Vec<f64> = d.iter().filter(|(r, _)| *r > DEEP).map(|&(_, x)| x).collect();
    (head_max, kept.iter().sum::<f64>() / kept.len() as f64)
}

/// Compare our next-token distribution with the reference top-20 (and
/// report the distance to llama.cpp's CPU backend, when the fixture has it).
fn check_top(name: &str, logits: &[f32], top: &[(u32, f64)], cpu: Option<Vec<(u32, f64)>>) {
    let lp = log_softmax(logits);
    let (head_max, mean) = distance(&lp, top);
    let mine = argmax(logits);
    eprintln!(
        "{name}: top1 ref {} ({:.4}) mine {} ({:.4}), head max |d| {head_max:.4}, mean |d| {mean:.4}",
        top[0].0, top[0].1, mine, lp[mine as usize]
    );
    if let Some(cpu) = cpu {
        let (h, m) = distance(&lp, &cpu);
        eprintln!("{name}: against llama.cpp CPU backend: head max |d| {h:.4}, mean |d| {m:.4}");
    }
    let near_tie = top.len() > 1 && top[0].1 - top[1].1 < TIE;
    assert!(mine == top[0].0 || near_tie, "{name}: argmax {mine} != reference {}", top[0].0);
    assert!(head_max <= HEAD_TOL, "{name}: head |d| {head_max} > {HEAD_TOL}");
    assert!(mean <= MEAN_TOL, "{name}: mean |d| {mean} > {MEAN_TOL}");
}

fn top_of(v: &Value) -> Vec<(u32, f64)> {
    v.as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap())).collect()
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
    let cpu = (!c["ggml_cpu_top"].is_null()).then(|| top_of(&c["ggml_cpu_top"]));
    check_top(name, &logits, &top_of(&c["top"]), cpu);
}

/// Gate (c) for one fixture, over all of the reference's greedy tokens:
/// feed the reference's continuation token by token (teacher forcing) and
/// require our argmax to equal the reference's token at every step, except
/// at near-ties: the reference's own top-2 gap at that step is below `TIE`
/// and our logprobs of the two tokens differ by less than `TIE`. The first
/// such step is where a free-running greedy decode would part ways.
fn gate_c(name: &str) {
    let Some(m) = model() else { return };
    let c = case("greedy", name);
    let toks = ids(&c["tokens"]);
    let want = ids(&c["gen"]);
    let top2 = c["top2"].as_array().unwrap();
    let mut st = m.new_state();
    let t0 = std::time::Instant::now();
    let mut logits = m.eval(&mut st, &toks);
    let mut ties = Vec::new();
    for (i, &w) in want.iter().enumerate() {
        let got = argmax(&logits);
        if got != w {
            let lp = log_softmax(&logits);
            let r: Vec<f64> = top2[i].as_array().unwrap().iter().map(|p| p[1].as_f64().unwrap()).collect();
            let (ref_gap, our_gap) = (r[0] - r[1], lp[got as usize] - lp[w as usize]);
            eprintln!("{name}: step {i}: mine {got}, ref {w}; reference top-2 gap {ref_gap:.4}, our gap {our_gap:.4}");
            assert!(ref_gap < TIE && our_gap < HEAD_TOL, "{name}: step {i} differs without a near-tie");
            ties.push(i);
        }
        if i + 1 < want.len() {
            logits = m.eval(&mut st, &[w]);
        }
    }
    assert!(
        ties.len() as f64 <= MAX_TIE_FRACTION * want.len() as f64,
        "{name}: {} of {} steps differ",
        ties.len(),
        want.len()
    );
    eprintln!(
        "{name}: {} greedy steps, {} differ (all near-ties, first at {:?}), {:.0} s",
        want.len(),
        ties.len(),
        ties.first(),
        t0.elapsed().as_secs_f64()
    );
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
