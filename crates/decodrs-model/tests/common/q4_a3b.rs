#![allow(dead_code)]
//! The Qwen4-35B-A3B gates' measured-noise rules (owner's decision,
//! 2026-12-04; evidence and the per-prompt limits: docs/qwen4-35b-accuracy.md).
//! llama.cpp disagrees with itself on this model by 0.3-1.0 logprob between
//! its backends and between batchings of the same tokens, so its CUDA fixture
//! is one sample of a spread:
//!
//! 1. next-token: a prompt passes if `head <= max(A3B_HEAD_TOL, F x ref_head)`
//!    and `mean <= max(A3B_MEAN_TOL, F x ref_mean)`, `F` = [`A3B_REF_FACTOR`],
//!    `ref_*` = llama.cpp's own CPU backend against its CUDA fixture on the
//!    same prompt (fixtures/qwen4_35b/ggml_cpu_next_token_top20.json).
//! 2. greedy: a differing step is accepted at a near-tie (the rule of every
//!    model), or if our token is llama.cpp's argmax at that step under one of
//!    its evaluations of the same teacher-forced tokens: the CPU backend one
//!    token per step (ggml_cpu_greedy_forced_top5.json) or with the position
//!    as the last row of one batch (ggml_cpu_greedy_one_batch.json).
//!
//! These rules apply to the `a3b_` fixtures only.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::q4::{case, case_opt, top_of, A3B_HEAD_TOL, A3B_MEAN_TOL, DEEP, TAIL};

/// How far beyond the reference's own CPU-vs-CUDA difference on a prompt we
/// may be (rule 1; docs/qwen4-35b-accuracy.md, "Adopted rules").
pub const A3B_REF_FACTOR: f64 = 1.5;

/// llama.cpp's CPU backend against its CUDA fixture on `name`: `(head, mean)`
/// as [`crate::q4::distance`], over the tokens both top-20 lists hold.
pub fn reference_spread(name: &str) -> Option<(f64, f64)> {
    let cpu: HashMap<u32, f64> = top_of(&case_opt("a3b_ggml_cpu_next_token_top20", name)?["top20"]).into_iter().collect();
    let d: Vec<(f64, f64)> = top_of(&case("a3b_next_token_top20", name)["top20"]).iter().filter_map(|&(id, r)| cpu.get(&id).map(|c| (r, (c - r).abs()))).collect();
    let head = d.iter().filter(|(r, _)| *r > TAIL).map(|&(_, x)| x).fold(0.0, f64::max);
    let kept: Vec<f64> = d.iter().filter(|(r, _)| *r > DEEP).map(|&(_, x)| x).collect();
    Some((head, if kept.is_empty() { 0.0 } else { kept.iter().sum::<f64>() / kept.len() as f64 }))
}

/// Rule 1: the `(head, mean)` limits of `name`, printed beside ours and the
/// reference's own figures with the branch of the rule that applies.
pub fn limits(name: &str, head: f64, mean: f64) -> (f64, f64) {
    let (rh, rm) = reference_spread(name).unwrap_or((0.0, 0.0));
    let lim = (A3B_HEAD_TOL.max(A3B_REF_FACTOR * rh), A3B_MEAN_TOL.max(A3B_REF_FACTOR * rm));
    let branch = |x: f64, fixed: f64, lim: f64| match (x <= fixed, x <= lim) {
        (true, _) => "fixed limit",
        (false, true) => "reference spread",
        (false, false) => "FAILS",
    };
    eprintln!(
        "{name}: rule 1: head ours {head:.4}, reference's own {rh:.4}, limit {:.4} ({}); mean ours {mean:.4}, reference's own {rm:.4}, limit {:.4} ({})",
        lim.0,
        branch(head, A3B_HEAD_TOL, lim.0),
        lim.1,
        branch(mean, A3B_MEAN_TOL, lim.1)
    );
    lim
}

/// A greedy step where our token is not the CUDA oracle's.
pub struct Diff {
    pub step: usize,
    pub got: u32,
    pub want: u32,
    pub ref_gap: f64,
    pub our_gap: f64,
    pub near_tie: bool,
}

/// Steps no branch of rule 2 accepts, over the whole test: `greedy_all`
/// fails on them after every fixture has been reported.
pub static UNACCEPTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn top5(kind: &str, name: &str, step: usize) -> Option<Vec<(u32, f64)>> {
    let c = case_opt(kind, name)?;
    let v = if kind.ends_with("one_batch") { &c["steps"][step.to_string().as_str()] } else { &c["top5"][step] };
    (!v.is_null()).then(|| top_of(v))
}

fn show(t: &Option<Vec<(u32, f64)>>) -> String {
    t.as_ref().map_or("not measured".into(), |t| t.iter().take(3).map(|(i, x)| format!("{i} {x:.3}")).collect::<Vec<_>>().join(", "))
}

/// Rule 2 over one fixture's differing steps: the summary line, every
/// unaccepted step with its numbers, and (`DECODRS_Q4_GREEDY_NEED=file`) the
/// steps whose one-batch evaluation decides, as `fixture step` lines.
pub fn report(name: &str, n_steps: usize, diffs: &[Diff]) {
    let (mut near, mut inc, mut one, mut bad) = (0, 0, 0, Vec::new());
    let mut need = String::new();
    for d in diffs {
        let cpu_inc = top5("a3b_ggml_cpu_greedy_forced_top5", name, d.step);
        let cpu_one = top5("a3b_ggml_cpu_greedy_one_batch", name, d.step);
        let is = |t: &Option<Vec<(u32, f64)>>| t.as_ref().is_some_and(|t| t[0].0 == d.got);
        if d.near_tie {
            near += 1;
        } else if is(&cpu_inc) {
            inc += 1;
        } else {
            need += &format!("{name} {}\n", d.step);
            if is(&cpu_one) {
                one += 1;
            } else {
                bad.push(format!(
                    "{name}: step {}: ours {} (our gap over the oracle's token {:.4}); CUDA {} with top-2 gap {:.4}; llama.cpp CPU one token per step: {}; one batch: {}",
                    d.step,
                    d.got,
                    d.our_gap,
                    d.want,
                    d.ref_gap,
                    show(&cpu_inc),
                    show(&cpu_one)
                ));
            }
        }
    }
    eprintln!("{name}: rule 2: {n_steps} steps, {} differ: {near} at a near-tie, {inc} with llama.cpp's CPU backend one token per step, {one} with its one-batch evaluation, {} unaccepted", diffs.len(), bad.len());
    bad.iter().for_each(|b| eprintln!("UNACCEPTED {b}"));
    if let Ok(path) = std::env::var("DECODRS_Q4_GREEDY_NEED") {
        use std::io::Write;
        std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(need.as_bytes())).expect("DECODRS_Q4_GREEDY_NEED");
    }
    UNACCEPTED.lock().unwrap().extend(bad);
}
