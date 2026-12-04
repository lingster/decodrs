//! Gates (b) and (c) of the qwen4exp port: the CPU reference against the
//! reference llama-server (upstream llama.cpp on GPU, `-ngl 99 -fa on`, the
//! oracle the reference agent ran) on the fixture prompts in
//! `fixtures/qwen4exp/` (copied from `/data/cache/bonsai/qwen38-ref/fixtures`,
//! made by its `tools/fx_completions.py`). Skipped unless
//! `DECODRS_QWEN4_MODEL` points at the general build's first shard.
//!
//! ```text
//! DECODRS_QWEN4_MODEL=/path/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf \
//!     cargo test --release -p decodrs-model --test qwen4_reference -- --nocapture --test-threads=1
//! ```
//!
//! The K/V rows and the indexer keys are rounded to f16 as they are cached,
//! as the reference stores them (its default cache type, and what the device
//! version will store): on repeated text the indexer's selection is close to
//! ties and the f32 cache moves tail logprobs by up to 1.4 (p3000_repeat).
//! `DECODRS_QWEN4_F32_CACHE=1` runs the f32 specification instead.
//!
//! Tolerances (`common/qwen4.rs`) are set from the reference's own noise:
//! llama.cpp's CPU backend against its GPU oracle on these prompts
//! (`fixtures/qwen4exp/ggml_cpu_next_token_top20.json`) differs by up to 0.70
//! in a head logprob and 0.46 in the mean; see
//! `docs/qwen4exp-architecture.md`, section 11.

// not in common/mod.rs: other crates' tests include that module by path
#[path = "common/qwen4.rs"]
mod q4;

use q4::{argmax, case, check_top, ids, log_softmax, tie, tolerances, top_of, MAX_TIE_SHARE};
use decodrs_model::qwen4::Qwen4Model;

/// Gate (b) for one fixture: the next-token distribution after the prompt.
fn gate_b(m: Option<&Qwen4Model>, kind: &str, name: &str) {
    let Some(m) = m else { return };
    let c = case(kind, name);
    let toks = ids(&c["prompt_ids"]);
    let mut st = m.new_state();
    // caches rounded to f16 as the reference stores them; DECODRS_QWEN4_F32_CACHE=1 for the f32 specification
    st.f16_cache = std::env::var_os("DECODRS_QWEN4_F32_CACHE").is_none();
    let t0 = std::time::Instant::now();
    // the indexer's selection margin at the budget edge (blocks x query positions past 2,050)
    let (mut n_sel, mut n_tie, mut min_gap) = (0usize, 0usize, f32::INFINITY);
    let mut cb = |it: decodrs_model::inkling::TraceItem<'_>| {
        if it.name == "qsa_edge" {
            for e in it.data.chunks_exact(2).filter(|e| e[0] != 0.0 || e[1] != 0.0) {
                n_sel += 1;
                n_tie += (e[0] == e[1]) as usize;
                min_gap = min_gap.min(e[1] - e[0]); // last included - best excluded
            }
        }
    };
    let logits = m.eval_traced(&mut st, &toks, Some(&mut cb));
    eprintln!("{name}: {} prompt tokens in {:.1} s", toks.len(), t0.elapsed().as_secs_f64());
    if n_sel > 0 {
        eprintln!("{name}: indexer selected on {n_sel} (block, position) pairs; exact ties at the edge {n_tie}; smallest edge gap {min_gap:.3e}");
    }
    let cpu_kind = kind.replace("next_token_top20", "ggml_cpu_next_token_top20");
    let cpu = Some(top_of(&case(&cpu_kind, name)["top20"]));
    check_top(name, &logits, &top_of(&c["top20"]), cpu, tolerances(kind));
}

/// Gate (c) for one fixture, over all of the reference's greedy tokens:
/// teacher-forced on the reference's continuation, our argmax must equal the
/// reference's token at every step except at near-ties (the reference's
/// own top-2 gap below `TIE` and our gap between the two below the head tolerance).
fn gate_c(m: Option<&Qwen4Model>, kind: &str, name: &str) {
    let Some(m) = m else { return };
    let c = case(kind, name);
    let toks = ids(&c["prompt_ids"]);
    let want = ids(&c["gen"]);
    let top2 = c["top2"].as_array().unwrap();
    let mut st = m.new_state();
    // caches rounded to f16 as the reference stores them; DECODRS_QWEN4_F32_CACHE=1 for the f32 specification
    st.f16_cache = std::env::var_os("DECODRS_QWEN4_F32_CACHE").is_none();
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
            assert!(ref_gap < tie(kind) && our_gap < tolerances(kind).0, "{name}: step {i} differs without a near-tie");
            ties.push(i);
        }
        if i + 1 < want.len() {
            logits = m.eval(&mut st, &[w]);
        }
    }
    let gap = |s: &serde_json::Value| s[0][1].as_f64().unwrap() - s[1][1].as_f64().unwrap();
    let n_near = top2.iter().take(want.len()).filter(|s| gap(s) < tie(kind)).count();
    assert!(
        ties.len() as f64 <= (MAX_TIE_SHARE * n_near as f64).max(1.0),
        "{name}: {} of {} steps differ ({n_near} near-ties in the oracle)",
        ties.len(),
        want.len()
    );
    eprintln!(
        "{name}: {} greedy steps, {} differ (of {n_near} oracle near-ties; first at {:?}), {:.0} s",
        want.len(),
        ties.len(),
        ties.first(),
        t0.elapsed().as_secs_f64()
    );
}

use q4::{coder_model, model};

// ---- gate (b): next-token top-20 ----

#[test]
fn next_p1_one_token() {
    gate_b(model(), "next_token_top20", "p1_one_token");
}

#[test]
fn next_p10_english() {
    gate_b(model(), "next_token_top20", "p10_english");
}

#[test]
fn next_p100_prose() {
    gate_b(model(), "next_token_top20", "p100_prose");
}

#[test]
fn next_p100_code() {
    gate_b(model(), "next_token_top20", "p100_code");
}

#[test]
fn next_p700_prose() {
    gate_b(model(), "next_token_top20", "p700_prose");
}

#[test]
fn next_p700_chat() {
    gate_b(model(), "next_token_top20", "p700_chat");
}

#[test]
fn next_p700_repeat() {
    gate_b(model(), "next_token_top20", "p700_repeat");
}

#[test]
fn next_p1500_code() {
    gate_b(model(), "next_token_top20", "p1500_code");
}

/// Past 2,048 keys: the indexer selects 512 of up to 750 pools.
#[test]
fn next_p3000_prose() {
    gate_b(model(), "next_token_top20", "p3000_prose");
}

#[test]
fn next_p3000_code() {
    gate_b(model(), "next_token_top20", "p3000_code");
}

#[test]
fn next_p3000_repeat() {
    gate_b(model(), "next_token_top20", "p3000_repeat");
}

#[test]
#[ignore = "about 10 minutes on CPU; run with --ignored"]
fn next_p5000_prose() {
    gate_b(model(), "next_token_top20", "p5000_prose");
}

#[test]
#[ignore = "about 25 minutes on CPU; run with --ignored"]
fn next_p10000_prose() {
    gate_b(model(), "next_token_top20", "p10000_prose");
}

// ---- gate (c): 300-token greedy continuations ----

#[test]
fn greedy_p10_english() {
    gate_c(model(), "greedy_300", "p10_english");
}

#[test]
fn greedy_p100_code() {
    gate_c(model(), "greedy_300", "p100_code");
}

#[test]
fn greedy_p700_chat() {
    gate_c(model(), "greedy_300", "p700_chat");
}

/// Prompt and continuation past 2,048 keys (indexer selection on every step).
#[test]
fn greedy_p3000_chat() {
    gate_c(model(), "greedy_300", "p3000_chat");
}

// ---- the coder build (256 experts, i-quant experts), its own fixtures ----

#[test]
fn coder_next_p100_code() {
    gate_b(coder_model(), "coder_next_token_top20", "p100_code");
}

#[test]
fn coder_next_p700_chat() {
    gate_b(coder_model(), "coder_next_token_top20", "p700_chat");
}

#[test]
fn coder_next_p3000_prose() {
    gate_b(coder_model(), "coder_next_token_top20", "p3000_prose");
}

#[test]
fn coder_greedy_p100_code() {
    gate_c(coder_model(), "coder_greedy_300", "p100_code");
}
