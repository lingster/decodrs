//! The `qwen3` CPU reference (`Qwen3Model`, plain f32) against the reference
//! llama-server's top-20 and greedy continuations (`common/qwen3_fx.rs` for
//! the fixtures and the tolerances). Skipped unless `DECODRS_QWEN3_MODEL`
//! points at `qwen3-0.6b-bf16.gguf`.
//!
//! ```text
//! DECODRS_QWEN3_MODEL=/data/cache/bonsai/qwen3-06b/qwen3-0.6b-bf16.gguf \
//!     cargo test --release -p decodrs-model --test qwen3_reference -- --nocapture
//! ```

mod common;
#[path = "common/q3_driver.rs"]
#[allow(dead_code)]
mod q3_driver;
#[path = "common/qwen3_fx.rs"]
mod qwen3_fx;

use std::sync::OnceLock;

use qwen3_fx::*;
use decodrs_model::qwen3::Qwen3Model;

fn model() -> Option<&'static Qwen3Model> {
    static M: OnceLock<Option<Qwen3Model>> = OnceLock::new();
    M.get_or_init(|| model_path("DECODRS_QWEN3_MODEL").map(|p| Qwen3Model::load(p).expect("load DECODRS_QWEN3_MODEL"))).as_ref()
}

fn next(name: &str) {
    let Some(m) = model() else { return };
    let (toks, top) = case(name);
    let mut st = m.new_state();
    let t0 = std::time::Instant::now();
    let logits = m.eval(&mut st, &toks);
    eprintln!("{name}: {} tokens in {:.1} s", toks.len(), t0.elapsed().as_secs_f64());
    check_top(name, &logits, &top, 1.0);
}

#[test]
fn next_p1_one_token() {
    next("p1_one_token");
}

#[test]
fn next_p10_english() {
    next("p10_english");
}

#[test]
fn next_p100_prose() {
    next("p100_prose");
}

#[test]
fn next_p100_code() {
    next("p100_code");
}

#[test]
fn next_p700_prose() {
    next("p700_prose");
}

#[test]
fn next_p700_chat() {
    next("p700_chat");
}

#[test]
fn next_p1500_prose() {
    next("p1500_prose");
}

#[test]
fn next_p1500_code() {
    next("p1500_code");
}

/// Teacher-forced greedy over the first 100 reference tokens of two cases
/// (the CPU reference costs ~0.1 s a token).
#[test]
fn greedy_teacher_forced() {
    let Some(m) = model() else { return };
    for name in ["p10_english", "p100_code"] {
        let c = &greedy()["cases"][name];
        let (toks, want) = (ids(&c["prompt_ids"]), ids(&c["gen"]));
        let top2 = c["top2"].as_array().unwrap();
        let mut st = m.new_state();
        let mut logits = m.eval(&mut st, &toks);
        let mut ties = 0;
        for (i, &w) in want.iter().take(100).enumerate() {
            ties += check_step(name, i, &logits, w, &top2[i], 1.0) as usize;
            logits = m.eval(&mut st, &[w]);
        }
        eprintln!("{name}: 100 greedy steps, {ties} near-tie differences");
        assert!(ties <= 5);
    }
}
