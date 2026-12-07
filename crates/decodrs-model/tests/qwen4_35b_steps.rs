//! Measurement, not a gate: the device's top-5 logprobs at chosen greedy
//! steps of a Qwen4-35B-A3B fixture, teacher-forced on the CUDA oracle's
//! tokens (prompt prefilled in one chunk, then one row per pass, as the
//! greedy gate does), beside llama.cpp's own evaluations of the same step.
//!
//! ```text
//! DECODRS_REQUIRE_GPU=1 DECODRS_QWEN4_35B_MODEL=... DECODRS_Q4_STEPS=10,83,298 [DECODRS_Q4_STEPS_FIXTURE=p100_prose] \
//!     cargo test --release -p decodrs-model --test qwen4_35b_steps -- --ignored --nocapture
//! ```

mod common;
#[path = "common/qwen4.rs"]
mod q4;

use std::sync::Arc;

use common::mixed::Mixed;
use common::q4_driver::Driver;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Qwen4Batch};
use decodrs_model::qwen4::Qwen4Model;
use q4::{case, case_opt, ids, top_of};

fn show(t: &[(u32, f64)]) -> String {
    t.iter().take(5).map(|(i, x)| format!("{i} {x:.3}")).collect::<Vec<_>>().join(", ")
}

#[test]
#[ignore]
fn device_top5_at_steps() {
    let Some(p) = std::env::var_os("DECODRS_QWEN4_35B_MODEL") else { return };
    let m = Arc::new(Qwen4Model::load(p).expect("load"));
    let name = std::env::var("DECODRS_Q4_STEPS_FIXTURE").unwrap_or_else(|_| "p100_prose".into());
    let steps: Vec<usize> = std::env::var("DECODRS_Q4_STEPS").expect("DECODRS_Q4_STEPS=a,b,c").split(',').map(|s| s.parse().unwrap()).collect();
    let c = case("a3b_greedy_300", &name);
    let (prompt, gen) = (ids(&c["prompt_ids"]), ids(&c["gen"]));
    let opts = Q4BatchOptions { n_ctx: 4096, page_rows: 128, max_rows: 256, max_seq_rows: 256, max_seqs: 4, split: Some(usize::MAX), budget_bytes: 512 << 20, keep_free: 0, kv_q4: false };
    let be = Mixed::new(decodrs_gpu::nv::NvBackend::try_new().expect("NVIDIA backend"));
    let mut d = Driver::new(Qwen4Batch::new(be, m, &opts).unwrap());
    let mut s = d.open(1);
    for chunk in prompt.chunks(256) {
        d.pass(&mut [(&mut s, chunk)]);
    }
    for step in 0..=*steps.iter().max().unwrap() {
        if steps.contains(&step) {
            let lp = q4::log_softmax(&d.out[&(1, s.pos)]);
            let mut v: Vec<(u32, f64)> = lp.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!("{name} step {step}: device top-5:              {}", show(&v));
            eprintln!("{name} step {step}: CUDA oracle top-2:         {}", show(&top_of(&c["top2"][step])));
            for (kind, label, key) in [("a3b_ggml_cpu_greedy_forced_top5", "llama.cpp CPU one token/step:", None), ("a3b_ggml_cpu_greedy_one_batch", "llama.cpp CPU one batch:     ", Some(step.to_string()))] {
                let t = case_opt(kind, &name).map(|c| match &key {
                    Some(k) => &c["steps"][k.as_str()],
                    None => &c["top5"][step],
                });
                if let Some(t) = t.filter(|t| !t.is_null()) {
                    let t = top_of(t);
                    eprintln!("{name} step {step}: {label} {}", show(&t));
                    eprintln!("{name} step {step}:   ours on those tokens:      {}", t.iter().map(|(i, _)| format!("{i} {:.3}", lp[*i as usize])).collect::<Vec<_>>().join(", "));
                }
            }
        }
        d.pass(&mut [(&mut s, &[gen[step]][..])]);
    }
}
