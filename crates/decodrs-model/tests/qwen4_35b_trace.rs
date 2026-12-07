//! Where does the Qwen4-35B-A3B device pass leave the CPU definition?
//! (The device misses greedy p100_prose step 3 at an oracle gap of 0.93,
//! which the CPU reference does not.) Two diagnostics on the real file:
//!
//! * `decode_rows_equal_chunk_rows`: a position evaluated as a one-row decode
//!   pass must give bit-identical logits to the same position evaluated as
//!   the last row of a prompt chunk (the row-independence rule): the CPU
//!   backend by default (the pass logic), the device with
//!   `DECODRS_Q4_BACKEND=nv` (the kernels' one-row variants).
//! * `device_trace_vs_cpu`: the prompt plus 3 teacher-forced decode steps on
//!   the device, on the device with the mixers as their CPU definition
//!   (`mix_q` of the `Mixed` backend: exact f32 projections) and on the CPU
//!   backend (exact f32 products), with the per-block trace of each; prints
//!   the relative rms difference of every traced tensor against the CPU run,
//!   the first one beyond `TRACE_LIMIT`, and each pass's top logprobs beside
//!   the oracle's top-2.
//!
//! ```text
//! DECODRS_REQUIRE_GPU=1 DECODRS_Q4_BACKEND=nv DECODRS_QWEN4_35B_MODEL=... \
//!     cargo test --release -p decodrs-model --test qwen4_35b_trace -- --nocapture --test-threads=1
//! ```
//! The CPU half copies the 18 GB of device weights into host memory.

mod common;
#[path = "common/qwen4.rs"]
mod q4;

use std::sync::{Arc, Mutex};

use common::mixed::Mixed;
use common::q4_driver::Driver;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Qwen4Batch};
use decodrs_model::qwen4::Qwen4Model;
use q4::{case, ids};

/// Relative rms difference a traced tensor may show before it is reported as
/// the first departure: the int8-activation class of a quantized product is
/// a few percent.
const TRACE_LIMIT: f64 = 0.05;
const FIXTURE: (&str, &str) = ("a3b_greedy_300", "p100_prose");
const STEPS: usize = 3;

fn model() -> Option<Arc<Qwen4Model>> {
    let p = std::env::var_os("DECODRS_QWEN4_35B_MODEL")?;
    Some(Arc::new(Qwen4Model::load(p).expect("load")))
}

fn opts() -> Q4BatchOptions {
    Q4BatchOptions { n_ctx: 1024, page_rows: 128, max_rows: 256, max_seq_rows: 256, max_seqs: 4, split: Some(usize::MAX), budget_bytes: 512 << 20, keep_free: 0, kv_q4: false }
}

fn device(m: &Arc<Qwen4Model>) -> Driver<Mixed<decodrs_gpu::nv::NvBackend>> {
    let be = Mixed::new(decodrs_gpu::nv::NvBackend::try_new().expect("NVIDIA backend"));
    Driver::new(Qwen4Batch::new(be, m.clone(), &opts()).unwrap())
}

/// The prompt and the oracle's first `STEPS` tokens.
fn tokens() -> (Vec<u32>, Vec<u32>) {
    let c = case(FIXTURE.0, FIXTURE.1);
    (ids(&c["prompt_ids"]), ids(&c["gen"])[..STEPS].to_vec())
}

#[test]
fn decode_rows_equal_chunk_rows() {
    let Some(m) = model() else { return };
    // the pass logic alone on the CPU backend, the kernels with DECODRS_Q4_BACKEND=nv
    if std::env::var("DECODRS_Q4_BACKEND").is_ok_and(|b| b == "nv") {
        decode_vs_chunk(device(&m));
    } else {
        decode_vs_chunk(Driver::new(Qwen4Batch::new(decodrs_gpu::cpu::CpuBackend::new(), m.clone(), &opts()).unwrap()));
    }
}

fn decode_vs_chunk<B: Qwen4Ops>(mut d: Driver<B>) {
    let (prompt, gen) = tokens();
    // prompt as one chunk, then one row per pass
    let mut s = d.open(1);
    d.pass(&mut [(&mut s, &prompt[..])]);
    for &t in &gen {
        d.pass(&mut [(&mut s, &[t][..])]);
    }
    // the same positions as the last row of a chunk
    for k in 1..=STEPS {
        let all: Vec<u32> = prompt.iter().chain(&gen[..k]).copied().collect();
        let mut c = d.open(10 + k as u32);
        d.pass(&mut [(&mut c, &all[..])]);
        let (a, b) = (&d.out[&(1, all.len())], &d.out[&(10 + k as u32, all.len())]);
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        eprintln!("position {}: decode row vs chunk row: {} (max |d| {worst:.3e})", all.len(), if same { "bit-identical" } else { "DIFFER" });
        assert!(same, "position {}: a one-row pass differs from the chunk's last row", all.len());
        d.close(c);
    }
}

/// `(pass, block, name) -> data` of one run.
type Trace = Arc<Mutex<Vec<(usize, usize, &'static str, Vec<f32>)>>>;

fn traced<B: Qwen4Ops>(mut d: Driver<B>, prompt: &[u32], gen: &[u32]) -> (Trace, Vec<Vec<f32>>) {
    let trace: Trace = Arc::new(Mutex::new(Vec::new()));
    let pass = Arc::new(Mutex::new(0usize));
    let (t, p) = (trace.clone(), pass.clone());
    d.b.set_trace(Some(Box::new(move |il, name, data: &[f32]| t.lock().unwrap().push((*p.lock().unwrap(), il, name, data.to_vec())))));
    let mut s = d.open(1);
    let mut logits = Vec::new();
    d.pass(&mut [(&mut s, prompt)]);
    logits.push(d.out[&(1, s.pos)].clone());
    for (i, &t) in gen.iter().enumerate() {
        *pass.lock().unwrap() = i + 1;
        d.pass(&mut [(&mut s, &[t][..])]);
        logits.push(d.out[&(1, s.pos)].clone());
    }
    (trace, logits)
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += ((x - y) as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

/// The top `k` `(token, logprob)` of a logits row.
fn top(l: &[f32], k: usize) -> Vec<(u32, f64)> {
    let lp = q4::log_softmax(l);
    let mut v: Vec<(u32, f64)> = lp.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(k);
    v
}

fn show(t: &[(u32, f64)]) -> String {
    t.iter().map(|(i, x)| format!("{i} {x:.3}")).collect::<Vec<_>>().join(", ")
}

/// Device (every op), device with the mixers as their CPU definition
/// (`mix_q`: exact f32 projections) and the CPU backend, on the same rows:
/// per traced tensor the relative rms of both device runs against the CPU
/// one, and per pass each run's top logprobs beside the oracle's top-2.
#[test]
fn device_trace_vs_cpu() {
    let Some(m) = model() else { return };
    let (prompt, gen) = tokens();
    let (dev_t, dev_l) = traced(device(&m), &prompt, &gen);
    let (mix_t, mix_l) = {
        let mut be = Mixed::new(decodrs_gpu::nv::NvBackend::try_new().expect("NVIDIA backend"));
        be.set_forced(&["mix_q"]);
        traced(Driver::new(Qwen4Batch::new(be, m.clone(), &opts()).unwrap()), &prompt, &gen)
    };
    let cpu = Driver::new(Qwen4Batch::new(decodrs_gpu::cpu::CpuBackend::new(), m.clone(), &opts()).unwrap());
    let (cpu_t, cpu_l) = traced(cpu, &prompt, &gen);
    let (dev_t, mix_t, cpu_t) = (dev_t.lock().unwrap(), mix_t.lock().unwrap(), cpu_t.lock().unwrap());
    assert_eq!(dev_t.len(), cpu_t.len());
    assert_eq!(mix_t.len(), cpu_t.len());
    let mut first = None;
    for (((p, il, name, a), (_, _, _, q)), (_, _, _, b)) in dev_t.iter().zip(mix_t.iter()).zip(cpu_t.iter()) {
        let (r, rq) = (rel(a, b), rel(q, b));
        eprintln!("pass {p} block {il:2} {name:14} rel rms device {r:.3e}, device + f32 mixers {rq:.3e}");
        if r > TRACE_LIMIT && first.is_none() {
            first = Some((*p, *il, *name, r));
        }
    }
    let oracle = &case(FIXTURE.0, FIXTURE.1)["top2"];
    for (i, ((a, q), b)) in dev_l.iter().zip(&mix_l).zip(&cpu_l).enumerate() {
        eprintln!("logits after pass {i}: rel rms device {:.3e}, device + f32 mixers {:.3e}; argmax device {} f32 mixers {} cpu {}", rel(a, b), rel(q, b), q4::argmax(a), q4::argmax(q), q4::argmax(b));
        eprintln!("  oracle top-2:      {}", show(&q4::top_of(&oracle[i])));
        eprintln!("  cpu definition:    {}", show(&top(b, 5)));
        eprintln!("  device:            {}", show(&top(a, 5)));
        eprintln!("  device f32 mixers: {}", show(&top(q, 5)));
    }
    eprintln!("first traced tensor beyond {TRACE_LIMIT}: {first:?}");
}
