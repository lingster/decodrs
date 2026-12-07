//! The real-file gates of the many-sequence `qwen4exp` pass
//! (`qwen4::batch`), on the backend `DECODRS_Q4_BACKEND` selects (`cpu`,
//! default; `nv`; `nv2`, the two-card backend the model needs), against the
//! reference llama-server fixtures (`fixtures/qwen4exp/`). Skipped unless
//! `DECODRS_QWEN4_MODEL` (general build, first shard) is set;
//! `DECODRS_QWEN4_CODER_MODEL` adds the coder's. One model per binary:
//!
//! ```text
//! DECODRS_QWEN4_MODEL=... DECODRS_Q4_BACKEND=nv2 \
//!     cargo test --release -p decodrs-model --test qwen4_batch_real -- --nocapture --test-threads=1
//! ```
//!
//! Tolerances (`common/qwen4.rs`) are the CPU reference's, set from the
//! reference's own noise: llama.cpp's CPU backend against its GPU oracle on
//! these prompts differs by up to 0.70 in a head logprob and 0.46 in the
//! mean (general head 0.8 / mean 0.5); the device rounds activations to
//! int8 in front of every quantized product, as llama.cpp's GPU and CPU
//! backends do (q8_1 / q8_K), so it sits in that band, not at rounding
//! level from the f32 reference. Greedy: teacher-forced on the oracle's 300
//! tokens, a step may differ only at an oracle near-tie (`common/qwen4.rs`).
//! On a device every op it lacks (or `DECODRS_Q4_CPU_OPS` names) runs as
//! its CPU definition (`common::mixed`; a small pool then:
//! `DECODRS_Q4_BUDGET_MIB`, per part). The CPU backend (a plain f64 oracle: slow, 35 GB of host copies) runs
//! only the prompts of at most 16 tokens.

mod common;
#[path = "common/qwen4.rs"]
mod q4;
#[path = "common/q4_a3b.rs"]
mod q4_a3b;
#[path = "common/q4_fingerprints.rs"]
mod q4_fingerprints;
#[path = "common/q4_gates.rs"]
mod gates;

use std::sync::{Arc, Mutex};

use common::mixed::Mixed;
use common::q4_driver::Driver;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Qwen4Batch};
use decodrs_model::qwen4::Qwen4Model;
use gates::{gate_b, greedy_all, teacher_forced};
use q4::{case, ids};

fn backend() -> String {
    std::env::var("DECODRS_Q4_BACKEND").unwrap_or_default()
}

fn on_cpu() -> bool {
    !matches!(backend().as_str(), "nv" | "nv2")
}

/// The 35B-A3B runs as one replica on one card (`nv`): one part, 128-position pages.
fn options(env: &str) -> Q4BatchOptions {
    let one_card = env == A3B;
    if on_cpu() {
        Q4BatchOptions { n_ctx: 1024, page_rows: 256, max_rows: 64, max_seq_rows: 64, max_seqs: 8, split: None, budget_bytes: 512 << 20, keep_free: 0, kv_q4: false }
    } else {
        let budget = std::env::var("DECODRS_Q4_BUDGET_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(0, |m| m << 20);
        let (page_rows, split) = if one_card { (128, Some(usize::MAX)) } else { (256, None) };
        Q4BatchOptions { n_ctx: 16384, page_rows, max_rows: 256, max_seq_rows: 256, max_seqs: 8, split, budget_bytes: budget, keep_free: 3 << 29, kv_q4: false }
    }
}

/// The loaded model of one backend: `(its env variable, driver)`; one at a
/// time (the two builds do not fit the cards together).
type Slot<B> = Mutex<Option<(String, Driver<B>)>>;

/// Run `f` on the model of `env` on the backend of `slot`, loading it
/// (and dropping another) when needed.
fn with_driver<B: Qwen4Ops>(slot: &'static Slot<B>, env: &str, mk: fn() -> B, f: impl FnOnce(&mut Driver<B>)) {
    let Some(p) = std::env::var_os(env) else {
        eprintln!("{env} not set; skipping");
        return;
    };
    let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().is_none_or(|(e, _)| e != env) {
        *g = None;
        let m = Arc::new(Qwen4Model::load(&p).unwrap_or_else(|e| panic!("load {env}: {e}")));
        let mut b = Qwen4Batch::new(mk(), m, &options(env)).unwrap();
        b.settle_host_cache();
        eprintln!("{}", b.memory_plan());
        eprintln!("device memory free after weights, arena and pool (bytes, tighter card): {:?}", b.backend().mem_info());
        *g = Some((env.to_string(), Driver::new(b)));
    }
    let d = &mut g.as_mut().unwrap().1;
    f(d);
    // DECODRS_VERIFY_RESIDENT=1: after every gate, re-read the device weights against their sums at upload
    if decodrs_gpu::resident::enabled() {
        let t0 = std::time::Instant::now();
        let (bytes, bad) = d.b.backend().verify_resident().expect("verify_resident");
        eprintln!("resident weights: {:.2} GiB re-read in {:.1} s, {} block(s) changed since upload", bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64(), bad.len());
        bad.iter().for_each(|b| eprintln!("RESIDENT MISMATCH {b}"));
        assert!(bad.is_empty(), "{} block(s) of resident weights changed since upload", bad.len());
    }
}

static NV2: Slot<Mixed<decodrs_gpu::nv2::Nv2Backend>> = Mutex::new(None);
static NV: Slot<Mixed<decodrs_gpu::nv::NvBackend>> = Mutex::new(None);
static CPU: Slot<decodrs_gpu::cpu::CpuBackend> = Mutex::new(None);

/// Run `$f(&mut driver, args..)` on the selected backend's driver of `$env`.
macro_rules! on_driver {
    ($env:expr, $f:ident $(, $a:expr)*) => {
        match backend().as_str() {
            "nv2" => with_driver(&NV2, $env, || Mixed::new(decodrs_gpu::nv2::Nv2Backend::try_new().expect("two-device NVIDIA backend")), |d| $f(d $(, $a)*)),
            "nv" => with_driver(&NV, $env, || Mixed::new(decodrs_gpu::nv::NvBackend::try_new().expect("NVIDIA backend")), |d| $f(d $(, $a)*)),
            _ => with_driver(&CPU, $env, decodrs_gpu::cpu::CpuBackend::new, |d| $f(d $(, $a)*)),
        }
    };
}

/// The p3000_chat step-31 knife edge, measured: the all-device pass and the
/// same with the router (an exact-class op, ~1e-6 from the device) on its
/// CPU definition; the latter must agree with the oracle at step 31.
#[test]
fn knife_edge_p3000_chat() {
    if backend() != "nv2" {
        eprintln!("knife_edge_p3000_chat runs on nv2 only");
        return;
    }
    let dev = || Mixed::new(decodrs_gpu::nv2::Nv2Backend::try_new().expect("two-device NVIDIA backend"));
    with_driver(&NV2, GENERAL, dev, |d| {
        let want = ids(&case("greedy_300", "p3000_chat")["gen"])[31];
        d.b.backend().set_forced(&[]);
        let all = teacher_forced(d, "greedy_300", "p3000_chat", 32)[31];
        d.b.backend().set_forced(&["router"]);
        let forced = teacher_forced(d, "greedy_300", "p3000_chat", 32)[31];
        d.b.backend().set_forced(&[]);
        eprintln!("p3000_chat step 31: oracle {want}; all on the device {all}; router on its CPU definition {forced}");
        assert_eq!(forced, want, "a 1e-6-class perturbation no longer reaches the oracle's side: re-examine KNIFE_EDGES");
    });
}

const GENERAL: &str = "DECODRS_QWEN4_MODEL";
const CODER: &str = "DECODRS_QWEN4_CODER_MODEL";
/// Qwen4-35B-A3B (one card: DECODRS_Q4_BACKEND=nv).
const A3B: &str = "DECODRS_QWEN4_35B_MODEL";

macro_rules! next_tests {
    ($($t:ident: $env:expr, $kind:expr, $name:expr;)*) => {$(
        #[test]
        fn $t() {
            on_driver!($env, gate_b, $kind, $name);
        }
    )*};
}

next_tests! {
    next_p1_one_token: GENERAL, "next_token_top20", "p1_one_token";
    next_p10_english: GENERAL, "next_token_top20", "p10_english";
    next_p100_prose: GENERAL, "next_token_top20", "p100_prose";
    next_p100_code: GENERAL, "next_token_top20", "p100_code";
    next_p700_prose: GENERAL, "next_token_top20", "p700_prose";
    next_p700_chat: GENERAL, "next_token_top20", "p700_chat";
    next_p700_repeat: GENERAL, "next_token_top20", "p700_repeat";
    next_p700_chat_think_off: GENERAL, "next_token_top20", "p700_chat_think_off";
    next_p1500_prose: GENERAL, "next_token_top20", "p1500_prose";
    next_p1500_code: GENERAL, "next_token_top20", "p1500_code";
    next_p3000_prose: GENERAL, "next_token_top20", "p3000_prose";
    next_p3000_code: GENERAL, "next_token_top20", "p3000_code";
    next_p3000_repeat: GENERAL, "next_token_top20", "p3000_repeat";
    next_p3000_chat: GENERAL, "next_token_top20", "p3000_chat";
    next_p5000_prose: GENERAL, "next_token_top20", "p5000_prose";
    next_p10000_prose: GENERAL, "next_token_top20", "p10000_prose";
    next_p10000_chat: GENERAL, "next_token_top20", "p10000_chat";
    coder_next_p100_code: CODER, "coder_next_token_top20", "p100_code";
    coder_next_p700_chat: CODER, "coder_next_token_top20", "p700_chat";
    coder_next_p3000_prose: CODER, "coder_next_token_top20", "p3000_prose";
    coder_next_p10000_prose: CODER, "coder_next_token_top20", "p10000_prose";
    a3b_next_p1_one_token: A3B, "a3b_next_token_top20", "p1_one_token";
    a3b_next_p10_english: A3B, "a3b_next_token_top20", "p10_english";
    a3b_next_p100_prose: A3B, "a3b_next_token_top20", "p100_prose";
    a3b_next_p100_code: A3B, "a3b_next_token_top20", "p100_code";
    a3b_next_p700_prose: A3B, "a3b_next_token_top20", "p700_prose";
    a3b_next_p700_chat: A3B, "a3b_next_token_top20", "p700_chat";
    a3b_next_p700_repeat: A3B, "a3b_next_token_top20", "p700_repeat";
    a3b_next_p700_chat_think_off: A3B, "a3b_next_token_top20", "p700_chat_think_off";
    a3b_next_p1500_prose: A3B, "a3b_next_token_top20", "p1500_prose";
    a3b_next_p1500_code: A3B, "a3b_next_token_top20", "p1500_code";
    a3b_next_p3000_prose: A3B, "a3b_next_token_top20", "p3000_prose";
    a3b_next_p3000_code: A3B, "a3b_next_token_top20", "p3000_code";
    a3b_next_p3000_repeat: A3B, "a3b_next_token_top20", "p3000_repeat";
    a3b_next_p3000_chat: A3B, "a3b_next_token_top20", "p3000_chat";
    a3b_next_p5000_prose: A3B, "a3b_next_token_top20", "p5000_prose";
    a3b_next_p10000_prose: A3B, "a3b_next_token_top20", "p10000_prose";
    a3b_next_p10000_chat: A3B, "a3b_next_token_top20", "p10000_chat";
}

#[test]
fn greedy_general() {
    on_driver!(GENERAL, greedy_all, "greedy_300", &["p10_english", "p100_code", "p700_chat", "p700_repeat", "p3000_chat", "p100_prose"]);
}

#[test]
fn greedy_coder() {
    on_driver!(CODER, greedy_all, "coder_greedy_300", &["p100_code", "p700_chat"]);
}

#[test]
fn greedy_a3b() {
    on_driver!(A3B, greedy_all, "a3b_greedy_300", &["p10_english", "p100_prose", "p100_code", "p700_chat", "p700_repeat", "p3000_chat"]);
}
