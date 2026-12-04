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

use std::sync::{Arc, Mutex};

use common::mixed::Mixed;
use common::q4_driver::Driver;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Qwen4Batch};
use decodrs_model::qwen4::Qwen4Model;
use q4::{argmax, case, check_top, ids, log_softmax, tie, tolerances, top_of, MAX_TIE_SHARE};

fn backend() -> String {
    std::env::var("DECODRS_Q4_BACKEND").unwrap_or_default()
}

fn on_cpu() -> bool {
    !matches!(backend().as_str(), "nv" | "nv2")
}

fn options() -> Q4BatchOptions {
    if on_cpu() {
        Q4BatchOptions { n_ctx: 1024, page_rows: 256, max_rows: 64, max_seq_rows: 64, max_seqs: 8, split: None, budget_bytes: 512 << 20, keep_free: 0 }
    } else {
        let budget = std::env::var("DECODRS_Q4_BUDGET_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(0, |m| m << 20);
        Q4BatchOptions { n_ctx: 16384, page_rows: 256, max_rows: 256, max_seq_rows: 256, max_seqs: 8, split: None, budget_bytes: budget, keep_free: 3 << 29 }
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
        let mut b = Qwen4Batch::new(mk(), m, &options()).unwrap();
        b.settle_host_cache();
        eprintln!("{}", b.memory_plan());
        eprintln!("device memory free after weights, arena and pool (bytes, tighter card): {:?}", b.backend().mem_info());
        *g = Some((env.to_string(), Driver::new(b)));
    }
    f(&mut g.as_mut().unwrap().1)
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

/// A fingerprint of a logit row (bit-reproducibility across runs and passes).
fn fingerprint(l: &[f32]) -> u64 {
    l.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

/// Prefill `toks` into a new sequence in chunks; the last logits.
fn prefill<B: Qwen4Ops>(d: &mut Driver<B>, id: u32, toks: &[u32]) -> (common::q4_driver::Seq, Vec<f32>) {
    let step = d.b.layout().max_seq_rows;
    let mut s = d.open(id);
    for c in toks.chunks(step) {
        d.pass(&mut [(&mut s, c)]);
    }
    let l = d.out[&(id, toks.len())].clone();
    (s, l)
}

/// Gate (b): the next-token distribution after the prompt.
fn gate_b<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, name: &str) {
    let c = case(kind, name);
    let toks = ids(&c["prompt_ids"]);
    if on_cpu() && toks.len() > 16 {
        eprintln!("{name}: {} tokens, skipped on the CPU backend", toks.len());
        return;
    }
    let t0 = std::time::Instant::now();
    let (s, logits) = prefill(d, 1, &toks);
    eprintln!("{name}: {} prompt tokens in {:.2} s, fingerprint {:016x}", toks.len(), t0.elapsed().as_secs_f64(), fingerprint(&logits));
    d.close(s);
    let cpu_kind = kind.replace("next_token_top20", "ggml_cpu_next_token_top20");
    let cpu = (!kind.starts_with("coder_")).then(|| top_of(&case(&cpu_kind, name)["top20"]));
    check_top(name, &logits, &top_of(&c["top20"]), cpu, tolerances(kind));
}

/// Greedy steps that differ from the oracle outside a near-tie and are
/// accepted, each with its evidence: `(fixture kind, fixture, step)`.
///
/// * `greedy_300 / p3000_chat / 31` (decode past 2,050 keys, sparse
///   attention): the oracle prefers 1328 by 0.894, the all-device pass
///   31084 by 0.321, deterministically (four runs, one with a device sync
///   after every attention call). q4_attention matches its CPU definition
///   to 1.6e-5 on identical inputs at every call. Forcing ONE op onto its
///   CPU definition (each within 1e-6..1e-5 of the device) moves the
///   outcome: attention, ple (block 1 only), router -> agrees with the
///   oracle; select, attn_prep -> differs as above. A 1e-6 change in block
///   1 flips it: the path crosses a discrete near-tie of the model's own
///   (an indexer pool at the budget edge or an expert at a routing tie)
///   whose branches are 1.2 apart in logprob here. `knife_edge_p3000_chat`
///   re-measures this. llama.cpp's own CPU backend against its GPU oracle
///   at this step: see LLAMA_CPU_P3000_CHAT_31.
const KNIFE_EDGES: &[(&str, &str, usize)] = &[("greedy_300", "p3000_chat", 31)];

/// llama.cpp's CPU backend (`-ngl 0 --device none`, LLAMA_ARG_* unset) at
/// p3000_chat, teacher-forced on the oracle's tokens (2026-12-04,
/// /data/cache/bonsai/q-dev-logs/llcpu/): step 31 picks the oracle's 1328
/// but by 0.131 over 31084 (-1.701 / -1.832), where its GPU oracle has 0.894:
/// the reference's own two backends are 0.76 apart in this gap. At step 30
/// (an oracle near-tie, 0.095) it picks 5020 by 0.100, as we do. Our
/// all-device pass: 31084 by 0.321, 0.45 from llama.cpp's CPU backend.
#[allow(dead_code)]
const LLAMA_CPU_P3000_CHAT_31: (u32, f64, f64) = (1328, -1.7009, -1.8322);

fn knife_edge(kind: &str, name: &str, step: usize) -> bool {
    KNIFE_EDGES.contains(&(kind, name, step))
}

/// Our argmax at each of the first `steps` greedy steps of a fixture,
/// teacher-forced on the oracle's tokens (prompt prefilled in chunks, then
/// one row per pass).
fn teacher_forced<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, name: &str, steps: usize) -> Vec<u32> {
    let c = case(kind, name);
    let want = ids(&c["gen"]);
    let (mut s, mut l) = prefill(d, 30, &ids(&c["prompt_ids"]));
    let mut got = Vec::new();
    for &w in want.iter().take(steps) {
        got.push(argmax(&l));
        d.pass(&mut [(&mut s, &[w][..])]);
        l = d.out[&(30, s.pos)].clone();
    }
    d.close(s);
    got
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

/// Gate (c) for several fixtures at once, teacher-forced on each oracle
/// continuation, every step one row per sequence in one pass. Returns the
/// fingerprints of every step's logits per sequence.
fn gate_c<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, names: &[&str]) -> Vec<Vec<u64>> {
    if on_cpu() {
        eprintln!("greedy gates are not run on the CPU backend");
        return Vec::new();
    }
    let t0 = std::time::Instant::now();
    let cases: Vec<_> = names.iter().map(|n| case(kind, n)).collect();
    let mut seqs = Vec::new();
    let mut logits = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let (s, l) = prefill(d, 10 + i as u32, &ids(&c["prompt_ids"]));
        seqs.push(s);
        logits.push(l);
    }
    let want: Vec<Vec<u32>> = cases.iter().map(|c| ids(&c["gen"])).collect();
    // DECODRS_Q4_GREEDY_STEPS=n: stop after n steps (debugging)
    let cap = std::env::var("DECODRS_Q4_GREEDY_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let n_steps = want.iter().map(Vec::len).max().unwrap_or(0).min(cap);
    let mut ties = vec![Vec::new(); names.len()];
    let mut fps = vec![Vec::new(); names.len()];
    for step in 0..n_steps {
        for (i, c) in cases.iter().enumerate() {
            let Some(&w) = want[i].get(step) else { continue };
            fps[i].push(fingerprint(&logits[i]));
            let got = argmax(&logits[i]);
            if got != w {
                let lp = log_softmax(&logits[i]);
                let r: Vec<f64> = c["top2"][step].as_array().unwrap().iter().map(|p| p[1].as_f64().unwrap()).collect();
                let (ref_gap, our_gap) = (r[0] - r[1], lp[got as usize] - lp[w as usize]);
                eprintln!("{}: step {step}: mine {got}, ref {w}; reference top-2 gap {ref_gap:.4}, our gap {our_gap:.4}", names[i]);
                if knife_edge(kind, names[i], step) {
                    eprintln!("{}: step {step} is a measured knife edge (KNIFE_EDGES)", names[i]);
                    continue;
                }
                assert!(ref_gap < tie(kind) && our_gap < tolerances(kind).0, "{}: step {step} differs without a near-tie", names[i]);
                ties[i].push(step);
            }
        }
        let toks: Vec<[u32; 1]> = (0..names.len()).map(|i| [want[i].get(step + 1).map_or(0, |_| want[i][step])]).collect();
        let mut work: Vec<(&mut common::q4_driver::Seq, &[u32])> = seqs.iter_mut().zip(&toks).enumerate().filter(|(i, _)| step + 1 < want[*i].len()).map(|(_, (s, t))| (s, &t[..])).collect();
        if work.is_empty() {
            break;
        }
        let ids_now: Vec<(u32, usize)> = work.iter().map(|(s, _)| (s.id, s.pos + 1)).collect();
        d.pass(&mut work);
        for (id, pos) in ids_now {
            logits[(id - 10) as usize] = d.out[&(id, pos)].clone();
        }
    }
    for (i, c) in cases.iter().enumerate() {
        let gap = |s: &serde_json::Value| s[0][1].as_f64().unwrap() - s[1][1].as_f64().unwrap();
        let n_near = c["top2"].as_array().unwrap().iter().take(want[i].len()).filter(|s| gap(s) < tie(kind)).count();
        eprintln!("{}: {} greedy steps, {} differ (of {n_near} oracle near-ties)", names[i], want[i].len(), ties[i].len());
        assert!(ties[i].len() as f64 <= (MAX_TIE_SHARE * n_near as f64).max(1.0), "{}: {} steps differ ({n_near} near-ties)", names[i], ties[i].len());
    }
    eprintln!("{names:?}: {:.0} s", t0.elapsed().as_secs_f64());
    for s in seqs {
        d.close(s);
    }
    fps
}

/// Each greedy fixture alone, then all of them together: the logits of
/// every step are bit-identical (rows independent of the pass), and a
/// repeated run reproduces them (bit-reproducible).
fn greedy_all<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, names: &[&str]) {
    // DECODRS_Q4_GREEDY=a,b: only these fixtures (debugging)
    let only: Option<Vec<String>> = std::env::var("DECODRS_Q4_GREEDY").ok().map(|v| v.split(',').map(str::to_string).collect());
    let names: Vec<&str> = names.iter().copied().filter(|n| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n))).collect();
    let names = &names[..];
    let alone: Vec<Vec<u64>> = names.iter().flat_map(|n| gate_c(d, kind, &[n])).collect();
    let together = gate_c(d, kind, names);
    if !alone.is_empty() {
        assert_eq!(alone, together, "a sequence's logits depend on the other sequences of its passes");
        eprintln!("{} sequences: alone and together bit-identical over every step", names.len());
    }
}

const GENERAL: &str = "DECODRS_QWEN4_MODEL";
const CODER: &str = "DECODRS_QWEN4_CODER_MODEL";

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
}

#[test]
fn greedy_general() {
    on_driver!(GENERAL, greedy_all, "greedy_300", &["p10_english", "p100_code", "p700_chat", "p700_repeat", "p3000_chat", "p100_prose"]);
}

#[test]
fn greedy_coder() {
    on_driver!(CODER, greedy_all, "coder_greedy_300", &["p100_code", "p700_chat"]);
}
