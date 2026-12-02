//! The Gemma 4 device forward pass (`Gemma4Gpu` on the NVIDIA backend) on
//! the real 12B model, against the CPU pass and against the reference
//! llama.cpp server's fixtures. Skipped unless `GEMMA_MODEL` and
//! `GEMMA_FIXTURES` are set and an NVIDIA device is present.
//!
//! The CPU pass takes minutes and must not run while the GPU lock is held,
//! so it is cached in a directory first (no GPU needed), then the device
//! tests read the cache:
//!
//! ```text
//! export GEMMA_MODEL=/path/to/gemma-4-12B-it-Q4_K_M.gguf GEMMA_FIXTURES=/path/to/gemma-fixtures
//! export GEMMA_CPU_CACHE=/path/to/cache-dir
//! RAYON_NUM_THREADS=8 cargo test --release -p bonsai-model --test gemma4_gpu_reference -- cpu_reference_cache --nocapture
//! flock GPU.lock cargo test --release -p bonsai-model --test gemma4_gpu_reference -- --nocapture --test-threads 1 --skip cpu_reference_cache
//! # the long-context report (t1500, t3000 against the oracle; prints, see below):
//! flock GPU.lock cargo test --release -p bonsai-model --test gemma4_gpu_reference -- --nocapture --test-threads 1 --ignored long_context
//! ```
//!
//! # Regimes
//!
//! * **batch**: the default. Passes of 32 tokens and more run the f16
//!   tensor-core linears (and f16-query attention); the logits of a long
//!   prompt come out of such a pass.
//! * **batch + exact last**: the prompt but its last token as above, then
//!   the last token as a one-token (exact f32) pass: what decoding after a
//!   prefill does.
//! * **exact**: `mma_min_tokens = usize::MAX`: every linear and attention
//!   in f32. The K/V cache is f16 in all three.
//!
//! # Tolerances
//!
//! See the constants below; each is stated with the measured values it
//! bounds. The CPU pass used for comparison keeps its cache in f16
//! (`set_kv_f16`), like the device.
//!
//! # Activation rounding
//!
//! The device pass rounds mat-mul inputs to 8 bits per block of 32 by
//! default (`Gemma4GpuOptions::act_q8`, the reference's CUDA rounding).
//! Every comparison with the CPU pass sets the same mode on both sides:
//! the CPU reference is cached once exact (`NAME.kvf16.bin`, against the
//! device with `set_act_q8(None)`: the tight comparison, summation order
//! only) and once with `set_act_q8(Some(32))` (`NAME.kvf16.q8-32.bin`,
//! against the device's default: two realisations of the same rounding,
//! which agree as far as the model's sensitivity to a flipped rounding
//! step allows). The oracle tests run the default mode, and the exact mode
//! next to it.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use bonsai_api::Forward;
use bonsai_gpu::nv::NvBackend;
use bonsai_model::gemma4::{Gemma4Gpu, Gemma4GpuOptions, Gemma4Model};
use serde_json::Value;

const N_EMBD: usize = 3840;
const N_LAYER: usize = 48;
const CPU_FIXTURES: [&str; 5] = ["hello", "chat", "t16", "t200", "t1500"];

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn read_json(name: &str) -> Value {
    let p = env_path("GEMMA_FIXTURES").unwrap().join(name);
    serde_json::from_slice(&std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

struct LogprobFixture {
    prompt: Vec<u32>,
    top: Vec<(u32, f64)>,
}

fn logprob_fixture(name: &str) -> LogprobFixture {
    let all = read_json("logprobs.json");
    let fx = all.as_array().unwrap().iter().find(|f| f["name"] == name).unwrap_or_else(|| panic!("no fixture {name}"));
    let top = fx["top"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap())).collect();
    LogprobFixture { prompt: ids(&fx["prompt"]), top }
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

/// Ids by descending logit; ties to the lower id (the sampler's order).
fn ranking(logits: &[f32], n: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    idx.truncate(n);
    idx
}

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

// ------------------------------------------------------------ the CPU cache

/// What the CPU pass says about one fixture: soft-capped logits and the
/// last token's `l_out` of every layer.
struct CpuRef {
    logits: Vec<f32>,
    l_out: Vec<f32>,
}

/// The device pass's default activation rounding.
const DEFAULT_Q8: Option<usize> = Some(32);

fn cache_file(name: &str, q8: Option<usize>) -> Option<PathBuf> {
    let mode = q8.map_or(String::new(), |b| format!(".q8-{b}"));
    Some(env_path("GEMMA_CPU_CACHE")?.join(format!("{name}.kvf16{mode}.bin")))
}

fn cpu_ref(name: &str, q8: Option<usize>) -> Option<CpuRef> {
    let raw = std::fs::read(cache_file(name, q8)?).ok()?;
    let v: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = v.len() - N_LAYER * N_EMBD;
    Some(CpuRef { logits: v[..n].to_vec(), l_out: v[n..].to_vec() })
}

/// Run the CPU pass (f16 cache) on the fixture prompts that are not cached
/// yet. No GPU. 22 tokens take seconds, 1501 tokens minutes.
#[test]
fn cpu_reference_cache() {
    let (Some(path), Some(_), Some(dir)) = (env_path("GEMMA_MODEL"), env_path("GEMMA_FIXTURES"), env_path("GEMMA_CPU_CACHE")) else {
        eprintln!("GEMMA_MODEL / GEMMA_FIXTURES / GEMMA_CPU_CACHE not set; skipping");
        return;
    };
    std::fs::create_dir_all(&dir).unwrap();
    let todo: Vec<(&str, Option<usize>)> = [None, DEFAULT_Q8].into_iter().flat_map(|q8| CPU_FIXTURES.into_iter().map(move |n| (n, q8))).filter(|(n, q8)| !cache_file(n, *q8).unwrap().exists()).collect();
    if todo.is_empty() {
        return;
    }
    let mut model = Gemma4Model::load(path).expect("load GEMMA_MODEL");
    model.set_kv_f16(true);
    for (name, q8) in todo {
        model.set_act_q8(q8);
        let fx = logprob_fixture(name);
        let t0 = Instant::now();
        let mut l_out = Vec::with_capacity(N_LAYER * N_EMBD);
        let logits = model.eval_traced(&mut model.new_state(), &fx.prompt, &mut |it| {
            if it.name == "l_out" {
                l_out.extend_from_slice(&it.data[it.data.len() - N_EMBD..]);
            }
        });
        eprintln!("CPU pass {name} (act_q8 {q8:?}): {} tokens in {:.1} s", fx.prompt.len(), t0.elapsed().as_secs_f64());
        let bytes: Vec<u8> = logits.iter().chain(&l_out).flat_map(|v| v.to_le_bytes()).collect();
        let tmp = cache_file(name, q8).unwrap().with_extension("tmp");
        std::fs::write(&tmp, bytes).unwrap();
        std::fs::rename(tmp, cache_file(name, q8).unwrap()).unwrap();
    }
}

// --------------------------------------------------------------- the device

type Model = Gemma4Gpu<NvBackend>;

fn device() -> Option<MutexGuard<'static, Model>> {
    static MODEL: OnceLock<Option<Mutex<Model>>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let (Some(path), Some(_)) = (env_path("GEMMA_MODEL"), env_path("GEMMA_FIXTURES")) else {
                eprintln!("GEMMA_MODEL / GEMMA_FIXTURES not set; skipping Gemma 4 device tests");
                return None;
            };
            let Some(be) = NvBackend::try_new() else {
                eprintln!("no NVIDIA device; skipping Gemma 4 device tests");
                return None;
            };
            let m = Gemma4Gpu::load_with(path, be, Gemma4GpuOptions::new(4096)).expect("load GEMMA_MODEL on the device");
            assert_eq!(m.options().act_q8, DEFAULT_Q8, "the default activation rounding changed: update DEFAULT_Q8 and the cached CPU references");
            let r = m.load_report();
            eprintln!("loaded in {:.1} s, {} MiB of device memory", r.seconds, r.device_bytes() >> 20);
            Some(Mutex::new(m))
        })
        .as_ref()
        .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Regime {
    Batch,
    BatchExactLast,
    Exact,
}

const DEFAULT_MMA: usize = 4;
const DEFAULT_ATTN_MMA: usize = 16;

fn set_exact(m: &mut Model, exact: bool) {
    let o = m.backend_mut().options_mut();
    o.mma_min_tokens = if exact { usize::MAX } else { DEFAULT_MMA };
    o.attn_mma_min_tokens = if exact { usize::MAX } else { DEFAULT_ATTN_MMA };
}

/// Soft-capped logits after `prompt` in `regime` with the activation
/// rounding `q8` (every caller says which: the model is shared between the
/// tests), and the last token's `l_out` per layer.
fn device_eval(m: &mut Model, prompt: &[u32], regime: Regime, q8: Option<usize>) -> (Vec<f32>, Vec<f32>, f64) {
    m.reset();
    m.set_act_q8(q8);
    set_exact(m, regime == Regime::Exact);
    let t0 = Instant::now();
    let mut l_out = Vec::with_capacity(N_LAYER * N_EMBD);
    let split = if regime == Regime::BatchExactLast { prompt.len() - 1 } else { 0 };
    if split > 0 {
        m.eval(&prompt[..split]).unwrap();
    }
    let logits = m
        .eval_traced_only(&prompt[split..], &["l_out"], &mut |it| {
            if it.name == "l_out" {
                l_out.extend_from_slice(&it.data[it.data.len() - N_EMBD..]);
            }
        })
        .unwrap();
    set_exact(m, false);
    // a multi-pass trace reports every pass: keep the last pass's rows
    let l_out = l_out[l_out.len() - N_LAYER * N_EMBD..].to_vec();
    (logits, l_out, t0.elapsed().as_secs_f64())
}

struct Agreement {
    argmax_ok: bool,
    oracle_top_rank: usize,
    top1_dlogp: f64,
    max_dlogp: f64,
    max_dp: f64,
    overlap: usize,
    my_top_p: f64,
}

/// `logits` against a top-20 list of `(id, logprob)`.
fn compare(what: &str, top: &[(u32, f64)], logits: &[f32]) -> Agreement {
    let lp = log_softmax(logits);
    let mine = ranking(logits, 20);
    let d: Vec<f64> = top.iter().map(|&(id, r)| lp[id as usize] - r).collect();
    let a = Agreement {
        argmax_ok: mine[0] == top[0].0,
        oracle_top_rank: ranking(logits, 1000).iter().position(|&i| i == top[0].0).unwrap_or(999),
        top1_dlogp: d[0],
        max_dlogp: d.iter().map(|x| x.abs()).fold(0.0, f64::max),
        max_dp: top.iter().map(|&(id, r)| (lp[id as usize].exp() - r.exp()).abs()).fold(0.0, f64::max),
        overlap: top.iter().filter(|(id, _)| mine.contains(id)).count(),
        my_top_p: lp[mine[0] as usize].exp(),
    };
    eprintln!(
        "{what}: argmax {} (mine {} p={:.3}, theirs {} p={:.3} at my rank {}), top-1 dlogp {:+.3}, max|dlogp| {:.3}, max|dp| {:.3}, top-20 overlap {}/20",
        if a.argmax_ok { "ok" } else { "DIFFERS" },
        mine[0],
        a.my_top_p,
        top[0].0,
        top[0].1.exp(),
        a.oracle_top_rank,
        a.top1_dlogp,
        a.max_dlogp,
        a.max_dp,
        a.overlap
    );
    a
}

/// The CPU pass's top 20 as a fixture-like list.
fn top_of(logits: &[f32]) -> Vec<(u32, f64)> {
    let lp = log_softmax(logits);
    ranking(logits, 20).into_iter().map(|i| (i, lp[i as usize])).collect()
}

// Device against the CPU pass (f16 cache on both sides), measured on the
// RTX 3080:
//
// | prompt | regime | top-1 dlogp | max dlogp (top 20) | max dp | l_out rel. diff, layer 0 / 23 / 47 |
// |---|---|---|---|---|---|
// | hello (2) | exact | 0.000 | 0.000 | 0.000 | 2e-6 / 2e-5 / 1e-5 |
// | chat (22) | exact | 0.000 | 0.022 | 0.000 | 1e-6 / 2e-4 / 1e-3 |
// | t16 (17) | exact | 0.000 | 0.003 | 0.000 | 2e-6 / 9e-5 / 2e-4 |
// | t200 (201) | batch | 0.000 | 0.049 | 0.000 | 3e-4 / 5e-4 / 2e-3 |
// | t200 | exact | 0.000 | 0.010 | 0.000 | 3e-6 / 1e-4 / 5e-4 |
// | t1500 (1501) | batch | -0.038 | 0.172 | 0.022 | 3e-4 / 2e-4 / 9e-3 |
// | t1500 | batch + exact last | -0.038 | 0.133 | 0.023 | 5e-5 / 2e-4 / 5e-3 |
// | t1500 | exact | +0.013 | 0.046 | 0.008 | 2e-6 / 6e-5 / 3e-3 |
//
// (prompts under 32 tokens run exact linears in every regime). The exact
// regime differs from the CPU pass by f32 summation order only, the batch
// regime by the f16 rounding of the tensor-core linears (3e-4 per linear);
// the model amplifies either by 10-100x over its 48 layers. The bounds
// are about four times the measured values, and 10-30 times tighter than
// the reference's own CPU-vs-GPU band (max dp 0.30 on t16, 0.88 on t1500).
/// max |dp| over the CPU pass's top 20, prompts of at most 201 tokens.
const CPU_MAX_DP: f64 = 0.01;
/// The same at 1501 tokens.
const CPU_MAX_DP_T1500: f64 = 0.1;
/// max |dlogp| over the CPU pass's top 20 (the tail moves more than the top).
const CPU_MAX_DLOGP: f64 = 0.6;

// Device with the default rounding against the CPU pass with the same
// rounding (8 bits per block of 32 on both sides), measured on the RTX 3080:
//
// | prompt | regime | top-1 dlogp | max dlogp (top 20) | max dp | top-20 overlap |
// |---|---|---|---|---|---|
// | hello (2) | exact | +0.412 | 0.433 | 0.073 | 20 |
// | chat (22) | exact | -0.001 | 1.523 | 0.001 | 15 |
// | t16 (17) | exact | +0.114 | 0.538 | 0.055 | 18 |
// | t200 (201) | batch | 0.000 | 1.457 | 0.000 | 20 |
// | t200 | exact | 0.000 | 2.113 | 0.000 | 18 |
// | t1500 (1501) | batch | -0.207 | 0.833 | 0.078 | 18 |
// | t1500 | batch + exact last | -0.279 | 0.802 | 0.102 | 17 (arg-max differs: the CPU pass's top two are 0.14 nats apart) |
// | t1500 | exact | +0.100 | 0.854 | 0.108 | 16 |
//
// These are two realisations of the same rounding, not one computation:
// a 1e-7 difference in an activation moves it across a rounding step of
// 1/254 of its block's maximum somewhere, and the model amplifies that
// (the reference's own CPU and GPU builds differ by max dp 0.30 on t16 and
// 0.88 on t1500 for the same reason). So this comparison is as loose as
// the reference's own band, about three times the measured values; the
// kernels themselves are tied down by the exact comparison above and by
// the op tests of `bonsai-gpu`.
/// max |dp| over the CPU pass's top 20 with the rounding, prompts of at most 201 tokens.
const Q8_MAX_DP: f64 = 0.25;
/// The same at 1501 tokens.
const Q8_MAX_DP_T1500: f64 = 0.35;
/// max |dlogp| over the CPU pass's top 20 with the rounding.
const Q8_MAX_DLOGP: f64 = 5.0;
/// Top-20 overlap with the rounding.
const Q8_OVERLAP: usize = 12;

/// Gate (a): device versus CPU pass on contexts up to 1501 tokens, in all
/// three regimes, with the growth of the hidden-state difference by layer.
/// Both sides in the same activation mode: exact against exact (the tight
/// bounds above), then the default rounding against the CPU pass with the
/// same rounding (`Q8_*` bounds below).
#[test]
fn device_matches_cpu_pass() {
    let Some(mut m) = device() else { return };
    for q8 in [None, DEFAULT_Q8] {
        for name in CPU_FIXTURES {
            let Some(cpu) = cpu_ref(name, q8) else {
                eprintln!("{name} act_q8 {q8:?}: no CPU reference in GEMMA_CPU_CACHE (run the cpu_reference_cache test first); skipped");
                continue;
            };
            let fx = logprob_fixture(name);
            let want = top_of(&cpu.logits);
            let cpu_arg = want[0].0;
            let margin = want[0].1 - want[1].1;
            for regime in [Regime::Batch, Regime::BatchExactLast, Regime::Exact] {
                if regime == Regime::BatchExactLast && fx.prompt.len() < 33 {
                    continue; // identical to Batch: short passes are exact anyway
                }
                let (logits, l_out, secs) = device_eval(&mut m, &fx.prompt, regime, q8);
                let a = compare(&format!("{name:<6} {:>4} tok {regime:<14?} act_q8 {q8:?} {secs:>5.1}s vs CPU pass", fx.prompt.len()), &want, &logits);
                let e = |il: usize| rel_err(&l_out[il * N_EMBD..(il + 1) * N_EMBD], &cpu.l_out[il * N_EMBD..(il + 1) * N_EMBD]);
                eprintln!("       l_out rel. difference at layers 0 / 5 / 11 / 23 / 35 / 47: {:.1e} {:.1e} {:.1e} {:.1e} {:.1e} {:.1e}", e(0), e(5), e(11), e(23), e(35), e(47));
                assert!(logits.iter().all(|v| v.is_finite()), "{name} {regime:?}: non-finite logits");
                let long = fx.prompt.len() > 1000;
                let (tol_dp, tol_dlogp, overlap) = match (q8, long) {
                    (None, false) => (CPU_MAX_DP, CPU_MAX_DLOGP, 18),
                    (None, true) => (CPU_MAX_DP_T1500, CPU_MAX_DLOGP, 18),
                    (Some(_), false) => (Q8_MAX_DP, Q8_MAX_DLOGP, Q8_OVERLAP),
                    (Some(_), true) => (Q8_MAX_DP_T1500, Q8_MAX_DLOGP, Q8_OVERLAP),
                };
                assert!(a.max_dp < tol_dp, "{name} {regime:?} act_q8 {q8:?}: max |dp| {} vs the CPU pass", a.max_dp);
                // the arg-max must agree unless the CPU pass's own top two are close
                assert!(a.argmax_ok || margin < 1.0, "{name} {regime:?} act_q8 {q8:?}: arg-max differs from the CPU pass ({cpu_arg}, margin {margin:.2})");
                assert!(a.max_dlogp < tol_dlogp, "{name} {regime:?} act_q8 {q8:?}: max |dlogp| {} vs the CPU pass", a.max_dlogp);
                assert!(a.overlap >= overlap, "{name} {regime:?} act_q8 {q8:?}: top-20 overlap {}", a.overlap);
            }
        }
    }
}

/// Gate (a), second half: the oracle band on hello, chat, t16, t200, with
/// the assertions of `gemma4_reference.rs` (arg-max, max |dp| < 0.35 = just
/// above the reference's own CPU-vs-GPU 0.30, top-20 overlap), in the
/// default activation mode and in the exact one.
#[test]
fn logprobs_match_oracle_band() {
    let Some(mut m) = device() else { return };
    for (name, q8) in ["hello", "chat", "t16", "t200"].into_iter().flat_map(|n| [(n, DEFAULT_Q8), (n, None)]) {
        let fx = logprob_fixture(name);
        for regime in [Regime::Batch, Regime::Exact] {
            let (logits, _, secs) = device_eval(&mut m, &fx.prompt, regime, q8);
            let a = compare(&format!("{name:<6} {:>4} tok {regime:<14?} act_q8 {q8:?} {secs:>5.1}s vs oracle", fx.prompt.len()), &fx.top, &logits);
            assert!(a.argmax_ok, "{name} {regime:?} act_q8 {q8:?}: argmax differs");
            assert!(a.max_dp < 0.35, "{name} {regime:?} act_q8 {q8:?}: max |dp| {} outside the reference's own band", a.max_dp);
            assert!(a.overlap >= 10, "{name} {regime:?} act_q8 {q8:?}: top-20 overlap {}", a.overlap);
        }
    }
}

struct Greedy {
    agree: usize,
    steps: usize,
    /// `(step, oracle id, my id, oracle top-2 margin, my top probability)` where the arg-max differs.
    diffs: Vec<(usize, u32, u32, f64, f64)>,
    /// smallest top probability over all steps, and its step
    flattest: (f64, usize),
}

/// Teacher-force a greedy fixture the way decoding runs: the prompt as a
/// prefill, then the oracle's tokens one at a time, comparing the arg-max
/// at every step with the oracle's top token (before its sampler, see
/// `gemma4_reference.rs`).
fn teacher_force(m: &mut Model, name: &str, exact: bool, q8: Option<usize>, detail: Option<usize>) -> Greedy {
    let all = read_json("greedy.json");
    let fx = all.as_array().unwrap().iter().find(|f| f["name"] == name).unwrap();
    let prompt = ids(&fx["prompt"]);
    let gen = ids(&fx["gen"]);
    let steps: Vec<(u32, f64, f64)> = fx["steps"].as_array().unwrap().iter().map(|s| (s[0].as_u64().unwrap() as u32, s[1].as_f64().unwrap(), s[2].as_f64().unwrap())).collect();
    assert_eq!(steps.len(), gen.len());
    m.reset();
    set_exact(m, exact);
    m.set_act_q8(q8);
    let t0 = Instant::now();
    let mut g = Greedy { agree: 0, steps: steps.len(), diffs: Vec::new(), flattest: (1.0, 0) };
    let mut logits = m.eval(&prompt).unwrap();
    for (i, &(top, lp1, lp2)) in steps.iter().enumerate() {
        let mine = ranking(&logits, 1)[0];
        let p = log_softmax(&logits)[mine as usize].exp();
        if p < g.flattest.0 {
            g.flattest = (p, i);
        }
        if detail == Some(i) {
            let lp = log_softmax(&logits);
            let top5: Vec<String> = ranking(&logits, 5).iter().map(|&t| format!("{t} (logit {:.2}, logprob {:.2})", logits[t as usize], lp[t as usize])).collect();
            let rank = ranking(&logits, 262144).iter().position(|&t| t == top).unwrap();
            let best_other = ranking(&logits, 2).into_iter().find(|&t| t != top).unwrap();
            let floor = logits.iter().filter(|&&v| v < -29.0).count();
            eprintln!(
                "       step {i} at context {}: oracle token {top} (oracle margin {:.2}) has logit {:.2}, logprob {:.2}, my rank {rank}, my margin for it {:+.2}; my top 5: {}; {floor} of {} logits below -29",
                m.n_past(),
                lp1 - lp2,
                logits[top as usize],
                lp[top as usize],
                lp[top as usize] - lp[best_other as usize],
                top5.join(", "),
                logits.len()
            );
        }
        if mine == top {
            g.agree += 1;
        } else {
            g.diffs.push((i, top, mine, lp1 - lp2, p));
        }
        if i + 1 < steps.len() {
            logits = m.eval(&gen[i..i + 1]).unwrap();
        }
    }
    set_exact(m, false);
    eprintln!(
        "greedy {name:<6} {} + {} tokens, {}{} in {:.1}s: arg-max agrees at {}/{} steps; least confident step {} (top p {:.3}); differs at {:?} (step, oracle id, my id, oracle top-2 margin, my top p)",
        prompt.len(),
        gen.len(),
        if exact { "exact" } else { "batch prefill + exact decode" },
        q8.map_or(", exact activations".to_string(), |b| format!(", activations rounded to 8 bits per {b}")),
        t0.elapsed().as_secs_f64(),
        g.agree,
        g.steps,
        g.flattest.1,
        g.flattest.0,
        g.diffs
    );
    g
}

/// Teacher-forced arg-max agreement with the oracle, at the rate
/// `gemma4_reference.rs` asks of the CPU pass (0.8; observed there:
/// hello 165/167, chat 11/13), in the default activation mode (the fused
/// decode path with the rounding folded into the products) and in the
/// exact one.
#[test]
fn greedy_teacher_forced() {
    let Some(mut m) = device() else { return };
    let mut bad = Vec::new();
    for name in ["hello", "chat", "t200"] {
        for (exact, q8) in [(false, DEFAULT_Q8), (true, DEFAULT_Q8), (false, None), (true, None)] {
            let g = teacher_force(&mut m, name, exact, q8, None);
            if (g.agree as f64) < 0.8 * g.steps as f64 {
                bad.push(format!("{name} exact={exact} act_q8={q8:?}: {}/{}", g.agree, g.steps));
            }
        }
    }
    assert!(bad.is_empty(), "arg-max agreement below 0.8: {bad:?}");
}

/// Long contexts against the oracle directly: `t1500` and `t3000` next-token
/// log-probabilities in the three regimes, and the `t3000` greedy fixture
/// teacher-forced (3001 + 200 tokens) in the two decode regimes. This is a
/// report, not a gate (see the open issue in the task notes: the exact CPU
/// pass was nearly flat at one t3000 step where the reference is
/// confident); it only asserts finite outputs. `--ignored` to run.
#[test]
#[ignore]
fn long_context_report() {
    let Some(mut m) = device() else { return };
    for name in ["t1500", "t3000"] {
        let fx = logprob_fixture(name);
        for regime in [Regime::Batch, Regime::BatchExactLast, Regime::Exact] {
            let (logits, _, secs) = device_eval(&mut m, &fx.prompt, regime, DEFAULT_Q8);
            assert!(logits.iter().all(|v| v.is_finite()), "{name} {regime:?}: non-finite logits");
            let a = compare(&format!("{name:<6} {:>4} tok {regime:<14?} default act_q8 {secs:>5.1}s vs oracle", fx.prompt.len()), &fx.top, &logits);
            let lp = log_softmax(&logits);
            let entropy: f64 = -lp.iter().map(|l| l.exp() * l).sum::<f64>();
            eprintln!("       my top probability {:.4}, entropy {:.3} nats (ln n_vocab = {:.2})", a.my_top_p, entropy, (logits.len() as f64).ln());
        }
    }
    // the open case: step 6 of the t3000 greedy fixture (3007 tokens of
    // context), where both reference builds predict 19896 by 12 nats
    let all = read_json("greedy.json");
    let fx = all.as_array().unwrap().iter().find(|f| f["name"] == "t3000").unwrap();
    let mut seq = ids(&fx["prompt"]);
    seq.extend_from_slice(&ids(&fx["gen"])[..6]);
    let oracle = fx["steps"][6][0].as_u64().unwrap() as u32;
    for (q8, regime) in [(None, Regime::Batch), (None, Regime::Exact), (Some(32), Regime::Batch), (Some(256), Regime::Batch)] {
        let (logits, _, secs) = device_eval(&mut m, &seq, regime, q8);
        let lp = log_softmax(&logits);
        let r = ranking(&logits, 3);
        eprintln!(
            "step 6 as one prefill of {} tokens, {regime:?}, act_q8 {q8:?}, {secs:.1}s: top {} (logit {:.2}, p {:.3}), then {} ({:.2}), {} ({:.2}); oracle token {oracle}: logit {:.2}, logprob {:.2}",
            seq.len(),
            r[0],
            logits[r[0] as usize],
            lp[r[0] as usize].exp(),
            r[1],
            logits[r[1] as usize],
            r[2],
            logits[r[2] as usize],
            logits[oracle as usize],
            lp[oracle as usize]
        );
    }
    for (exact, q8) in [(false, None), (true, None), (false, Some(32)), (false, Some(256)), (true, Some(32))] {
        let g = teacher_force(&mut m, "t3000", exact, q8, Some(6));
        eprintln!("       t3000 greedy, exact={exact}, act_q8={q8:?}: {}/{} agree; flattest step {} with top p {:.4}", g.agree, g.steps, g.flattest.1, g.flattest.0);
        // the default mode (the way decoding runs: batch prefill, one-token
        // steps with the rounding folded into the products) predicts the
        // reference's token at step 6, where the exact pass is flat
        if q8 == DEFAULT_Q8 {
            assert!(!g.diffs.iter().any(|d| d.0 == 6), "t3000 step 6, exact={exact}, default act_q8: the arg-max is not the oracle's token {oracle} ({:?})", g.diffs);
        }
    }
    m.set_act_q8(DEFAULT_Q8);
}
