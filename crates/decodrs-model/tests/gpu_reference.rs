//! The device forward pass on the real model and the NVIDIA backend, against
//! the CPU reference (`CpuModel`, `Numerics::Exact`) and the fixtures captured
//! from the original llama.cpp server. Skipped (passing trivially) unless
//! `DECODRS_MODEL` points at `Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf` and an
//! NVIDIA device with ~6.5 GB free is present:
//!
//! ```text
//! DECODRS_MODEL=/path/to/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
//!     cargo test --release -p decodrs-model --test gpu_reference -- --nocapture
//! ```
//!
//! Takes a few minutes: the CPU reference needs ~0.6 s per token and ~50 s
//! for the 217-token batch, and it is run several times.
//!
//! Two regimes are measured separately (see `decodrs_gpu::nv`): passes of
//! fewer than 4 tokens use exact f32 linears, larger passes round each
//! linear's input activations to f16. The K/V cache is f16 in both, where
//! the reference keeps f32.

mod common;

use std::sync::{Mutex, MutexGuard, OnceLock};

use decodrs_api::Forward;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::{CpuModel, GpuModel, GpuOptions};
use decodrs_tok::Tokenizer;
use common::fixtures::*;
use common::*;

struct Ctx {
    cpu: CpuModel,
    gpu: Mutex<GpuModel<NvBackend>>,
    tok: Tokenizer,
}

/// Both models, loaded once for the whole test binary.
fn ctx() -> Option<&'static Ctx> {
    static CTX: OnceLock<Option<Ctx>> = OnceLock::new();
    CTX.get_or_init(|| {
        let Some(path) = std::env::var_os("DECODRS_MODEL") else {
            eprintln!("DECODRS_MODEL not set; skipping real-model GPU tests");
            return None;
        };
        let nv = NvBackend::try_new()?;
        let cpu = CpuModel::load(&path).expect("load DECODRS_MODEL (CPU reference)");
        let tok = Tokenizer::new(vocab_from_gguf(cpu.gguf())).expect("tokenizer metadata");
        let gpu = GpuModel::load_with(&path, nv, GpuOptions::new(1024)).expect("load DECODRS_MODEL onto the GPU");
        let r = gpu.load_report();
        eprintln!("GPU model: loaded in {:.2} s, {} MiB of weights, {} MiB of device memory", r.seconds, r.weights >> 20, r.device_bytes() >> 20);
        Some(Ctx { cpu, gpu: Mutex::new(gpu), tok })
    })
    .as_ref()
}

fn lock(c: &Ctx) -> MutexGuard<'_, GpuModel<NvBackend>> {
    let mut g = c.gpu.lock().unwrap_or_else(|e| e.into_inner());
    g.reset();
    g.set_chunk(256).unwrap();
    g.backend_mut().options_mut().mma_min_tokens = 4;
    g
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    /// one pass, default kernels (f16 tensor-core linears from 4 tokens)
    Batch,
    /// one pass, exact f32 linears at any batch size
    BatchExact,
    /// one token per pass (decode)
    Stepwise,
}

/// Merge per-name statistics of several traced passes.
fn merge(into: &mut Vec<PointDiff>, from: Vec<PointDiff>) {
    for f in from {
        match into.iter_mut().find(|s| s.name == f.name) {
            Some(s) => {
                s.count += f.count;
                if f.max_rel >= s.max_rel {
                    s.max_rel = f.max_rel;
                    s.max_rel_layer = f.max_rel_layer;
                }
                s.rms_rel = s.rms_rel.max(f.rms_rel);
            }
            None => into.push(f),
        }
    }
}

struct Report {
    stats: Vec<PointDiff>,
    /// rms(d)/rms of the residual stream after layers 0, 15, 31, 47, 63
    l_out: Vec<(usize, f64)>,
    logits: LogitDiff,
    gpu_logits: Vec<f32>,
}

fn trace_diff(c: &Ctx, gpu: &mut GpuModel<NvBackend>, fx: &Fixture, mode: Mode) -> Report {
    gpu.reset();
    gpu.backend_mut().options_mut().mma_min_tokens = if mode == Mode::BatchExact { usize::MAX } else { 4 };
    let mut cpu_state = c.cpu.new_state();
    let mut stats = Vec::new();
    let mut l_out: Vec<(usize, f64)> = Vec::new();
    let passes: Vec<&[u32]> = if mode == Mode::Stepwise { fx.tokens.chunks(1).collect() } else { vec![fx.tokens] };
    let (mut cl, mut gl) = (Vec::new(), Vec::new());
    for toks in passes {
        let (s, c_logits, g_logits) = diff_traces(
            &c.cpu,
            &mut cpu_state,
            toks,
            |sink| gpu.eval_traced(toks, sink).unwrap(),
            |layer, name, _, rms_rel| {
                if let (Some(il), "l_out") = (layer, name) {
                    if il == 0 || il % 16 == 15 {
                        match l_out.iter_mut().find(|e| e.0 == il) {
                            Some(e) => e.1 = e.1.max(rms_rel),
                            None => l_out.push((il, rms_rel)),
                        }
                    }
                }
            },
        );
        merge(&mut stats, s);
        cl = c_logits;
        gl = g_logits;
    }
    gpu.backend_mut().options_mut().mma_min_tokens = 4;
    assert_eq!(gpu.n_past(), fx.tokens.len());
    let logits = logit_diff(&gl, &cl, 20);
    eprintln!("\n--- {} ({} tokens), GPU {:?} vs CPU reference (Exact)", fx.name, fx.tokens.len(), mode);
    eprintln!("{:<24} {:>5} {:>14} {:>7} {:>14}", "trace point", "n", "max|d|/rms", "layer", "rms(d)/rms");
    for s in &stats {
        let layer = s.max_rel_layer.map(|l| l.to_string()).unwrap_or_else(|| "-".into());
        eprintln!("{:<24} {:>5} {:>14.3e} {:>7} {:>14.3e}", s.name, s.count, s.max_rel, layer, s.rms_rel);
    }
    let growth: Vec<String> = l_out.iter().map(|(il, e)| format!("L{il} {e:.2e}")).collect();
    eprintln!("residual stream rms(d)/rms: {}", growth.join(", "));
    eprintln!("logits: {logits}");
    Report { stats, l_out, logits, gpu_logits: gl }
}

fn worst_rms(r: &Report) -> f64 {
    r.stats.iter().filter(|s| s.name != "result_output").fold(0f64, |a, s| a.max(s.rms_rel))
}

/// Agreement with the original server's top-20 (same thresholds as the CPU
/// reference's own test: the server's logprobs are noisy at the 1e-2 level).
fn check_fixture(fx: &Fixture, logits: &[f32], label: &str) {
    let lp = log_softmax(logits);
    let mine = top_ids(logits, fx.top.len());
    let deltas: Vec<f64> = fx.top.iter().map(|&(id, r)| lp[id as usize] - r as f64).collect();
    let mean = deltas.iter().map(|d| d.abs()).sum::<f64>() / deltas.len() as f64;
    let max = deltas.iter().map(|d| d.abs()).fold(0.0, f64::max);
    let overlap = fx.top.iter().filter(|(id, _)| mine.contains(id)).count();
    eprintln!(
        "{:<11} {:>3} tokens ({label}) vs original server: argmax {} ({}), top-20 overlap {overlap}/20, top-1 dlogprob {:+.5}, mean|d| {mean:.5}, max|d| {max:.5}",
        fx.name,
        fx.tokens.len(),
        mine[0],
        if mine[0] == fx.top[0].0 { "same" } else { "DIFFERENT" },
        deltas[0]
    );
    assert_eq!(mine[0], fx.top[0].0, "{} ({label}): argmax differs from the original server", fx.name);
    assert!(overlap >= 18 && deltas[0].abs() < 0.02 && mean < 0.06 && max < 0.15, "{} ({label}): outside the reference noise band", fx.name);
}

/// Layer-by-layer agreement with the CPU reference for prompts of 1, 17 and
/// 217 tokens, in each numeric regime.
#[test]
fn layer_by_layer_vs_cpu_reference() {
    let Some(c) = ctx() else { return };
    let mut gpu = lock(c);

    // ---- exact regime: single token, token by token, and exact kernels on a batch.
    // Only summation order, exp/sigmoid approximations and the f16 K/V cache differ.
    for (fx, mode) in [(&ONE_TOKEN, Mode::Batch), (&CHAT_SHORT, Mode::Stepwise), (&CHAT_LONG, Mode::BatchExact)] {
        let r = trace_diff(c, &mut gpu, fx, mode);
        // observed: worst checkpoint 6.5e-4 x rms (attention output), residual
        // stream 1.8e-4 after the last layer, logprobs within 7e-4
        assert!(worst_rms(&r) < 5e-3, "{} {mode:?}: checkpoint rms error {:.3e}", fx.name, worst_rms(&r));
        assert!(r.l_out.iter().all(|(_, e)| *e < 2e-3), "{} {mode:?}: residual stream error {:?}", fx.name, r.l_out);
        assert!(r.logits.argmax_same && r.logits.overlap >= 19, "{} {mode:?}: {}", fx.name, r.logits);
        assert!(r.logits.top1 < 2e-3 && r.logits.max < 1e-2, "{} {mode:?}: {}", fx.name, r.logits);
        check_fixture(fx, &r.gpu_logits, &format!("{mode:?}"));
    }

    // ---- batch regime: every linear rounds its input to f16
    for fx in [&CHAT_SHORT, &CHAT_LONG] {
        let r = trace_diff(c, &mut gpu, fx, Mode::Batch);
        // observed: worst checkpoint 6.8e-4 x rms, residual stream 3.5e-4,
        // logprobs within 2.5e-3
        assert!(worst_rms(&r) < 1e-2, "{} batch: checkpoint rms error {:.3e}", fx.name, worst_rms(&r));
        assert!(r.l_out.iter().all(|(_, e)| *e < 5e-3), "{} batch: residual stream error {:?}", fx.name, r.l_out);
        assert!(r.logits.argmax_same && r.logits.overlap >= 18, "{} batch: {}", fx.name, r.logits);
        assert!(r.logits.top1 < 5e-3 && r.logits.max < 3e-2, "{} batch: {}", fx.name, r.logits);
        check_fixture(fx, &r.gpu_logits, "Batch");
    }
}

/// One batch, internal chunks, uneven external calls and token-by-token
/// evaluation of the same 217 tokens agree with each other.
#[test]
fn stepwise_chunked_and_batch_agree() {
    let Some(c) = ctx() else { return };
    let mut gpu = lock(c);
    let fx = &CHAT_LONG;

    let mut step = Vec::new();
    for &t in fx.tokens {
        step = gpu.eval(&[t]).unwrap();
    }
    assert_eq!(gpu.n_past(), fx.tokens.len());
    check_fixture(fx, &step, "token by token");

    let mut runs: Vec<(String, Vec<f32>)> = Vec::new();
    for chunk in [256usize, 64, 50, 3] {
        gpu.reset();
        gpu.set_chunk(chunk).unwrap();
        runs.push((format!("passes of {chunk}"), gpu.eval(fx.tokens).unwrap()));
    }
    gpu.reset();
    gpu.set_chunk(256).unwrap();
    gpu.eval(&fx.tokens[..9]).unwrap();
    gpu.eval(&fx.tokens[9..10]).unwrap();
    gpu.eval(&fx.tokens[10..150]).unwrap();
    runs.push(("calls of 9+1+140+67".into(), gpu.eval(&fx.tokens[150..]).unwrap()));

    eprintln!("\n--- {} ({} tokens): evaluation modes vs token-by-token (exact f32 linears)", fx.name, fx.tokens.len());
    for (name, l) in &runs {
        let d = logit_diff(l, &step, 20);
        eprintln!("{name:<22} {d}");
        // passes of 3 tokens stay on the exact kernels
        let (top1, max, logit) = if name == "passes of 3" { (1e-3, 5e-3, 1e-2) } else { (5e-3, 3e-2, 5e-2) };
        assert!(d.argmax_same && d.overlap >= 18, "{name}: {d}");
        assert!(d.top1 < top1 && d.max < max && d.max_logit < logit, "{name}: {d}");
    }
}

/// snapshot -> eval -> restore -> eval reproduces the logits bit for bit;
/// restore -> another continuation equals a fresh evaluation of that sequence.
#[test]
fn snapshot_restore() {
    let Some(c) = ctx() else { return };
    let mut gpu = lock(c);
    let (prefix, rest) = CHAT_LONG.tokens.split_at(120);
    let other = PLAIN_TEXT.tokens;

    gpu.eval(prefix).unwrap();
    let held0 = gpu.backend().allocated_bytes();
    let snap = gpu.snapshot().unwrap();
    let held1 = gpu.backend().allocated_bytes();
    eprintln!("\nsnapshot at position {}: {} bytes planned, {} bytes allocated", prefix.len(), gpu.bytes_per_snapshot(), held1 - held0);
    assert_eq!(held1 - held0, gpu.bytes_per_snapshot());
    let first = gpu.eval(rest).unwrap();
    assert_eq!(gpu.n_past(), 217);

    gpu.restore(snap).unwrap();
    assert_eq!(gpu.n_past(), 120);
    let again = gpu.eval(rest).unwrap();
    assert_eq!(first, again, "restore + same tokens must reproduce the logits exactly");

    // token by token after the restore: same result up to the batch regime's rounding
    gpu.restore(snap).unwrap();
    let mut step = Vec::new();
    for &t in rest {
        step = gpu.eval(&[t]).unwrap();
    }
    let d = logit_diff(&step, &first, 20);
    eprintln!("restore, then the same 97 tokens one at a time vs as a batch: {d}");
    assert!(d.argmax_same && d.top1 < 5e-3 && d.max < 3e-2, "{d}");

    // a different continuation from the snapshot ...
    gpu.restore(snap).unwrap();
    let forked = gpu.eval(other).unwrap();
    assert_eq!(gpu.n_past(), 120 + other.len());
    // ... equals evaluating prefix + other from scratch, split the same way
    gpu.reset();
    gpu.eval(prefix).unwrap();
    let fresh = gpu.eval(other).unwrap();
    assert_eq!(forked, fresh, "restored fork must equal a fresh evaluation");
    // ... and the CPU reference
    let seq: Vec<u32> = prefix.iter().chain(other).copied().collect();
    let want = c.cpu.eval(&mut c.cpu.new_state(), &seq);
    let d = logit_diff(&forked, &want, 20);
    eprintln!("restore, then a different continuation (23 tokens) vs CPU reference of the whole sequence: {d}");
    assert!(d.argmax_same && d.overlap >= 18 && d.top1 < 5e-3 && d.max < 3e-2, "{d}");

    // after the reset + re-evaluation of the same prefix the snapshot is still valid
    gpu.restore(snap).unwrap();
    let again = gpu.eval(rest).unwrap();
    assert_eq!(first, again);
    // (compared with the bytes held right before the drop, not with `held0`:
    // the backend grows its scratch buffers on first use of a kernel, and the
    // token-by-token passes above were the first to need the per-query
    // attention's partial records)
    let held2 = gpu.backend().allocated_bytes();
    gpu.drop_snapshot(snap);
    assert_eq!(held2 - gpu.backend().allocated_bytes(), gpu.bytes_per_snapshot(), "dropping the snapshot returns its memory");
}

/// Greedy generation from a chat prompt: sensible text, and the same tokens
/// as the CPU reference for the first several steps.
#[test]
fn greedy_generation_matches_cpu() {
    let Some(c) = ctx() else { return };
    let mut gpu = lock(c);
    let prompt = c.tok.encode("<|im_start|>user\nWhat is the capital of France? Answer in one sentence, then name two famous landmarks there.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    let n_gpu = 60;
    let n_cpu = 10;

    let t0 = std::time::Instant::now();
    let mut logits = gpu.eval(&prompt).unwrap();
    let mut ids = Vec::new();
    while ids.len() < n_gpu {
        let id = argmax(&logits);
        if c.tok.is_eog(id) {
            break;
        }
        ids.push(id);
        logits = gpu.eval(&[id]).unwrap();
    }
    let text = String::from_utf8_lossy(&c.tok.decode(&ids)).into_owned();
    eprintln!("\nGPU greedy, {} prompt tokens + {} generated in {:.2} s:\n{text}", prompt.len(), ids.len(), t0.elapsed().as_secs_f64());
    assert!(text.contains("Paris"), "generated text does not answer the question: {text:?}");

    let mut state = c.cpu.new_state();
    let mut logits = c.cpu.eval(&mut state, &prompt);
    let mut cpu_ids = Vec::new();
    for _ in 0..n_cpu.min(ids.len()) {
        let id = argmax(&logits);
        cpu_ids.push(id);
        logits = c.cpu.eval(&mut state, &[id]);
    }
    eprintln!("CPU greedy, first {} tokens: {:?}", cpu_ids.len(), String::from_utf8_lossy(&c.tok.decode(&cpu_ids)));
    assert_eq!(&ids[..cpu_ids.len()], &cpu_ids[..], "GPU and CPU greedy tokens differ");
}

/// All four fixtures as one batch against the original server's top-20.
#[test]
fn matches_original_server_fixtures() {
    let Some(c) = ctx() else { return };
    let mut gpu = lock(c);
    for fx in [&ONE_TOKEN, &CHAT_SHORT, &PLAIN_TEXT, &CHAT_LONG] {
        gpu.reset();
        let logits = gpu.eval(fx.tokens).unwrap();
        check_fixture(fx, &logits, "one batch");
    }
}
