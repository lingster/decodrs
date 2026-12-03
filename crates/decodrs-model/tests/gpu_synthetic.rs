//! The device forward pass (`GpuModel`) on tiny random models, checked
//! against the CPU reference (`CpuModel`). Runs in plain `cargo test`: the
//! backend is `decodrs_gpu`'s scalar CPU implementation, i.e. the same model
//! code a GPU runs, composed from the oracle ops. If an NVIDIA device is
//! present the same checks also run on it (tiny shapes, both linear regimes).

mod common;

use decodrs_api::Forward;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::{NvBackend, NvOptions};
use decodrs_gpu::Backend;
use decodrs_model::{mem_plan, CpuModel, GpuModel, GpuOptions, Hparams};
use common::*;

fn opts(n_ctx: usize, chunk: usize) -> GpuOptions {
    GpuOptions { chunk, ..GpuOptions::new(n_ctx) }
}

/// Every checkpoint of every layer, and the logits, against the reference.
///
/// `tol_max` bounds `max|d| / rms` and `tol_rms` bounds `rms(d) / rms` of every
/// checkpoint, `tol_logit` the largest logit difference.
fn check_traces<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, tol_max: f64, tol_rms: f64, tol_logit: f32) {
    for (path, kind) in [(ternary_model(101), "plain"), (ternary_model_folded(102), "folded")] {
        let file = TempModel(path);
        let cpu = CpuModel::load(&file.0).unwrap();
        for n_tok in [1usize, 3, 13] {
            let toks = tokens(n_tok, 7 + n_tok as u64);
            let mut gpu = GpuModel::load_with(&file.0, mk(), opts(32, 16)).unwrap();
            let mut seen = 0usize;
            let (stats, cl, gl) = diff_traces(&cpu, &mut cpu.new_state(), &toks, |sink| gpu.eval_traced(&toks, sink).unwrap(), |l, name, max_rel, rms_rel| {
                seen += 1;
                if std::env::var_os("DECODRS_TRACE_VERBOSE").is_some() {
                    eprintln!("  {what} {kind} n_tok={n_tok} {l:?} {name:<22} max|d|/rms {max_rel:.2e} rms(d)/rms {rms_rel:.2e}");
                }
            });
            // 12 checkpoints per gdn layer (conv_output_raw is CPU only), 10 per
            // attention layer, 5 per FFN, plus input_embed / result_norm / result_output
            assert_eq!(seen, 6 * 12 + 2 * 10 + 8 * 5 + 3, "{what} {kind}: checkpoints");
            let worst = stats.iter().fold(0f64, |a, s| a.max(s.max_rel));
            let worst_rms = stats.iter().fold(0f64, |a, s| a.max(s.rms_rel));
            let at = stats.iter().find(|s| s.max_rel == worst).unwrap();
            eprintln!(
                "{what} {kind} n_tok={n_tok}: worst checkpoint {} (layer {:?}) max|d|/rms {worst:.2e}, worst rms(d)/rms {worst_rms:.2e}; logits: {}",
                at.name,
                at.max_rel_layer,
                logit_diff(&gl, &cl, 5)
            );
            assert!(worst < tol_max, "{what} {kind} n_tok={n_tok}: {} differs by {worst:.3e} x rms at layer {:?}", at.name, at.max_rel_layer);
            assert!(worst_rms < tol_rms, "{what} {kind} n_tok={n_tok}: rms difference {worst_rms:.3e} x rms");
            assert_eq!(gpu.n_past(), n_tok);
            let spread = cl.iter().cloned().fold(f32::MIN, f32::max) - cl.iter().cloned().fold(f32::MAX, f32::min);
            assert!(spread > 0.05, "degenerate logits (spread {spread})");
            assert!(max_abs_diff(&gl, &cl) < tol_logit, "{what} {kind}: logits differ by {}", max_abs_diff(&gl, &cl));
            // a trace runs the primitive ops, a plain eval the fused ones: same result
            let mut plain = GpuModel::load_with(&file.0, mk(), opts(32, 16)).unwrap();
            let pl = plain.eval(&toks).unwrap();
            assert!(max_abs_diff(&pl, &gl) < tol_logit, "{what} {kind} n_tok={n_tok}: fused and traced evaluation differ by {}", max_abs_diff(&pl, &gl));
            assert!(max_abs_diff(&pl, &cl) < tol_logit, "{what} {kind} n_tok={n_tok}: fused logits differ by {}", max_abs_diff(&pl, &cl));
        }
    }
}

/// One batch, token by token, uneven calls and internal chunking agree, and
/// all agree with the reference.
fn check_stepwise<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, tol: f32) {
    let file = TempModel(ternary_model_folded(103));
    let cpu = CpuModel::load(&file.0).unwrap();
    let toks = tokens(21, 31);
    let want = cpu.eval(&mut cpu.new_state(), &toks);

    let mut batch = GpuModel::load_with(&file.0, mk(), opts(32, 32)).unwrap();
    let l_batch = batch.eval(&toks).unwrap();

    let mut step = GpuModel::load_with(&file.0, mk(), opts(32, 32)).unwrap();
    let mut l_step = Vec::new();
    for &t in &toks {
        l_step = step.eval(&[t]).unwrap();
    }
    assert_eq!(step.n_past(), toks.len());

    // internal chunks of 4 (so 4+4+4+4+4+1), and uneven external calls on top
    let mut chunked = GpuModel::load_with(&file.0, mk(), opts(32, 4)).unwrap();
    let l_chunk = chunked.eval(&toks).unwrap();
    let mut uneven = GpuModel::load_with(&file.0, mk(), opts(32, 4)).unwrap();
    uneven.eval(&toks[..2]).unwrap();
    uneven.eval(&toks[2..9]).unwrap();
    let l_uneven = uneven.eval(&toks[9..]).unwrap();

    for (name, l) in [("batch", &l_batch), ("stepwise", &l_step), ("chunks of 4", &l_chunk), ("uneven calls", &l_uneven)] {
        let d = max_abs_diff(l, &want);
        eprintln!("{what} {name:<12} vs CPU reference: max |dlogit| {d:.2e}");
        assert!(d < tol, "{what}: {name} logits differ from the reference by {d}");
    }
}

fn check_snapshots<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, tol: f32) {
    let file = TempModel(ternary_model_folded(104));
    let cpu = CpuModel::load(&file.0).unwrap();
    let toks = tokens(18, 41);
    let other = tokens(5, 43);
    let mut m = GpuModel::load_with(&file.0, mk(), opts(24, 8)).unwrap();

    m.eval(&toks[..7]).unwrap();
    let snap = m.snapshot().unwrap();
    assert_eq!(m.n_snapshots(), 1);
    let first = m.eval(&toks[7..]).unwrap();
    assert_eq!(m.n_past(), 18);

    // restore -> the same continuation reproduces the same logits exactly
    m.restore(snap).unwrap();
    assert_eq!(m.n_past(), 7);
    let again = m.eval(&toks[7..]).unwrap();
    assert_eq!(first, again, "{what}: restore + same tokens must be bit-identical");

    // restore -> a different continuation matches a fresh evaluation of prefix + other
    m.restore(snap).unwrap();
    let forked = m.eval(&other).unwrap();
    let seq: Vec<u32> = toks[..7].iter().chain(&other).copied().collect();
    let want = cpu.eval(&mut cpu.new_state(), &seq);
    let d = max_abs_diff(&forked, &want);
    assert!(d < tol, "{what}: restored fork differs from the reference by {d}");

    // the snapshot stays valid and can be restored repeatedly; a second,
    // later snapshot coexists
    m.restore(snap).unwrap();
    m.eval(&toks[7..12]).unwrap();
    let snap2 = m.snapshot().unwrap();
    m.eval(&toks[12..]).unwrap();
    m.restore(snap2).unwrap();
    assert_eq!(m.n_past(), 12);
    // (split differently than `first` was, so batches round differently on a GPU)
    let l = m.eval(&toks[12..]).unwrap();
    assert!(max_abs_diff(&l, &first) < tol, "{what}: second snapshot");

    // reset forgets the sequence but keeps snapshots
    m.reset();
    assert_eq!((m.n_past(), m.n_snapshots()), (0, 2));
    let fresh = m.eval(&toks).unwrap();
    let want = cpu.eval(&mut cpu.new_state(), &toks);
    assert!(max_abs_diff(&fresh, &want) < tol, "{what}: eval after reset");
    // ... the same tokens were re-evaluated, so both snapshots are still good
    m.restore(snap2).unwrap();
    let l = m.eval(&toks[12..]).unwrap();
    assert!(max_abs_diff(&l, &first) < tol);

    // evaluating *other* tokens below a snapshot's position makes it stale
    m.reset();
    m.eval(&toks[..9]).unwrap(); // same as snap (7) and the first 9 of snap2 (12)
    m.eval(&other[..1]).unwrap(); // position 9 now differs from snap2's token
    assert!(m.restore(snap2).unwrap_err().contains("stale"));
    m.restore(snap).unwrap();
    assert_eq!(m.n_past(), 7);
    m.drop_snapshot(snap);
    m.drop_snapshot(snap2);
    assert_eq!(m.n_snapshots(), 0);
    assert!(m.restore(snap).is_err());

    // errors: context overflow, bad token, empty input; the state survives them
    let past = m.n_past();
    assert!(m.eval(&tokens(18, 1)).unwrap_err().contains("n_ctx"));
    assert!(m.eval(&[N_VOCAB as u32]).unwrap_err().contains("out of range"));
    assert!(m.eval(&[]).is_err());
    assert_eq!(m.n_past(), past);
    let l = m.eval(&toks[7..]).unwrap();
    assert!(max_abs_diff(&l, &first) < tol);
}

// The oracle backend accumulates in f64 where the reference uses f32 and
// keeps K/V in f16 (5e-4 relative), which a random network amplifies a
// little: the observed worst checkpoint is 9e-3 x rms at its largest element,
// 1e-3 x rms overall, 5e-4 in the logits.
const EXACT: (f64, f64, f32) = (4e-2, 5e-3, 5e-3);

#[test]
fn cpu_backend_matches_reference_at_every_checkpoint() {
    check_traces(&CpuBackend::new, "cpu backend", EXACT.0, EXACT.1, EXACT.2);
}

#[test]
fn cpu_backend_stepwise_chunked_and_batch_agree() {
    check_stepwise(&CpuBackend::new, "cpu backend", 2e-2);
}

#[test]
fn cpu_backend_snapshot_restore_reset() {
    check_snapshots(&CpuBackend::new, "cpu backend", 2e-2);
}

/// The plan is what gets allocated, and an impossible plan is refused.
#[test]
fn memory_plan() {
    let file = TempModel(ternary_model(105));
    let g = decodrs_gguf::GgufFile::open(&file.0).unwrap();
    let hp = Hparams::from_gguf(&g).unwrap();
    let plan = mem_plan(&g, &hp, 16);
    // 6 gdn layers x (conv 3 x 512 + delta memory 4 x 64 x 64) f32
    assert_eq!(plan.state, 6 * (3 * CONV_DIM + GDN_NV * GDN_D * GDN_D) * 4);
    assert_eq!(plan.per_snapshot(), plan.state);
    // 2 attention layers x (K + V) x 128 f16, + 16 cos/sin f32
    assert_eq!(plan.per_ctx_token, 2 * 2 * KV_W * 2 + N_ROT * 4);
    assert_eq!(plan.total(100) - plan.total(0), 100 * plan.per_ctx_token);
    let free = plan.total(0) + 1000 * plan.per_ctx_token + 3 * plan.state + 12345;
    assert_eq!(plan.max_ctx(free, 12345, 3), 1000);
    assert_eq!(plan.max_ctx(1000, 0, 0), 0);

    let m = GpuModel::load(&file.0, CpuBackend::new(), 100).unwrap();
    assert_eq!(m.mem_plan(), &plan_for(&file, 256));
    assert_eq!((m.n_ctx(), m.n_vocab(), m.n_past()), (100, N_VOCAB, 0));
    assert_eq!((m.bytes_per_ctx_token(), m.bytes_per_snapshot()), (plan.per_ctx_token, plan.state));
    // every trunk tensor was uploaded (the plan counts the directory, the report counts uploads)
    assert_eq!(m.load_report().weights, plan.weights);
}

fn plan_for(file: &TempModel, chunk: usize) -> decodrs_model::MemPlan {
    let g = decodrs_gguf::GgufFile::open(&file.0).unwrap();
    mem_plan(&g, &Hparams::from_gguf(&g).unwrap(), chunk)
}

#[test]
fn model_is_send() {
    fn check<T: Send>() {}
    check::<GpuModel<CpuBackend>>();
    check::<GpuModel<NvBackend>>();
}

// ---- the same checks on the NVIDIA backend, when there is one ---------------
//
// Chunks of 1..=3 tokens use the exact mat-vec kernel, larger ones the
// tensor-core kernel with f16 activations; the tiny shapes here exercise the
// kernels' edge handling (one 128-column block, 32 rows) inside a real model.

/// `exact`: never switch to the f16 tensor-core kernel.
fn nv(exact: bool) -> Option<Box<dyn Fn() -> NvBackend>> {
    NvBackend::try_new()?;
    Some(Box::new(move || {
        let mut o = NvOptions::default();
        if exact {
            o.mma_min_tokens = usize::MAX;
        }
        NvBackend::with_options(o).expect("NVIDIA backend")
    }))
}

/// Exact kernels at every batch size: as tight as the oracle backend.
#[test]
fn nv_backend_exact_linears() {
    let Some(mk) = nv(true) else { return };
    check_traces(&*mk, "nv backend (exact)", EXACT.0, EXACT.1, EXACT.2);
    check_stepwise(&*mk, "nv backend (exact)", 2e-2);
    check_snapshots(&*mk, "nv backend (exact)", 2e-2);
}

/// Default regime switch. Batches of >= 4 tokens round every linear's input
/// to f16 (2e-4 relative per linear); the random 8-layer network grows that
/// to 1e-2 x rms (0.13 x rms at the worst single element, in the gated-norm
/// output where a head's RMS is small), 6e-3 in the logits.
#[test]
fn nv_backend_default_regimes() {
    let Some(mk) = nv(false) else { return };
    check_traces(&*mk, "nv backend", 0.6, 5e-2, 5e-2);
    check_stepwise(&*mk, "nv backend", 5e-2);
    check_snapshots(&*mk, "nv backend", 5e-2);
}
