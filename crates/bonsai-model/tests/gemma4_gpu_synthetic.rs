//! The Gemma 4 device forward pass (`Gemma4Gpu`) on tiny random `gemma4`
//! models (`common/gemma.rs`: both layer kinds, a 5-token window, K-quant /
//! F16 / F32 weights), checked against the CPU reference (`Gemma4Model`).
//! Runs in plain `cargo test` on `bonsai_gpu`'s scalar CPU backend: the same
//! model code a GPU runs, composed from the oracle ops. If an NVIDIA device
//! is present the same checks also run on it (run those under the GPU lock).
//!
//! The reference keeps K/V in f16 here (`set_kv_f16`), like the device, so
//! the two differ only in summation order / f64-vs-f32 accumulation and the
//! comparison is tight.

mod common;

use bonsai_api::{Forward, Logits};
use bonsai_gpu::cpu::CpuBackend;
use bonsai_gpu::nv::{NvBackend, NvOptions};
use bonsai_gpu::Backend;
use bonsai_model::gemma4::{gemma4_mem_plan, Gemma4Gpu, Gemma4GpuOptions, Gemma4Hparams, Gemma4Model};
use common::gemma::*;
use common::{logit_diff, max_abs_diff, rel_err, TempModel};

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed * 97) >> 7) % G_VOCAB as u32).collect()
}

fn opts(n_ctx: usize, chunk: usize) -> Gemma4GpuOptions {
    Gemma4GpuOptions { chunk, ..Gemma4GpuOptions::new(n_ctx) }
}

fn reference(file: &TempModel) -> Gemma4Model {
    let mut m = Gemma4Model::load(&file.0).unwrap();
    m.set_kv_f16(true);
    m
}

type Item = (Option<usize>, &'static str, usize, Vec<f32>);

/// Every checkpoint of every layer, and the logits, against the reference,
/// for both the fused and the primitive op sequences.
///
/// `tol_max` bounds `max|d| / rms` and `tol_rms` bounds `rms(d) / rms` of
/// every checkpoint, `tol_logit` the largest logit difference.
fn check_traces<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, sizes: &[usize], tol_max: f64, tol_rms: f64, tol_logit: f32) {
    let file = TempModel(gemma_model(201));
    let cpu = reference(&file);
    for &n_tok in sizes {
        let t = toks(n_tok, 7 + n_tok as u32);
        let mut want: Vec<Item> = Vec::new();
        let cl = cpu.eval_traced(&mut cpu.new_state(), &t, &mut |it| want.push((it.layer, it.name, it.n_tokens, it.data.to_vec())));
        let mut gpu = Gemma4Gpu::load_with(&file.0, mk(), opts(n_tok.max(8), n_tok)).unwrap();
        let (mut i, mut worst, mut worst_rms, mut at) = (0usize, 0f64, 0f64, (None, ""));
        let gl = gpu
            .eval_traced(&t, &mut |it| {
                let (layer, name, n, data) = &want[i];
                assert_eq!((it.layer, it.name, it.n_tokens), (*layer, *name, *n), "{what}: checkpoint {i}");
                assert_eq!(it.data.len(), data.len(), "{what}: {layer:?} {name} width");
                let (max_rel, rms_rel) = rel_err(it.data, data);
                if std::env::var_os("BONSAI_TRACE_VERBOSE").is_some() {
                    eprintln!("  {what} n_tok={n_tok} {layer:?} {name:<16} max|d|/rms {max_rel:.2e} rms(d)/rms {rms_rel:.2e}");
                }
                if max_rel > worst {
                    (worst, at) = (max_rel, (*layer, *name));
                }
                worst_rms = worst_rms.max(rms_rel);
                i += 1;
            })
            .unwrap();
        // 18 checkpoints per layer, plus inp_scaled / result_norm / result_output
        assert_eq!((i, want.len()), (6 * 18 + 3, 6 * 18 + 3), "{what}: checkpoints");
        eprintln!("{what} n_tok={n_tok}: worst checkpoint {} (layer {:?}) max|d|/rms {worst:.2e}, worst rms(d)/rms {worst_rms:.2e}; logits: {}", at.1, at.0, logit_diff(&gl, &cl, 5));
        assert!(worst < tol_max, "{what} n_tok={n_tok}: {} differs by {worst:.3e} x rms at layer {:?}", at.1, at.0);
        assert!(worst_rms < tol_rms, "{what} n_tok={n_tok}: rms difference {worst_rms:.3e} x rms");
        assert_eq!(gpu.n_past(), n_tok);
        let spread = cl.iter().cloned().fold(f32::MIN, f32::max) - cl.iter().cloned().fold(f32::MAX, f32::min);
        assert!(spread > 0.05, "degenerate logits (spread {spread})");
        assert!(max_abs_diff(&gl, &cl) < tol_logit, "{what}: logits differ by {}", max_abs_diff(&gl, &cl));
        // a trace runs the primitive ops; so does `fused: false`; a plain eval the fused ones
        for fused in [true, false] {
            let mut plain = Gemma4Gpu::load_with(&file.0, mk(), Gemma4GpuOptions { fused, ..opts(n_tok.max(8), n_tok) }).unwrap();
            let pl = plain.eval(&t).unwrap();
            assert!(max_abs_diff(&pl, &gl) < tol_logit, "{what} n_tok={n_tok} fused={fused}: plain and traced evaluation differ by {}", max_abs_diff(&pl, &gl));
            assert!(max_abs_diff(&pl, &cl) < tol_logit, "{what} n_tok={n_tok} fused={fused}: logits differ by {}", max_abs_diff(&pl, &cl));
        }
    }
}

/// One batch, token by token, internal passes and uneven calls agree with
/// the reference, with pass boundaries inside and across the 5-token
/// window and a sliding-window cache (8 rows) that is compacted many times.
fn check_stepwise<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, tol: f32) {
    let file = TempModel(gemma_model(203));
    let cpu = reference(&file);
    let t = toks(23, 31);
    let want = cpu.eval(&mut cpu.new_state(), &t);

    let mut batch = Gemma4Gpu::load_with(&file.0, mk(), opts(32, 32)).unwrap();
    let l_batch = batch.eval(&t).unwrap();
    assert_eq!(batch.swa_window(), (32, 0), "{what}: n_ctx <= window + chunk is a full-length cache");
    assert_eq!(batch.compactions(), 0);

    // one token at a time: 4 + 1 = 5 rows, compacted at every step past the window
    let mut step = Gemma4Gpu::load_with(&file.0, mk(), opts(32, 1)).unwrap();
    let mut l_step = Vec::new();
    for &tok in &t {
        l_step = step.eval(&[tok]).unwrap();
    }
    assert_eq!(step.n_past(), t.len());
    assert_eq!(step.swa_window(), (5, 23 - 5), "{what}: the buffer follows the window");
    assert!(step.compactions() >= 18);

    // passes of 3 (shorter than the window): 23 = 3 x 8 passes -> 3,3,...,2
    let mut chunked = Gemma4Gpu::load_with(&file.0, mk(), opts(32, 3)).unwrap();
    let l_chunk = chunked.eval(&t).unwrap();
    assert_eq!(chunked.swa_window().0, 7);
    assert!(chunked.compactions() >= 5);
    // passes of 7 (longer than the window), and uneven external calls on top
    let mut uneven = Gemma4Gpu::load_with(&file.0, mk(), opts(32, 7)).unwrap();
    uneven.eval(&t[..2]).unwrap();
    uneven.eval(&t[2..13]).unwrap();
    uneven.eval(&t[13..14]).unwrap();
    let l_uneven = uneven.eval(&t[14..]).unwrap();
    assert!(uneven.compactions() >= 2);
    // more rows than the minimum
    let mut roomy = Gemma4Gpu::load_with(&file.0, mk(), Gemma4GpuOptions { swa_rows: Some(17), ..opts(32, 3) }).unwrap();
    let l_roomy = roomy.eval(&t).unwrap();
    assert_eq!((roomy.swa_window().0, roomy.compactions()), (17, 1));

    for (name, l) in [("batch", &l_batch), ("stepwise", &l_step), ("passes of 3", &l_chunk), ("uneven calls", &l_uneven), ("17 rows", &l_roomy)] {
        let d = max_abs_diff(l, &want);
        eprintln!("{what} {name:<12} vs CPU reference: max |dlogit| {d:.2e}");
        assert!(d < tol, "{what}: {name} logits differ from the reference by {d}");
    }
}

fn check_snapshots<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, tol: f32) {
    let file = TempModel(gemma_model(204));
    let cpu = reference(&file);
    let t = toks(26, 41);
    let other = toks(6, 43);
    let eval_ref = |seq: &[u32]| cpu.eval(&mut cpu.new_state(), seq);
    // window 5, passes of 4: 8 rows per sliding-window layer
    let mut m = Gemma4Gpu::load_with(&file.0, mk(), opts(32, 4)).unwrap();

    m.eval(&t[..7]).unwrap();
    let snap = m.snapshot().unwrap();
    assert_eq!((m.n_snapshots(), m.snapshot_host_bytes()), (1, 0));
    let first = m.eval(&t[7..9]).unwrap();
    // its rows are still in the device buffer: restoring copies nothing
    m.restore(snap).unwrap();
    assert_eq!((m.n_past(), m.snapshot_host_bytes()), (7, 0));
    let again = m.eval(&t[7..9]).unwrap();
    assert_eq!(first, again, "{what}: restore + same tokens must be bit-identical");

    // run on past a compaction: the snapshot's rows leave the buffer and are detached
    let end = m.eval(&t[9..]).unwrap();
    assert!(m.compactions() > 0);
    let row = 4 * 2 * (G_KV_SWA * G_HD_SWA) * 2; // 4 sliding-window layers x (K + V) x f16
    assert_eq!(m.snapshot_host_bytes(), 4 * row, "{what}: positions 3..7 of the snapshot at 7");
    assert!(max_abs_diff(&end, &eval_ref(&t)) < tol);

    // restore the detached snapshot -> a different continuation matches a fresh evaluation
    m.restore(snap).unwrap();
    assert_eq!((m.n_past(), m.swa_window().1), (7, 3));
    let forked = m.eval(&other).unwrap();
    let seq: Vec<u32> = t[..7].iter().chain(&other).copied().collect();
    let d = max_abs_diff(&forked, &eval_ref(&seq));
    assert!(d < tol, "{what}: restored fork differs from the reference by {d}");

    // it stays valid and can be restored repeatedly; a later snapshot coexists
    m.restore(snap).unwrap();
    m.eval(&t[7..12]).unwrap();
    let snap2 = m.snapshot().unwrap();
    m.eval(&t[12..]).unwrap();
    m.restore(snap2).unwrap();
    assert_eq!(m.n_past(), 12);
    let l = m.eval(&t[12..]).unwrap();
    assert!(max_abs_diff(&l, &end) < tol, "{what}: second snapshot");
    // and going back to the older one from there
    m.restore(snap).unwrap();
    let l = m.eval(&t[7..9]).unwrap();
    assert!(max_abs_diff(&l, &first) < tol, "{what}: first snapshot after the second");

    // reset forgets the sequence but keeps snapshots
    m.reset();
    assert_eq!((m.n_past(), m.n_snapshots()), (0, 2));
    let fresh = m.eval(&t).unwrap();
    assert!(max_abs_diff(&fresh, &end) < tol, "{what}: eval after reset");
    // ... the same tokens were re-evaluated, so both snapshots are still good
    m.restore(snap2).unwrap();
    let l = m.eval(&t[12..]).unwrap();
    assert!(max_abs_diff(&l, &end) < tol);

    // a snapshot at the current position survives a compaction without a copy
    m.reset();
    m.eval(&t[..8]).unwrap();
    let here = m.snapshot().unwrap();
    let before = (m.snapshot_host_bytes(), m.compactions());
    let l8 = m.eval(&t[8..10]).unwrap();
    assert_eq!((m.snapshot_host_bytes(), m.compactions()), (before.0, before.1 + 1), "{what}: kept rows are the snapshot's rows");
    m.restore(here).unwrap();
    assert_eq!(m.eval(&t[8..10]).unwrap(), l8);
    m.drop_snapshot(here);

    // evaluating *other* tokens below a snapshot's position makes it stale
    m.reset();
    m.eval(&t[..9]).unwrap(); // same as snap (7) and the first 9 of snap2 (12)
    m.eval(&other[..1]).unwrap(); // position 9 now differs from snap2's token
    assert!(m.restore(snap2).unwrap_err().contains("stale"));
    m.restore(snap).unwrap();
    assert_eq!(m.n_past(), 7);
    m.drop_snapshot(snap);
    m.drop_snapshot(snap2);
    assert_eq!((m.n_snapshots(), m.snapshot_host_bytes()), (0, 0));
    assert!(m.restore(snap).is_err());

    // errors: context overflow, bad token, empty input; the state survives them
    let past = m.n_past();
    assert!(m.eval(&toks(26, 1)).unwrap_err().contains("n_ctx"));
    assert!(m.eval(&[G_VOCAB as u32]).unwrap_err().contains("out of range"));
    assert!(m.eval(&[]).is_err());
    assert_eq!(m.n_past(), past);
    let l = m.eval(&t[7..9]).unwrap();
    assert!(max_abs_diff(&l, &first) < tol);

    // no host budget: a snapshot whose rows leave the device goes stale instead
    let mut m = Gemma4Gpu::load_with(&file.0, mk(), Gemma4GpuOptions { snapshot_host_bytes: 0, ..opts(32, 4) }).unwrap();
    m.eval(&t[..7]).unwrap();
    let snap = m.snapshot().unwrap();
    m.eval(&t[7..]).unwrap();
    assert!(m.restore(snap).unwrap_err().contains("host budget"), "{what}");
    // a full-length cache never detaches
    let mut m = Gemma4Gpu::load_with(&file.0, mk(), Gemma4GpuOptions { swa_rows: Some(32), snapshot_host_bytes: 0, ..opts(32, 4) }).unwrap();
    m.eval(&t[..7]).unwrap();
    let snap = m.snapshot().unwrap();
    m.eval(&t[7..]).unwrap();
    m.restore(snap).unwrap();
    assert_eq!(m.compactions(), 0);
    let l = m.eval(&t[7..9]).unwrap();
    assert!(max_abs_diff(&l, &first) < tol);
}

/// `eval_k` returns a superset of the k best, with exactly the dense values.
fn check_top_k<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str) {
    let file = TempModel(gemma_model(205));
    let t = toks(9, 3);
    let mut a = Gemma4Gpu::load_with(&file.0, mk(), opts(16, 16)).unwrap();
    let mut b = Gemma4Gpu::load_with(&file.0, mk(), opts(16, 16)).unwrap();
    for (i, step) in [&t[..6], &t[6..7], &t[7..]].into_iter().enumerate() {
        let dense = a.eval(step).unwrap();
        assert!(dense.iter().all(|v| v.abs() <= G_SOFTCAP), "soft-capped");
        for k in [1usize, 5] {
            // (re-evaluating the same tokens at the same position gives the same row)
            let snap = b.snapshot().unwrap();
            let Logits::Sparse(c) = b.eval_k(step, k).unwrap() else { panic!("{what}: eval_k({k}) returned dense logits") };
            b.restore(snap).unwrap();
            b.drop_snapshot(snap);
            assert!(c.len() >= k, "{what} step {i}: {} candidates for k = {k}", c.len());
            let mut ids: Vec<u32> = c.iter().map(|x| x.0).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), c.len(), "{what}: duplicate ids");
            for &(id, v) in &c {
                assert_eq!(v, dense[id as usize], "{what} step {i}: candidate {id}");
            }
            for id in common::top_ids(&dense, k) {
                assert!(ids.contains(&id), "{what} step {i}: top-{k} id {id} missing");
            }
        }
        match b.eval_k(step, 0).unwrap() {
            Logits::Dense(l) => assert_eq!(l, dense),
            Logits::Sparse(_) => panic!("k = 0 asks for every logit"),
        }
    }
}

// The oracle backend accumulates in f64 where the reference uses f32, a
// 1e-7 difference in the projections. Both sides then round K and V to f16
// for the cache, and a value near a rounding boundary lands on different
// halves (a 5e-4 step): observed 1e-4 x rms at the worst element of layer
// 0's attention output, growing to 2e-3 x rms (2e-4 rms) by layer 5 of the
// random network, 5e-4 in the logits.
const EXACT: (f64, f64, f32) = (4e-2, 5e-3, 5e-3);

#[test]
fn cpu_backend_matches_reference_at_every_checkpoint() {
    check_traces(&CpuBackend::new, "cpu backend", &[1, 3, 13], EXACT.0, EXACT.1, EXACT.2);
}

#[test]
fn cpu_backend_stepwise_chunked_and_batch_agree() {
    check_stepwise(&CpuBackend::new, "cpu backend", EXACT.2);
}

#[test]
fn cpu_backend_snapshot_restore_reset() {
    check_snapshots(&CpuBackend::new, "cpu backend", EXACT.2);
}

#[test]
fn cpu_backend_top_k() {
    check_top_k(&CpuBackend::new, "cpu backend");
}

/// The plan is what gets allocated, and an impossible plan is refused.
#[test]
fn memory_plan() {
    let file = TempModel(gemma_model(206));
    let g = bonsai_gguf::GgufFile::open(&file.0).unwrap();
    let hp = Gemma4Hparams::from_gguf(&g).unwrap();
    let o = opts(100, 16);
    let plan = gemma4_mem_plan(&g, &hp, &o);
    // 4 sliding-window layers x (K + V) x 2 heads x 64 f16; 2 full layers x (K + V) x 128 f16
    assert_eq!(plan.swa_row, 4 * 2 * 128 * 2);
    assert_eq!(plan.per_ctx_token, 2 * 2 * 128 * 2);
    assert_eq!(plan.swa_rows, G_SWA - 1 + 16);
    // beyond window + chunk only the full layers grow
    assert_eq!(plan.total(100) - plan.total(50), 50 * plan.per_ctx_token);
    assert_eq!(plan.total(10) - plan.total(5), 5 * (plan.per_ctx_token + plan.swa_row));
    let fixed = plan.weights + plan.arena;
    assert_eq!(plan.max_ctx(fixed + plan.swa_rows * plan.swa_row + 1000 * plan.per_ctx_token + 12345, 12345), 1000);
    assert_eq!(plan.max_ctx(fixed + 7 * (plan.swa_row + plan.per_ctx_token) + 5, 0), 7);
    assert_eq!(plan.max_ctx(1000, 0), 0);
    let roomy = gemma4_mem_plan(&g, &hp, &Gemma4GpuOptions { swa_rows: Some(64), ..o.clone() });
    assert_eq!((roomy.swa_rows, roomy.swa_cache(100)), (64, 64 * plan.swa_row));

    let m = Gemma4Gpu::load_with(&file.0, CpuBackend::new(), o).unwrap();
    assert_eq!(m.mem_plan(), &plan);
    assert_eq!((m.n_ctx(), m.n_vocab(), m.n_past()), (100, G_VOCAB, 0));
    assert_eq!(m.swa_window(), (G_SWA - 1 + 16, 0));
    // every tensor was uploaded: the plan counts the directory (plus the
    // weight pool's slack), the report counts uploads
    let slack = |w: usize| w + w / 1024 + (1 << 20);
    let (rep, want) = (m.load_report().weights, plan.weights);
    assert!(slack(rep) <= want && want <= slack(rep) + 64 * 256, "plan {want}, uploaded {rep}");
}

#[test]
fn model_is_send() {
    fn check<T: Send>() {}
    check::<Gemma4Gpu<CpuBackend>>();
    check::<Gemma4Gpu<NvBackend>>();
}

// ---- the same checks on the NVIDIA backend, when there is one ---------------
//
// Passes of fewer than 32 tokens use the exact K-quant mat-vec kernels,
// larger ones the tensor-core kernel with f16 weights and activations; the
// tiny shapes here exercise the kernels' edge handling inside a real model.

/// `exact`: never switch to the f16 tensor-core kernels.
fn nv(exact: bool) -> Option<Box<dyn Fn() -> NvBackend>> {
    NvBackend::try_new()?;
    Some(Box::new(move || {
        let mut o = NvOptions::default();
        if exact {
            o.mma_min_tokens = usize::MAX;
            o.attn_mma_min_tokens = usize::MAX;
        }
        NvBackend::with_options(o).expect("NVIDIA backend")
    }))
}

/// Exact kernels at every batch size: f32 sums in another order than the
/// reference's (observed ~1e-5 x rms, see the test output).
#[test]
fn nv_backend_exact_linears() {
    let Some(mk) = nv(true) else { return };
    check_traces(&*mk, "nv backend (exact)", &[1, 3, 13, 40], EXACT.0, EXACT.1, EXACT.2);
    check_stepwise(&*mk, "nv backend (exact)", EXACT.2);
    check_snapshots(&*mk, "nv backend (exact)", EXACT.2);
    check_top_k(&*mk, "nv backend (exact)");
}

/// Default regime switch: the 40-token pass rounds every linear's weights
/// and input to f16 (3e-4 relative per linear), which the random 6-layer
/// network grows to ~1e-2 x rms.
#[test]
fn nv_backend_default_regimes() {
    let Some(mk) = nv(false) else { return };
    check_traces(&*mk, "nv backend", &[1, 13, 40], 0.6, 5e-2, 5e-2);
    check_stepwise(&*mk, "nv backend", 5e-2);
    check_snapshots(&*mk, "nv backend", 5e-2);
    check_top_k(&*mk, "nv backend");
}
