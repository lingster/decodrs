//! The scheduler over the device adapter (`GpuBatch`): every request
//! generates the tokens it generates alone, whatever else is in flight.
//!
//! Plain `cargo test` runs this on a tiny random model on the scalar CPU
//! backend, where the scheduler's output must also equal the single-stream
//! `Session` over `GpuModel`. With `DECODRS_MODEL=<gguf>` and an NVIDIA
//! device the same property is checked on the real model and kernels.

mod common;
#[path = "../../decodrs-model/tests/common/mod.rs"]
#[allow(dead_code, unused_imports)]
mod tiny;

use std::sync::Arc;

use decodrs_api::{Forward, GenParams, StopReason};
use decodrs_engine::{CacheConfig, Session};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::Backend;
use decodrs_model::{BatchOptions, GpuModel, GpuOptions};
use decodrs_sched::{GpuBatch, SchedConfig, Scheduler, VirtualClock};
use common::{sink, Handle, Xs};

struct Req {
    arrive: usize,
    prompt: Vec<u32>,
    params: GenParams,
}

fn run<B: Backend + Send>(fwd: &mut GpuBatch<B>, cfg: &SchedConfig, eog: u32, reqs: &[Req]) -> Vec<(Vec<u32>, StopReason)> {
    use decodrs_sched::BatchForward;
    let mut s = Scheduler::new(fwd.caps(), cfg.clone(), Arc::new(move |t| t == eog), Arc::new(VirtualClock::default()));
    let mut handles: Vec<Option<Handle>> = reqs.iter().map(|_| None).collect();
    let mut step = 0usize;
    loop {
        for (i, r) in reqs.iter().enumerate() {
            if r.arrive == step {
                let (sk, h) = sink(None);
                s.submit(r.prompt.clone(), r.params.clone(), sk).expect("submit");
                handles[i] = Some(h);
            }
        }
        s.step(fwd);
        step += 1;
        if step > reqs.iter().map(|r| r.arrive).max().unwrap() && s.is_idle() {
            break;
        }
        assert!(step < 100_000, "the scheduler does not finish");
    }
    s.clear_cache(fwd);
    handles.into_iter().map(|h| h.unwrap()).map(|h| (h.tokens(), h.reason())).collect()
}

/// Requests with shared prefixes, bursts and returning sessions.
fn workload(rng: &mut Xs, n_vocab: u32, n_req: usize, sys_len: usize, max_prompt: usize, max_gen: usize) -> Vec<Req> {
    let tok = |rng: &mut Xs| 1 + rng.below(n_vocab as u64 - 1) as u32;
    let system: Vec<u32> = (0..sys_len).map(|_| tok(rng)).collect();
    let mut reqs: Vec<Req> = Vec::new();
    let mut arrive = 0usize;
    for i in 0..n_req {
        if rng.chance(50) {
            arrive += rng.range(1, 12) as usize;
        }
        let mut prompt = if i > 0 && rng.chance(25) {
            reqs[rng.below(i as u64) as usize].prompt.clone() // a returning session: an earlier prompt plus more
        } else if rng.chance(80) {
            system.clone()
        } else {
            Vec::new()
        };
        let extra = rng.range(1, (max_prompt - prompt.len().min(max_prompt - 1)) as u64) as usize;
        prompt.extend((0..extra).map(|_| tok(rng)));
        prompt.truncate(max_prompt);
        let temperature = if rng.chance(60) { 0.0 } else { 0.7 };
        let params = GenParams { max_tokens: rng.range(1, max_gen as u64) as usize, temperature, top_k: rng.pick(&[0usize, 8]), seed: Some(rng.next()), cache_prompt: rng.chance(90), draft: false, ..Default::default() };
        reqs.push(Req { arrive, prompt, params });
    }
    reqs
}

fn check<B: Backend + Send>(mk: &dyn Fn() -> GpuBatch<B>, cfg: &SchedConfig, eog: u32, reqs: &[Req], what: &str) -> Vec<(Vec<u32>, StopReason)> {
    let mut fwd = mk();
    let together = run(&mut fwd, cfg, eog, reqs);
    for (i, r) in reqs.iter().enumerate() {
        let alone = run(&mut fwd, cfg, eog, &[Req { arrive: 0, prompt: r.prompt.clone(), params: GenParams { cache_prompt: false, ..r.params.clone() } }]);
        assert_eq!(together[i], alone[0], "{what}: request {i} ({} prompt tokens, arrives at step {})", r.prompt.len(), r.arrive);
    }
    together
}

#[test]
fn scheduler_on_the_cpu_backend_equals_requests_alone_and_the_single_stream_session() {
    let file = tiny::TempModel(tiny::ternary_model_folded(411));
    let load = |n_ctx: usize| GpuModel::load_with(&file.0, CpuBackend::new(), GpuOptions { chunk: 8, mtp: false, rope_ctx: 128, ..GpuOptions::new(n_ctx) }).unwrap();
    let mk = || {
        let mut m = load(8);
        let probe = m.batch_new(BatchOptions { n_ctx: 128, page_rows: 16, max_rows: 24, max_seqs: 6, budget_bytes: 1 << 30, shared_attention: false }).unwrap();
        let lay = probe.layout();
        m.batch_free(probe);
        // room for about three sequences and a few checkpoints: admission and eviction get exercised
        GpuBatch::new(m, BatchOptions { n_ctx: 128, page_rows: 16, max_rows: 24, max_seqs: 6, budget_bytes: 7 * lay.state_bytes + 30 * lay.page_bytes, shared_attention: false }).unwrap()
    };
    let eog = 0u32;
    let cfg = SchedConfig { prefill_chunk: 8, row_cap: 24, mixed_row_cap: 12, max_live: 6, snapshot_interval: 32, tail_window: 8, min_finish_save: 4, branch_min_gain: 8, decode_reserve: 16, check_invariants: true, ..Default::default() };
    for seed in 0..3u64 {
        let mut rng = Xs::new(900 + seed);
        let reqs = workload(&mut rng, tiny::N_VOCAB as u32, 10, 21, 70, 20);
        let got = check(&mk, &cfg, eog, &reqs, &format!("cpu seed {seed}"));
        // the single-stream engine on the same backend gives the same tokens
        for (i, r) in reqs.iter().enumerate() {
            let mut s = Session::new(Box::new(load(128)) as Box<dyn Forward>, CacheConfig { max_snapshots: 0, ..Default::default() }, vec![eog]);
            let mut out = Vec::new();
            let (_, reason) = s.generate(&r.prompt, &GenParams { cache_prompt: false, ..r.params.clone() }, &|t| t == eog, &mut |t| {
                out.push(t);
                true
            }).unwrap();
            assert_eq!((out, reason), got[i], "seed {seed}: request {i} against the single-stream session");
        }
    }
}

/// The real model on the real kernels: six subagents on a shared prefix.
#[test]
fn scheduler_on_the_device_equals_requests_alone() {
    let Ok(path) = std::env::var("DECODRS_MODEL") else {
        eprintln!("DECODRS_MODEL not set: skipped");
        return;
    };
    if decodrs_gpu::nv::NvBackend::new().is_err() {
        eprintln!("no NVIDIA device: skipped");
        return;
    }
    for shared in [false, true] {
    let mk = || {
        let m = GpuModel::load_with(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), GpuOptions { mtp: false, rope_ctx: 4096, ..GpuOptions::new(16) }).unwrap();
        GpuBatch::new(m, BatchOptions { n_ctx: 4096, page_rows: 256, max_rows: 256, max_seqs: 8, budget_bytes: 4 << 30, shared_attention: shared }).unwrap()
    };
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(&path)).unwrap();
    let (tok, _) = decodrs_engine::tokenizer_from_gguf(&g).unwrap();
    let eog = tok.eog_ids()[0];
    let cfg = SchedConfig { check_invariants: true, ..Default::default() };
    let mut rng = Xs::new(77);
    // the shared prefix spans more than two attention chunks
    let reqs = workload(&mut rng, 60_000, 8, 2300, 2900, 24);
    let got = check(&mk, &cfg, eog, &reqs, if shared { "device, shared attention" } else { "device" });
    assert!(got.iter().any(|(t, _)| t.len() > 4));
    }
}
