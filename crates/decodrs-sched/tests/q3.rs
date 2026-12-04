//! The scheduler over the Qwen3 adapter (`Q3Batch`, no state slots): every
//! request generates the tokens it generates alone, whatever else is in
//! flight, with shared prefixes, forks at any position, admission and
//! eviction. A tiny random `qwen3` model on the scalar CPU backend.

mod common;
#[path = "../../decodrs-model/tests/common/mod.rs"]
#[allow(dead_code, unused_imports)]
mod tiny;

use std::sync::Arc;

use decodrs_api::{GenParams, StopReason};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Qwen3Batch};
use decodrs_sched::{BatchForward, Q3Batch, SchedConfig, Scheduler, VirtualClock};
use common::{sink, Handle, Xs};

struct Req {
    arrive: usize,
    prompt: Vec<u32>,
    params: GenParams,
}

fn run(fwd: &mut dyn BatchForward, cfg: &SchedConfig, eog: u32, reqs: &[Req]) -> Vec<(Vec<u32>, StopReason)> {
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
            reqs[rng.below(i as u64) as usize].prompt.clone()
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

#[test]
fn scheduler_over_qwen3_equals_requests_alone() {
    let path = tiny::TempModel(tiny::qwen3_tiny::tiny_qwen3(77, false));
    let (n_ctx, page_rows, rows) = (128, 8, 12);
    // room for about three sequences of 60 positions: admission and eviction get exercised
    let page = 2 * tiny::qwen3_tiny::N_LAYER * page_rows * tiny::qwen3_tiny::NKV * tiny::qwen3_tiny::HD * 2;
    let opts = Q3BatchOptions { n_ctx, page_rows, max_rows: rows, max_seqs: 6, budget_bytes: 24 * page, keep_free: 0 };
    let mut fwd = Q3Batch::new(Qwen3Batch::load(&path.0, CpuBackend::new(), &opts).unwrap());
    assert_eq!(fwd.caps().state_bytes, 0);
    let eog = 0u32;
    let cfg = SchedConfig { prefill_chunk: 8, row_cap: rows, mixed_row_cap: 8, max_live: 6, snapshot_interval: 32, tail_window: 8, min_finish_save: 4, branch_min_gain: 8, decode_reserve: 16, check_invariants: true, ..Default::default() };
    for seed in 0..3u64 {
        let mut rng = Xs::new(700 + seed);
        let reqs = workload(&mut rng, tiny::qwen3_tiny::VOCAB as u32, 8, 21, 60, 16);
        let together = run(&mut fwd, &cfg, eog, &reqs);
        for (i, r) in reqs.iter().enumerate() {
            let alone = run(&mut fwd, &cfg, eog, &[Req { arrive: 0, prompt: r.prompt.clone(), params: GenParams { cache_prompt: false, ..r.params.clone() } }]);
            assert_eq!(together[i], alone[0], "seed {seed}: request {i} ({} prompt tokens, arrives at step {})", r.prompt.len(), r.arrive);
        }
        eprintln!("seed {seed}: {} requests, {} tokens generated", reqs.len(), together.iter().map(|t| t.0.len()).sum::<usize>());
    }
}

/// `ignore_eos`: generation runs to `max_tokens` through end-of-generation tokens.
#[test]
fn ignore_eos_runs_to_max_tokens() {
    let path = tiny::TempModel(tiny::qwen3_tiny::tiny_qwen3(78, false));
    let opts = Q3BatchOptions { n_ctx: 128, page_rows: 8, max_rows: 12, max_seqs: 6, budget_bytes: 16 << 20, keep_free: 0 };
    let mut fwd = Q3Batch::new(Qwen3Batch::load(&path.0, CpuBackend::new(), &opts).unwrap());
    let cfg = SchedConfig { row_cap: 12, mixed_row_cap: 8, max_live: 6, check_invariants: true, ..Default::default() };
    let prompt: Vec<u32> = (1..20).collect();
    let greedy = GenParams { max_tokens: 30, temperature: 0.0, draft: false, cache_prompt: false, ..Default::default() };
    // every token is an end-of-generation token: without ignore_eos nothing is generated
    let all_eog = |fwd: &mut dyn BatchForward, ignore: bool| {
        let mut s = Scheduler::new(fwd.caps(), cfg.clone(), Arc::new(|_| true), Arc::new(VirtualClock::default()));
        let (sk, h) = sink(None);
        s.submit(prompt.clone(), GenParams { ignore_eos: ignore, ..greedy.clone() }, sk).unwrap();
        while !s.is_idle() {
            s.step(fwd);
        }
        s.clear_cache(fwd);
        (h.tokens().len(), h.reason())
    };
    assert_eq!(all_eog(&mut fwd, false), (0, StopReason::Eos));
    assert_eq!(all_eog(&mut fwd, true), (30, StopReason::Length));
}
