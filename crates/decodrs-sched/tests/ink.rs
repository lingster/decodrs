//! The scheduler over the Inkling-2 adapter (`InkBatch`): every request
//! generates the tokens it generates alone, whatever else is in flight,
//! with shared prefixes, checkpoints, forks, admission and eviction. A tiny
//! random `inkling2_loop` model on the scalar CPU backend.

mod common;
#[path = "../../decodrs-model/tests/common/mod.rs"]
#[allow(dead_code, unused_imports)]
mod tiny;

use std::sync::Arc;

use decodrs_api::{GenParams, StopReason};
use decodrs_gguf::GgufFile;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_model::inkling::batch::{InkBatchOptions, InkLayout, InklingBatch};
use decodrs_model::inkling::InklingHparams;
use decodrs_sched::{BatchForward, InkBatch, SchedConfig, Scheduler, VirtualClock};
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
fn scheduler_over_inkling_equals_requests_alone() {
    let path = tiny::TempModel(tiny::inkling::tiny_inkling(77));
    let hp = InklingHparams::from_gguf(&GgufFile::open(&path.0).unwrap()).unwrap();
    let (n_ctx, page_rows, rows) = (128, 8, 12);
    let probe = InkLayout::new(&hp, n_ctx, page_rows, rows, rows, 6, 1 << 30).unwrap();
    // room for about three sequences and a few checkpoints: admission and eviction get exercised
    let budget = 7 * probe.state_bytes() + 30 * probe.unit_bytes;
    let opts = InkBatchOptions { n_ctx, page_rows, max_rows: rows, max_seq_rows: rows, max_seqs: 6, budget_bytes: budget, keep_free: 0 };
    let mut fwd = InkBatch::new(InklingBatch::load(&path.0, CpuBackend::new(), &opts).unwrap());
    let eog = 0u32;
    let cfg = SchedConfig { prefill_chunk: 8, row_cap: rows, mixed_row_cap: 8, max_live: 6, snapshot_interval: 32, tail_window: 8, min_finish_save: 4, branch_min_gain: 8, decode_reserve: 16, check_invariants: true, ..Default::default() };
    for seed in 0..2u64 {
        let mut rng = Xs::new(500 + seed);
        let reqs = workload(&mut rng, tiny::inkling::VOCAB as u32, 8, 21, 60, 16);
        let together = run(&mut fwd, &cfg, eog, &reqs);
        for (i, r) in reqs.iter().enumerate() {
            let alone = run(&mut fwd, &cfg, eog, &[Req { arrive: 0, prompt: r.prompt.clone(), params: GenParams { cache_prompt: false, ..r.params.clone() } }]);
            assert_eq!(together[i], alone[0], "seed {seed}: request {i} ({} prompt tokens, arrives at step {})", r.prompt.len(), r.arrive);
        }
        eprintln!("seed {seed}: {} requests, {} tokens generated", reqs.len(), together.iter().map(|t| t.0.len()).sum::<usize>());
    }
}
