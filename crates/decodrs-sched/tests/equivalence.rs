//! The central property: for any set of requests and any arrival
//! interleaving, every request's tokens equal what the same request produces
//! alone on a fresh single-sequence reference (`Session` over `FakeForward`,
//! no cache), at temperature 0 and with seeded sampling.
//!
//! Randomised over a fixed seed list: shared prefixes of varying length,
//! bursts, returning sessions (earlier prompt + earlier output + more),
//! cancellations (by callback and by flag at a pass boundary), tight memory
//! (queueing, eviction, preemption), recurrent and non-recurrent fakes, page
//! sizes, row caps, chunk sizes, draft policy.

mod common;

use decodrs_api::{GenParams, StopReason};
use decodrs_engine::{CacheConfig, Session};
use decodrs_sched::fake::{is_eog, FakeBatchForward, FakeConfig, FakeForward, FwdCall, BND, EOG};
use decodrs_sched::{BatchForward, SchedConfig, Scheduler};
use common::*;

const GEN_PREFIX: [u32; 3] = [45, 46, 47];

struct Spec {
    prompt: Option<Vec<u32>>,
    /// Returning session: (earlier request, extra tokens); the prompt is
    /// built when the earlier one is done.
    follows: Option<(usize, Vec<u32>)>,
    arrive: usize,
    /// Upper bound of the prompt length.
    bound: usize,
    params: GenParams,
    cancel_after: Option<usize>,
    cancel_at_step: Option<usize>,
}

struct Scenario {
    fake: FakeConfig,
    cfg: SchedConfig,
    specs: Vec<Spec>,
}

fn toks(r: &mut Xs, n: usize) -> Vec<u32> {
    (0..n).map(|_| r.range(2, 44) as u32).collect()
}

fn scenario(seed: u64) -> Scenario {
    let mut r = Xs::new(seed);
    let recurrent = seed.is_multiple_of(2);
    let page_size = r.pick(&[1usize, 2, 3, 4, 8, 16]);
    let n_ctx = 640;
    let max_rows = r.pick(&[3usize, 4, 8, 16, 64]);
    let n_sys = r.range(1, 3) as usize;
    let systems: Vec<Vec<u32>> = (0..n_sys)
        .map(|_| {
            let n = r.pick(&[0usize, 5, 20, 60, 120]);
            let mut v = toks(&mut r, n);
            v.push(BND);
            v
        })
        .collect();
    let n_req = r.range(3, 12) as usize;
    let mut specs: Vec<Spec> = Vec::new();
    let mut arrive = 0usize;
    let mut max_len = 0usize;
    for i in 0..n_req {
        // bursts: several requests at the same step
        if r.chance(40) {
            arrive += r.range(1, 30) as usize;
        }
        let temperature = if r.chance(50) { 0.0 } else { 0.8 };
        let params = GenParams {
            max_tokens: r.range(1, 24) as usize,
            temperature,
            top_k: r.pick(&[0usize, 5, 20]),
            top_p: r.pick(&[1.0f32, 0.9]),
            min_p: r.pick(&[0.0f32, 0.05]),
            seed: Some(r.next()),
            cache_prompt: r.chance(90),
            draft: r.chance(60),
            ..Default::default()
        };
        let cancel_after = if r.chance(15) { Some(r.range(1, 6) as usize) } else { None };
        let cancel_at_step = if r.chance(10) { Some(arrive + r.range(0, 20) as usize) } else { None };
        let follows = if i > 0 && r.chance(30) {
            let j = r.below(i as u64) as usize;
            let mut extra = vec![BND];
            let n = r.range(1, 30) as usize;
            extra.extend(toks(&mut r, n));
            extra.push(BND);
            extra.extend(GEN_PREFIX);
            Some((j, extra))
        } else {
            None
        };
        let (prompt, len) = match &follows {
            Some((j, extra)) => {
                let pj = &specs[*j];
                // earlier prompt + its output + extra
                (None, pj.bound + pj.params.max_tokens + extra.len())
            }
            None => {
                let mut p = systems[r.below(n_sys as u64) as usize].clone();
                let n = r.range(1, 40) as usize;
                p.extend(toks(&mut r, n));
                if r.chance(70) {
                    p.push(BND);
                    p.extend(GEN_PREFIX);
                }
                let l = p.len();
                (Some(p), l)
            }
        };
        max_len = max_len.max(len + params.max_tokens);
        specs.push(Spec { prompt, follows, arrive, bound: len, params, cancel_after, cancel_at_step });
    }
    assert!(max_len + 2 <= n_ctx, "scenario too long");
    let page_bytes = 10 * page_size as u64;
    let state_bytes = if recurrent { 10 * r.range(1, 40) } else { 0 };
    // every request must fit alone, with its whole output, plus a fork copy
    let min_budget = state_bytes + ((max_len + 2).div_ceil(page_size) as u64 + 1) * page_bytes;
    let budget = if r.chance(50) {
        // tight: queueing, eviction, preemption
        min_budget + r.below(3) * state_bytes.max(page_bytes) + r.below(4) * page_bytes
    } else {
        min_budget * 8
    };
    let fake = FakeConfig {
        n_vocab: 48,
        n_ctx,
        max_rows,
        page_size,
        page_bytes,
        state_bytes,
        budget_bytes: budget,
        draft_accuracy: if r.chance(70) { Some(r.range(0, 100) as u32) } else { None },
        eog_every: r.pick(&[0u64, 7, 25]),
    };
    let cfg = SchedConfig {
        prefill_chunk: r.pick(&[1usize, 3, 5, 8, 16, 64]),
        row_cap: max_rows,
        mixed_row_cap: r.range(1, 16) as usize,
        draft_below: r.range(1, 6) as usize,
        max_live: r.range(1, 6) as usize,
        snapshot_interval: r.pick(&[0usize, 16, 32, 100]),
        tail_window: 8,
        min_finish_save: r.pick(&[1usize, 4, 16]),
        branch_min_gain: r.pick(&[1usize, 4, 16]),
        max_checkpoints: r.pick(&[1usize, 2, 8, 32]),
        decode_reserve: r.pick(&[0usize, 2, 8, 64]),
        boundary: vec![EOG, BND],
        check_invariants: true,
        // last: the earlier fields draw from the stream as before
        stale_after: r.pick(&[0usize, 1, 4]),
    };
    Scenario { fake, cfg, specs }
}

struct Ran {
    stats: decodrs_sched::SchedStats,
    prompts: Vec<Vec<u32>>,
    handles: Vec<Handle>,
}

fn run(sc: &Scenario) -> Ran {
    let (mut fake, _log) = FakeBatchForward::new(sc.fake.clone());
    let mut s = Scheduler::new(fake.caps(), sc.cfg.clone(), eog_fn(), vclock());
    let n = sc.specs.len();
    let mut prompts: Vec<Option<Vec<u32>>> = sc.specs.iter().map(|s| s.prompt.clone()).collect();
    let mut handles: Vec<Option<Handle>> = vec![None; n];
    let mut step = 0usize;
    loop {
        for i in 0..n {
            if handles[i].is_some() || sc.specs[i].arrive > step {
                continue;
            }
            if let Some((j, extra)) = &sc.specs[i].follows {
                let Some(hj) = &handles[*j] else { continue };
                if !hj.done() {
                    continue;
                }
                // re-render: earlier prompt + what it generated + more
                let mut p = prompts[*j].clone().expect("earlier prompt");
                p.extend(hj.tokens());
                p.extend(extra);
                prompts[i] = Some(p);
            }
            let (sk, h) = sink(sc.specs[i].cancel_after);
            s.submit(prompts[i].clone().expect("prompt"), sc.specs[i].params.clone(), sk).expect("valid");
            handles[i] = Some(h);
        }
        for i in 0..n {
            if sc.specs[i].cancel_at_step == Some(step) {
                if let Some(h) = &handles[i] {
                    h.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        let all_in = handles.iter().all(|h| h.is_some());
        if all_in && s.is_idle() {
            break;
        }
        s.step(&mut fake);
        step += 1;
        assert!(step < 200_000, "no progress");
    }
    // no leak: drop every checkpoint, then nothing is held anywhere
    s.clear_cache(&mut fake);
    s.check().unwrap();
    assert_eq!(s.allocator().used_bytes(), 0);
    assert_eq!(fake.live(), (0, 0), "fake still holds pages / slots");
    assert_eq!(fake.open_seqs(), 0);
    Ran { stats: s.stats().clone(), prompts: prompts.into_iter().map(|p| p.expect("submitted")).collect(), handles: handles.into_iter().map(|h| h.expect("submitted")).collect() }
}

fn check_seed(seed: u64, tot: &mut [usize; 6]) -> (usize, usize) {
    let sc = scenario(seed);
    let ran = run(&sc);
    let st = &ran.stats;
    for (t, v) in tot.iter_mut().zip([st.cached_tokens, st.evictions, st.preemptions, st.prefix_waits, st.checkpoints_made, st.drafts_accepted]) {
        *t += v;
    }
    let mut cancelled_by_flag = 0;
    for (i, spec) in sc.specs.iter().enumerate() {
        let h = &ran.handles[i];
        let f = h.out.lock().unwrap().result.clone().expect("done").unwrap_or_else(|e| panic!("seed {seed} req {i}: {e}"));
        let got = h.tokens();
        let (want, reason) = reference(&sc.fake, &ran.prompts[i], &spec.params, spec.cancel_after);
        if f.reason == StopReason::Cancelled && spec.cancel_at_step.is_some() && spec.cancel_after.is_none_or(|k| got.len() < k) {
            // cancelled at a pass boundary: a prefix of the reference
            assert!(want.starts_with(&got), "seed {seed} req {i}: cancelled output is not a prefix");
            cancelled_by_flag += 1;
            continue;
        }
        assert_eq!(got, want, "seed {seed} req {i}: tokens differ (prompt {} tokens, {:?})", ran.prompts[i].len(), spec.params);
        assert_eq!(f.reason, reason, "seed {seed} req {i}: stop reason");
        assert_eq!(f.stats.completion_tokens, got.len());
        assert_eq!(f.stats.prompt_tokens, ran.prompts[i].len());
    }
    (sc.specs.len(), cancelled_by_flag)
}

pub const SEEDS: u64 = 400;

#[test]
fn every_request_matches_the_reference_alone() {
    let mut n_req = 0;
    let mut n_flag = 0;
    let mut tot = [0usize; 6];
    let only: Option<u64> = std::env::var("EQ_SEED").ok().and_then(|v| v.parse().ok());
    for seed in 0..SEEDS {
        if only.is_some_and(|o| o != seed) {
            continue;
        }
        if std::env::var("EQ_VERBOSE").is_ok() {
            eprintln!("seed {seed}");
        }
        let (a, b) = check_seed(seed, &mut tot);
        n_req += a;
        n_flag += b;
    }
    eprintln!("{SEEDS} scenarios, {n_req} requests, {n_flag} cancelled at a pass boundary");
    eprintln!("cached tokens {}, evictions {}, preemptions {}, prefix waits {}, checkpoints {}, drafts accepted {}", tot[0], tot[1], tot[2], tot[3], tot[4], tot[5]);
    // the scenarios really exercise the machinery
    assert!(tot.iter().all(|&t| t > 0), "{tot:?}");
}

// ------------------------------------------------- same passes as Session

fn fake_cfg(recurrent: bool, page_size: usize) -> FakeConfig {
    FakeConfig {
        n_vocab: 48,
        n_ctx: 4096,
        max_rows: 512,
        page_size,
        page_bytes: 10 * page_size as u64,
        state_bytes: if recurrent { 300 } else { 0 },
        budget_bytes: 1 << 20,
        draft_accuracy: Some(60),
        eog_every: 0,
    }
}

fn chat(n_sys: usize, turns: &[Vec<u32>]) -> Vec<u32> {
    let mut v: Vec<u32> = (0..n_sys as u32).map(|i| 2 + (i * 7) % 40).collect();
    v.push(BND);
    for t in turns {
        v.extend(t);
        v.push(BND);
    }
    v.extend(GEN_PREFIX);
    v
}

/// Passes `(at, n, draft)` and each prompt's output.
type Passes = (Vec<(usize, usize, bool)>, Vec<Vec<u32>>);

/// Today's `Session` on a fresh forward, as passes `(at, n, draft)`.
fn session_passes(fc: &FakeConfig, cc: &CacheConfig, prompts: &[Vec<u32>], params: &GenParams) -> Passes {
    let f = FakeForward::new(fc.clone());
    let log = f.log.clone();
    let mut s = Session::new(Box::new(f), cc.clone(), vec![EOG, BND]);
    let mut outs = Vec::new();
    for p in prompts {
        let mut out = Vec::new();
        s.generate(p, params, &is_eog, &mut |t| {
            out.push(t);
            true
        })
        .unwrap();
        outs.push(out);
    }
    let v: Vec<(usize, usize, bool)> = log.lock().unwrap().iter().map(|c| match *c {
        FwdCall::Eval { at, n, draft } => (at, n, draft),
    }).collect();
    (v, outs)
}

fn sched_passes(fc: &FakeConfig, sc: &SchedConfig, prompts: &[Vec<u32>], params: &GenParams) -> Passes {
    let (mut fake, log) = FakeBatchForward::new(fc.clone());
    let mut s = Scheduler::new(fake.caps(), sc.clone(), eog_fn(), vclock());
    let mut outs = Vec::new();
    for p in prompts {
        let (sk, h) = sink(None);
        s.submit(p.clone(), params.clone(), sk).unwrap();
        while !s.is_idle() {
            s.step(&mut fake);
        }
        outs.push(h.tokens());
    }
    let passes = log.lock().unwrap().passes.clone();
    let v = passes.iter().map(|p| {
        assert_eq!(p.len(), 1, "a single request has one entry per pass");
        (p[0].pos, p[0].tokens.len(), p[0].guess.is_some())
    });
    (v.collect(), outs)
}

#[test]
fn a_single_request_makes_the_passes_session_makes() {
    for recurrent in [true, false] {
        for (chunk, interval, page) in [(16, 64, 16), (7, 50, 4), (512, 4096, 256), (3, 0, 1)] {
            let fc = fake_cfg(recurrent, page);
            let cc = CacheConfig { max_snapshots: 64, snapshot_interval: interval, prefill_chunk: chunk, tail_window: 32, min_live_save: 1, verbose: false };
            let sc = SchedConfig {
                prefill_chunk: chunk,
                row_cap: 512,
                snapshot_interval: interval,
                tail_window: 32,
                min_finish_save: 1,
                boundary: vec![EOG, BND],
                check_invariants: true,
                ..Default::default()
            };
            let p1 = chat(150, &[(0..20).map(|i| 3 + i % 30).collect()]);
            for params in [greedy(12), GenParams { draft: false, ..greedy(12) }, GenParams { temperature: 0.7, seed: Some(5), ..greedy(9) }] {
                // first turn, then the conversation continues with what was generated
                let (a, outs) = session_passes(&fc, &cc, std::slice::from_ref(&p1), &params);
                let mut p2 = p1.clone();
                p2.extend(&outs[0]);
                p2.push(BND);
                p2.extend((0..10).map(|i| 5 + i));
                p2.push(BND);
                p2.extend(GEN_PREFIX);
                let prompts = vec![p1.clone(), p2];
                let (a2, outs_a) = session_passes(&fc, &cc, &prompts, &params);
                let (b2, outs_b) = sched_passes(&fc, &sc, &prompts, &params);
                assert_eq!(outs_a, outs_b);
                assert!(a2.starts_with(&a));
                assert_eq!(a2, b2, "recurrent {recurrent} chunk {chunk} interval {interval} page {page} {params:?}");
                // chunked prefill, then one row (plus a draft) per decode step
                assert!(b2.iter().all(|&(_, n, d)| n <= chunk && (!d || n == 1)));
            }
        }
    }
}

#[test]
fn placement_is_session_plan() {
    let mut r = Xs::new(77);
    for _ in 0..2000 {
        let interval = r.pick(&[0usize, 1, 7, 64]);
        let tail = r.pick(&[0usize, 3, 32]);
        let n = r.range(1, 200) as usize;
        let prompt: Vec<u32> = (0..n).map(|_| if r.chance(5) { BND } else { r.range(2, 40) as u32 }).collect();
        let start = r.below(n as u64) as usize;
        let cc = CacheConfig { snapshot_interval: interval, tail_window: tail, ..Default::default() };
        let s = Session::new(Box::new(FakeForward::new(FakeConfig::default())), cc, vec![EOG, BND]);
        let want: Vec<(usize, String)> = s.plan(&prompt, start).into_iter().map(|(p, k)| (p, format!("{k:?}"))).collect();
        let got: Vec<(usize, String)> = decodrs_sched::placement(&prompt, start, interval, tail, &[EOG, BND]).into_iter().map(|(p, k)| (p, format!("{k:?}"))).collect();
        assert_eq!(got, want);
    }
}
