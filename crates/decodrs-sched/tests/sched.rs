//! Scheduler behaviour against the fake: the in-flight prefix rule, eviction
//! order, admission by memory, fairness, cancellation, the fake's own
//! contract checks, and the threaded `Engine` adapter.

mod common;

use std::sync::atomic::Ordering;
use std::sync::Arc;

use decodrs_api::{Engine, GenParams, StopReason};
use decodrs_sched::fake::{FakeBatchForward, FakeConfig, BND, EOG};
use decodrs_sched::{BatchForward, CkptKind, PageId, RowKind, SchedConfig, SchedEngine, Scheduler, SeqId, SeqRows, SlotId, Vocab};
use common::*;

fn fake_cfg(recurrent: bool) -> FakeConfig {
    FakeConfig {
        n_vocab: 48,
        n_ctx: 4096,
        max_rows: 64,
        page_size: 16,
        page_bytes: 160,
        state_bytes: if recurrent { 1000 } else { 0 },
        budget_bytes: 1 << 20,
        draft_accuracy: Some(50),
        eog_every: 0,
    }
}

fn sched_cfg() -> SchedConfig {
    SchedConfig {
        prefill_chunk: 32,
        row_cap: 64,
        mixed_row_cap: 16,
        draft_below: 4,
        max_live: 8,
        snapshot_interval: 0,
        tail_window: 8,
        min_finish_save: 4,
        branch_min_gain: 16,
        max_checkpoints: 32,
        decode_reserve: 32,
        boundary: vec![EOG, BND],
        check_invariants: true,
        prefill_first: false,
    }
}

fn seq(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 2 + (i * 7 + seed * 13 + i * i * seed) % 40).collect()
}

fn run_all(s: &mut Scheduler, f: &mut FakeBatchForward) -> usize {
    let mut steps = 0;
    while !s.is_idle() {
        s.step(f);
        steps += 1;
        assert!(steps < 100_000);
    }
    steps
}

#[test]
fn a_burst_with_a_shared_prefix_computes_it_once() {
    for recurrent in [true, false] {
        let fc = fake_cfg(recurrent);
        let (mut fake, log) = FakeBatchForward::new(fc.clone());
        let mut s = Scheduler::new(fake.caps(), sched_cfg(), eog_fn(), vclock());
        let shared = seq(1, 300);
        let mut prompts = Vec::new();
        let mut hs = Vec::new();
        for i in 0..5 {
            let mut p = shared.clone();
            p.extend(seq(10 + i, 20 + i as usize));
            let (sk, h) = sink(None);
            s.submit(p.clone(), greedy(8), sk).unwrap();
            prompts.push(p);
            hs.push(h);
        }
        run_all(&mut s, &mut fake);
        let private: usize = prompts.iter().map(|p| p.len() - shared.len()).sum();
        let l = log.lock().unwrap();
        assert_eq!(l.prefill_rows, shared.len() + private, "recurrent {recurrent}: the shared prefix is evaluated exactly once");
        assert_eq!(s.stats().prefix_waits, 4);
        for (p, h) in prompts.iter().zip(&hs) {
            assert_eq!(h.tokens(), reference(&fc, p, &greedy(8), None).0);
            assert_eq!(h.finished().counters.cached_tokens > 0, h.finished().counters.waited_for_prefix);
        }
        // the divergence point holds a Branch checkpoint
        assert!(s.checkpoints().contains(&(300, CkptKind::Branch)), "{:?}", s.checkpoints());
    }
}

#[test]
fn a_late_sibling_checkpoints_the_divergence_for_the_next_one() {
    // A is already decoding when B arrives: B recomputes the shared prefix
    // (no way back in a recurrent state) but leaves a Branch checkpoint, so
    // C forks from it.
    let fc = fake_cfg(true);
    let (mut fake, log) = FakeBatchForward::new(fc.clone());
    let mut s = Scheduler::new(fake.caps(), sched_cfg(), eog_fn(), vclock());
    let shared = seq(2, 200);
    let mk = |i: u32| {
        let mut p = shared.clone();
        p.extend(seq(20 + i, 10));
        p
    };
    let (sk, _) = sink(None);
    s.submit(mk(0), greedy(40), sk).unwrap();
    while s.stats().decode_rows < 2 {
        s.step(&mut fake);
    }
    let (sk, _) = sink(None);
    s.submit(mk(1), greedy(4), sk).unwrap();
    while s.n_live() > 1 || s.n_queued() > 0 {
        s.step(&mut fake);
    }
    assert!(s.checkpoints().contains(&(200, CkptKind::Branch)), "{:?}", s.checkpoints());
    let before = log.lock().unwrap().prefill_rows;
    let (sk, h) = sink(None);
    s.submit(mk(2), greedy(4), sk).unwrap();
    run_all(&mut s, &mut fake);
    assert_eq!(log.lock().unwrap().prefill_rows - before, 10);
    assert_eq!(h.finished().counters.cached_tokens, 200);
}

#[test]
fn the_system_prompt_survives_tight_memory() {
    // room for the live sequence plus about three more states
    let mut fc = fake_cfg(true);
    fc.budget_bytes = 4 * 1000 + 40 * 160;
    let (mut fake, _) = FakeBatchForward::new(fc.clone());
    let mut cfg = sched_cfg();
    cfg.snapshot_interval = 16;
    let mut s = Scheduler::new(fake.caps(), cfg, eog_fn(), vclock());
    let mut system = seq(3, 100);
    system.push(BND);
    for i in 0..6 {
        let mut p = system.clone();
        p.extend(seq(30 + i, 40));
        p.push(BND);
        p.extend([45, 46, 47]);
        let (sk, h) = sink(None);
        s.submit(p.clone(), greedy(5), sk).unwrap();
        run_all(&mut s, &mut fake);
        assert_eq!(h.tokens(), reference(&fc, &p, &greedy(5), None).0);
        // every later conversation resumes in the system prompt, at worst
        // from the Chunk checkpoint before its end
        if i > 0 {
            let cached = h.finished().counters.cached_tokens;
            assert!((96..=101).contains(&cached), "turn {i}: resumed at {cached}, {:?}", s.checkpoints());
        }
        s.check().unwrap();
    }
    assert!(s.stats().evictions > 0);
}

#[test]
fn admission_queues_when_memory_is_short() {
    // each request needs a state + 5 pages; the pool holds two of them
    let mut fc = fake_cfg(true);
    fc.budget_bytes = 2 * (1000 + 5 * 160) + 100;
    let (mut fake, _) = FakeBatchForward::new(fc.clone());
    let mut cfg = sched_cfg();
    cfg.decode_reserve = 8;
    let mut s = Scheduler::new(fake.caps(), cfg, eog_fn(), vclock());
    let mut hs = Vec::new();
    for i in 0..5 {
        let p = seq(40 + i, 60);
        let (sk, h) = sink(None);
        s.submit(p.clone(), greedy(6), sk).unwrap();
        hs.push((p, h));
    }
    s.step(&mut fake);
    assert_eq!(s.n_live(), 2);
    assert_eq!(s.n_queued(), 3);
    run_all(&mut s, &mut fake);
    for (p, h) in &hs {
        assert_eq!(h.tokens(), reference(&fc, p, &greedy(6), None).0);
    }
    // admitted in arrival order
    let q: Vec<f64> = hs.iter().map(|(_, h)| h.finished().counters.queue_s).collect();
    assert!(q.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn a_request_too_big_for_the_pool_fails() {
    let mut fc = fake_cfg(true);
    fc.budget_bytes = 1000 + 3 * 160;
    let (mut fake, _) = FakeBatchForward::new(fc);
    let mut s = Scheduler::new(fake.caps(), sched_cfg(), eog_fn(), vclock());
    let (sk, h) = sink(None);
    s.submit(seq(1, 100), greedy(4), sk).unwrap();
    let (sk2, h2) = sink(None);
    s.submit(seq(2, 10), greedy(2), sk2).unwrap();
    run_all(&mut s, &mut fake);
    assert!(h.out.lock().unwrap().result.as_ref().unwrap().is_err());
    assert_eq!(h2.reason(), StopReason::Length);
}

#[test]
fn no_request_starves_under_a_steady_stream() {
    let fc = fake_cfg(true);
    let (mut fake, _) = FakeBatchForward::new(fc.clone());
    let mut cfg = sched_cfg();
    cfg.max_live = 3;
    let mut s = Scheduler::new(fake.caps(), cfg, eog_fn(), vclock());
    let mut long: Option<(usize, decodrs_sched::fake::FakeConfig, common::Handle)> = None;
    let mut all = Vec::new();
    let mut step = 0;
    while step < 3000 {
        if step % 3 == 0 && step < 2400 {
            let (sk, h) = sink(None);
            s.submit(seq(step as u32, 12), greedy(3), sk).unwrap();
            all.push((step, h));
        }
        if step == 30 {
            let (sk, h) = sink(None);
            s.submit(seq(999, 900), greedy(5), sk).unwrap();
            long = Some((step, fc.clone(), h));
        }
        s.step(&mut fake);
        if let Some((t, _, h)) = &long {
            if h.done() {
                assert!(step - t < 400, "the long request took {} steps", step - t);
                long = None;
            }
        }
        step += 1;
    }
    run_all(&mut s, &mut fake);
    assert!(long.is_none(), "the long request never finished");
    assert!(all.iter().all(|(_, h)| h.done()));
}

#[test]
fn cancellation_at_pass_boundaries() {
    let fc = fake_cfg(true);
    let (mut fake, _) = FakeBatchForward::new(fc.clone());
    let mut cfg = sched_cfg();
    cfg.max_live = 1;
    let mut s = Scheduler::new(fake.caps(), cfg, eog_fn(), vclock());
    let p = seq(5, 200);
    // by callback: exactly k tokens, like Session
    let (sk, h1) = sink(Some(3));
    s.submit(p.clone(), greedy(20), sk).unwrap();
    // by flag mid-prefill, and while queued
    let (sk, h2) = sink(None);
    s.submit(seq(6, 300), greedy(20), sk).unwrap();
    let (sk, h3) = sink(None);
    s.submit(seq(7, 30), greedy(20), sk).unwrap();
    run_all(&mut s, &mut fake);
    assert_eq!(h1.tokens(), reference(&fc, &p, &greedy(20), Some(3)).0);
    assert_eq!(h1.reason(), StopReason::Cancelled);
    let (sk, h4) = sink(None);
    s.submit(seq(16, 300), greedy(20), sk).unwrap();
    let (sk, h5) = sink(None);
    s.submit(seq(17, 30), greedy(20), sk).unwrap();
    s.step(&mut fake);
    s.step(&mut fake);
    h4.cancel.store(true, Ordering::Relaxed);
    h5.cancel.store(true, Ordering::Relaxed);
    s.step(&mut fake);
    assert!(s.is_idle());
    for h in [&h4, &h5] {
        assert_eq!(h.reason(), StopReason::Cancelled);
        assert!(h.tokens().is_empty());
    }
    assert!(h2.done() && h3.done());
    s.clear_cache(&mut fake);
    assert_eq!(fake.live(), (0, 0));
}

// ------------------------------------------------- the fake's contract

fn open(f: &mut FakeBatchForward, seq: u32, slot: u32) {
    f.seq_open(SeqId(seq), Some(SlotId(slot)), None, 0).unwrap();
}

fn rows<'a>(seq: u32, pos: usize, tokens: &'a [u32], pages: &'a [PageId]) -> SeqRows<'a> {
    SeqRows { seq: SeqId(seq), pos, tokens, pages, kind: RowKind::Prefill, draft: false, logits: Some(0) }
}

#[test]
#[should_panic(expected = "released")]
fn fake_panics_on_a_read_after_free() {
    let (mut f, _) = FakeBatchForward::new(fake_cfg(true));
    open(&mut f, 1, 0);
    let pages = [PageId(0)];
    f.eval_batch(&[rows(1, 0, &[3, 4], &pages)]).unwrap();
    f.release(&pages, &[]);
    f.eval_batch(&[rows(1, 2, &[5], &pages)]).unwrap();
}

#[test]
#[should_panic(expected = "already written")]
fn fake_panics_on_a_write_into_a_shared_page() {
    let (mut f, _) = FakeBatchForward::new(fake_cfg(true));
    open(&mut f, 1, 0);
    open(&mut f, 2, 1);
    let pages = [PageId(0)];
    f.eval_batch(&[rows(1, 0, &[3, 4], &pages)]).unwrap();
    f.eval_batch(&[rows(2, 0, &[3], &pages)]).unwrap();
}

#[test]
#[should_panic(expected = "twice")]
fn fake_panics_on_a_sequence_twice_in_a_pass() {
    let (mut f, _) = FakeBatchForward::new(fake_cfg(true));
    open(&mut f, 1, 0);
    let (a, b) = ([PageId(0)], [PageId(1)]);
    f.eval_batch(&[rows(1, 0, &[3], &a), rows(1, 0, &[3], &b)]).unwrap();
}

#[test]
#[should_panic(expected = "out of order")]
fn fake_panics_on_rows_out_of_order() {
    let (mut f, _) = FakeBatchForward::new(fake_cfg(true));
    open(&mut f, 1, 0);
    let p = [PageId(0)];
    f.eval_batch(&[rows(1, 1, &[3], &p)]).unwrap();
}

#[test]
#[should_panic(expected = "budget")]
fn fake_panics_over_the_budget() {
    let mut fc = fake_cfg(true);
    fc.budget_bytes = 2000 + 100;
    let (mut f, _) = FakeBatchForward::new(fc);
    open(&mut f, 1, 0);
    open(&mut f, 2, 1);
    let p = [PageId(0)];
    f.eval_batch(&[rows(1, 0, &[3], &p)]).unwrap();
}

#[test]
#[should_panic(expected = "from a checkpoint at")]
fn fake_panics_on_a_restore_at_the_wrong_position() {
    let (mut f, _) = FakeBatchForward::new(fake_cfg(true));
    open(&mut f, 1, 0);
    let p = [PageId(0)];
    f.eval_batch(&[rows(1, 0, &[3, 4, 5], &p)]).unwrap();
    f.save_state(SeqId(1), SlotId(1)).unwrap();
    f.seq_open(SeqId(2), Some(SlotId(2)), Some(SlotId(1)), 2).unwrap();
}

// ------------------------------------------------- the Engine adapter

struct FakeVocab;

impl Vocab for FakeVocab {
    fn tokenize(&self, text: &str, _: bool) -> Vec<u32> {
        text.bytes().map(|b| 2 + (b as u32) % 40).collect()
    }
    fn token_bytes(&self, t: u32) -> Vec<u8> {
        vec![b'a' + (t % 26) as u8]
    }
    fn is_eog(&self, t: u32) -> bool {
        decodrs_sched::fake::is_eog(t)
    }
    fn chat_template(&self) -> Option<String> {
        None
    }
    fn bos_token(&self) -> String {
        String::new()
    }
    fn eos_token(&self) -> String {
        String::new()
    }
}

#[test]
fn engine_generate_from_many_threads() {
    let fc = fake_cfg(true);
    let (fake, _) = FakeBatchForward::new(fc.clone());
    let e = Arc::new(SchedEngine::new(Box::new(fake), FakeVocab, sched_cfg()));
    let shared = seq(9, 120);
    let threads: Vec<_> = (0..6)
        .map(|i| {
            let e = e.clone();
            let mut p = shared.clone();
            p.extend(seq(50 + i, 15));
            std::thread::spawn(move || {
                let params = GenParams { max_tokens: 10, temperature: 0.8, seed: Some(i as u64), ..Default::default() };
                let mut out = Vec::new();
                let stop_at = if i == 3 { 2 } else { usize::MAX };
                let (stats, reason) = e
                    .generate(&p, &params, &mut |t| {
                        out.push(t);
                        out.len() < stop_at
                    })
                    .unwrap();
                assert_eq!(stats.completion_tokens, out.len());
                (p, params, out, reason, stop_at)
            })
        })
        .collect();
    for t in threads {
        let (p, params, out, reason, stop_at) = t.join().unwrap();
        let cancel = (stop_at != usize::MAX).then_some(stop_at);
        let (want, wreason) = reference(&fc, &p, &params, cancel);
        assert_eq!(out, want);
        assert_eq!(reason, wreason);
    }
    assert_eq!(e.n_ctx(), 4096);
}

#[test]
fn engine_metrics_follow_the_scheduler() {
    let (fake, _) = FakeBatchForward::new(fake_cfg(true));
    let e = SchedEngine::new(Box::new(fake), FakeVocab, sched_cfg());
    let value = |name: &str| e.metrics().iter().find(|m| m.name == name).unwrap_or_else(|| panic!("no {name}")).value;
    assert_eq!(value("decodrs_sched_prompt_tokens_total"), 0.0);
    let p = seq(9, 100);
    let params = GenParams { max_tokens: 5, ..Default::default() };
    e.generate(&p, &params, &mut |_| true).unwrap();
    // the scheduler thread stores its numbers after each step, the last time after the
    // step that finishes the request: `generate` can return before that store, so wait
    // for the finished state (no live sequence), not only for the admission's numbers
    let t = std::time::Instant::now();
    while (value("decodrs_sched_prompt_tokens_total") == 0.0 || value("decodrs_sched_live_sequences") != 0.0) && t.elapsed().as_secs() < 5 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(value("decodrs_sched_prompt_tokens_total"), 100.0);
    assert_eq!(value("decodrs_sched_live_sequences"), 0.0);
    assert!(value("decodrs_sched_passes_total") > 0.0);
    assert!(value("decodrs_sched_pool_free_bytes") > 0.0);
}

/// One agentic run: `n_agents` conversations with their own system prompt
/// (seeded by `salt`), `turns` turns each, the agents' turns interleaved.
/// Returns the prompt rows evaluated.
fn agent_run(s: &mut Scheduler, f: &mut FakeBatchForward, fc: &FakeConfig, log: &std::sync::Mutex<decodrs_sched::fake::FakeLog>, salt: u32, n_agents: u32, turns: u32) -> usize {
    let before = log.lock().unwrap().prefill_rows;
    let mut convs: Vec<Vec<u32>> = (0..n_agents)
        .map(|a| {
            let mut p = seq(salt * 100 + a, 120);
            p.push(BND);
            p
        })
        .collect();
    for t in 0..turns {
        let mut hs = Vec::new();
        for (a, c) in convs.iter_mut().enumerate() {
            c.extend(seq(salt * 1000 + t * 10 + a as u32, 30));
            c.push(BND);
            let (sk, h) = sink(None);
            s.submit(c.clone(), greedy(6), sk).unwrap();
            hs.push((c.clone(), h));
        }
        run_all(s, f);
        for (p, h) in hs {
            assert_eq!(h.tokens(), reference(fc, &p, &greedy(6), None).0);
        }
        s.check().unwrap();
    }
    log.lock().unwrap().prefill_rows - before
}

#[test]
fn a_second_run_with_new_prompts_reuses_its_own_prefixes() {
    // The first run's checkpoints (System ones included) fill the pool; the
    // second run, under another salt, never hits them. Stale checkpoints must
    // give way to the new run's, or the second run recomputes its prefixes.
    let mut fc = fake_cfg(true);
    fc.budget_bytes = 20_000;
    let (mut fake, log) = FakeBatchForward::new(fc.clone());
    let mut cfg = sched_cfg();
    cfg.max_live = 3;
    let mut s = Scheduler::new(fake.caps(), cfg, eog_fn(), vclock());
    let first = agent_run(&mut s, &mut fake, &fc, &log, 1, 3, 5);
    let second = agent_run(&mut s, &mut fake, &fc, &log, 2, 3, 5);
    eprintln!("prompt rows evaluated: first run {first}, second run {second}; {:?}", s.stats());
    assert!(second as f64 <= first as f64 * 1.1, "second run {second} rows, first {first}");
}
