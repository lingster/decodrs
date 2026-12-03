//! Prompt cache / generation loop tests against a deterministic fake `Forward`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use decodrs_api::{Forward, GenParams, SnapshotId, StopReason};
use decodrs_engine::{CacheConfig, Resume, Session, SnapKind};

const EOG: u32 = 0;
const BND: u32 = 1; // message boundary (also EOG, like <|im_end|>)
const N_VOCAB: usize = 50;

#[derive(Clone, Debug, PartialEq)]
enum Call {
    Eval { at: usize, n: usize },
    Reset,
    Snapshot { at: usize },
    Restore { to: usize },
    Drop,
}

type Force = Arc<dyn Fn(&[u32]) -> Option<u32> + Send + Sync>;

struct Fake {
    hist: Vec<u32>,
    n_ctx: usize,
    snaps: HashMap<SnapshotId, Vec<u32>>,
    next: SnapshotId,
    log: Arc<Mutex<Vec<Call>>>,
    /// `snapshot()` fails while this many snapshots exist.
    snap_cap: Option<usize>,
    fail_restore: bool,
    /// Force a token to be the argmax after some histories.
    force: Option<Force>,
}

fn fnv(h: &[u32], salt: u32) -> u64 {
    let mut x: u64 = 0xcbf29ce484222325;
    for &t in h.iter().chain(std::iter::once(&salt)) {
        x ^= t as u64;
        x = x.wrapping_mul(0x100000001b3);
    }
    x ^ (x >> 29)
}

/// Logits: a pure function of the whole token history.
fn logits_for(hist: &[u32], force: &Option<Force>) -> Vec<f32> {
    let base = fnv(hist, 0);
    let mut l: Vec<f32> = (0..N_VOCAB as u32)
        .map(|i| ((fnv(&[base as u32, (base >> 32) as u32], i) % 10_000) as f32) / 2500.0)
        .collect();
    l[EOG as usize] = f32::NEG_INFINITY;
    l[BND as usize] = f32::NEG_INFINITY;
    if let Some(f) = force {
        if let Some(t) = f(hist) {
            l[t as usize] = 100.0;
        }
    }
    l
}

impl Fake {
    fn new(n_ctx: usize) -> (Self, Arc<Mutex<Vec<Call>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                hist: Vec::new(),
                n_ctx,
                snaps: HashMap::new(),
                next: 1,
                log: log.clone(),
                snap_cap: None,
                fail_restore: false,
                force: None,
            },
            log,
        )
    }
    fn rec(&self, c: Call) {
        self.log.lock().unwrap().push(c);
    }
}

impl Forward for Fake {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_vocab(&self) -> usize {
        N_VOCAB
    }
    fn n_past(&self) -> usize {
        self.hist.len()
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        assert!(!tokens.is_empty());
        if self.hist.len() + tokens.len() > self.n_ctx {
            return Err("ctx".into());
        }
        self.rec(Call::Eval {
            at: self.hist.len(),
            n: tokens.len(),
        });
        self.hist.extend_from_slice(tokens);
        Ok(logits_for(&self.hist, &self.force))
    }
    fn reset(&mut self) {
        self.rec(Call::Reset);
        self.hist.clear();
    }
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        if let Some(cap) = self.snap_cap {
            if self.snaps.len() >= cap {
                return Err("out of memory".into());
            }
        }
        self.rec(Call::Snapshot {
            at: self.hist.len(),
        });
        let id = self.next;
        self.next += 1;
        self.snaps.insert(id, self.hist.clone());
        Ok(id)
    }
    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        if self.fail_restore {
            return Err("restore failed".into());
        }
        let h = self.snaps.get(&id).ok_or("unknown snapshot")?.clone();
        self.rec(Call::Restore { to: h.len() });
        self.hist = h;
        Ok(())
    }
    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.rec(Call::Drop);
        assert!(self.snaps.remove(&id).is_some(), "double drop");
    }
}

fn session_with(fake: Fake, cfg: CacheConfig) -> Session {
    Session::new(Box::new(fake), cfg, vec![EOG, BND])
}

fn cfg() -> CacheConfig {
    CacheConfig {
        max_snapshots: 8,
        snapshot_interval: 64,
        prefill_chunk: 16,
        tail_window: 32,
        min_live_save: 4,
        verbose: false,
    }
}

fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: 0.0,
        ..Default::default()
    }
}

fn is_eog(t: u32) -> bool {
    t == EOG || t == BND
}

struct Out {
    tokens: Vec<u32>,
    reason: StopReason,
    eval_tokens: usize,
}

fn run(s: &mut Session, prompt: &[u32], p: &GenParams) -> Out {
    let mut tokens = Vec::new();
    let (stats, reason) = s
        .generate(prompt, p, &is_eog, &mut |t| {
            tokens.push(t);
            true
        })
        .unwrap();
    assert_eq!(stats.prompt_tokens, prompt.len());
    assert_eq!(stats.completion_tokens, tokens.len());
    Out {
        tokens,
        reason,
        eval_tokens: stats.prompt_eval_tokens,
    }
}

/// Reference result: a fresh forward, no cache.
fn reference(prompt: &[u32], p: &GenParams) -> Vec<u32> {
    let (fake, _) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let mut p = p.clone();
    p.cache_prompt = false;
    run(&mut s, prompt, &p).tokens
}

/// A chat-shaped prompt: system(n_sys) BND user(n_user) BND + 3-token generation prefix.
fn chat(sys_seed: u32, n_sys: usize, turns: &[Vec<u32>]) -> Vec<u32> {
    let mut v: Vec<u32> = (0..n_sys as u32)
        .map(|i| 2 + (i * 7 + sys_seed) % 40)
        .collect();
    v.push(BND);
    for t in turns {
        v.extend(t);
        v.push(BND);
    }
    v.extend([45, 46, 47]); // "\n<|im_start|>assistant\n<think>\n"-like
    v
}

fn user(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| 2 + (i * 13 + seed * 5) % 40)
        .collect()
}

fn calls(log: &Arc<Mutex<Vec<Call>>>) -> Vec<Call> {
    std::mem::take(&mut *log.lock().unwrap())
}

fn evaluated(c: &[Call]) -> usize {
    c.iter()
        .map(|c| match c {
            Call::Eval { n, .. } => *n,
            _ => 0,
        })
        .sum()
}

#[test]
fn miss_then_live_continuation() {
    let (fake, log) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let p1 = chat(1, 150, &[user(1, 20)]);
    let o1 = run(&mut s, &p1, &greedy(6));
    assert_eq!(o1.eval_tokens, p1.len());
    assert_eq!(o1.reason, StopReason::Length);
    assert_eq!(o1.tokens, reference(&p1, &greedy(6)));
    // Snapshots: chunks at 64, 128; System after the system prompt; Tail; End.
    let snaps: Vec<(usize, SnapKind)> = s.snapshots().iter().map(|x| (x.pos, x.kind)).collect();
    assert_eq!(
        snaps,
        vec![
            (64, SnapKind::Chunk),
            (128, SnapKind::Chunk),
            (151, SnapKind::System),
            (172, SnapKind::Tail),
            (175, SnapKind::End)
        ]
    );
    // Prefill chunks stop at snapshot positions and never exceed 16.
    let c = calls(&log);
    assert!(c
        .iter()
        .all(|c| !matches!(c, Call::Eval { n, .. } if *n > 16)));

    // Next turn re-renders the generated tokens exactly: continue the live state.
    let mut turn = o1.tokens[..5].to_vec(); // 5 evaluated (6th sampled, not evaluated)
    turn.push(o1.tokens[5]);
    let mut p2 = p1.clone();
    p2.extend(&turn);
    p2.push(BND);
    p2.extend(user(2, 10));
    p2.push(BND);
    p2.extend([45, 46, 47]);
    let o2 = run(&mut s, &p2, &greedy(4));
    assert_eq!(*s.last_resume(), Resume::Live(p1.len() + 5));
    assert_eq!(o2.eval_tokens, p2.len() - (p1.len() + 5));
    assert!(!calls(&log)
        .iter()
        .any(|c| matches!(c, Call::Restore { .. } | Call::Reset)));
    assert_eq!(o2.tokens, reference(&p2, &greedy(4)));
}

#[test]
fn divergence_in_generated_part_restores_end() {
    let (fake, log) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let p1 = chat(1, 100, &[user(1, 20)]);
    let o1 = run(&mut s, &p1, &greedy(8));
    calls(&log);
    // History re-rendered differently: diverges right after p1.
    let mut p2 = p1.clone();
    p2.extend([30, 31, 32]);
    p2.push(BND);
    p2.extend([45, 46, 47]);
    assert_ne!(o1.tokens[0], 30);
    let o2 = run(&mut s, &p2, &greedy(3));
    assert_eq!(*s.last_resume(), Resume::Snapshot(p1.len(), SnapKind::End));
    assert_eq!(o2.eval_tokens, p2.len() - p1.len());
    assert!(calls(&log).contains(&Call::Restore { to: p1.len() }));
    assert_eq!(o2.tokens, reference(&p2, &greedy(3)));
    // The previous request's End/Tail are now superseded (class 0).
}

#[test]
fn divergence_inside_generation_prefix_restores_tail() {
    let (fake, _log) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let p1 = chat(1, 100, &[user(1, 20)]);
    run(&mut s, &p1, &greedy(3));
    // e.g. "<think>\n\n</think>" re-render: last prompt token differs.
    let mut p2 = p1[..p1.len() - 1].to_vec();
    p2.extend([48, 33, 34]);
    let o2 = run(&mut s, &p2, &greedy(3));
    let tail = p1.len() - 3;
    assert_eq!(*s.last_resume(), Resume::Snapshot(tail, SnapKind::Tail));
    assert_eq!(o2.eval_tokens, p2.len() - tail);
    assert_eq!(o2.tokens, reference(&p2, &greedy(3)));
}

#[test]
fn exact_repeat_reevaluates_from_tail() {
    let (fake, log) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let p = chat(3, 80, &[user(4, 10)]);
    let o1 = run(&mut s, &p, &greedy(5));
    calls(&log);
    let o2 = run(&mut s, &p, &greedy(5));
    assert_eq!(o1.tokens, o2.tokens);
    assert_eq!(
        *s.last_resume(),
        Resume::Snapshot(p.len() - 3, SnapKind::Tail)
    );
    assert_eq!(o2.eval_tokens, 3);
    // Repeat of a prompt without boundaries: tail at len-1.
    let raw: Vec<u32> = (0..40).map(|i| 2 + i % 30).collect();
    let o3 = run(&mut s, &raw, &greedy(2));
    let o4 = run(&mut s, &raw, &greedy(2));
    assert_eq!(o3.tokens, o4.tokens);
    assert_eq!(o4.eval_tokens, 1);
}

#[test]
fn shared_system_prompt_across_sessions() {
    let (fake, _log) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let a = chat(1, 150, &[user(1, 30)]);
    run(&mut s, &a, &greedy(4));
    // New session, same system prompt, different user message.
    let b = chat(1, 150, &[user(2, 12)]);
    let o = run(&mut s, &b, &greedy(4));
    assert_eq!(*s.last_resume(), Resume::Snapshot(151, SnapKind::System));
    assert_eq!(o.eval_tokens, b.len() - 151);
    assert_eq!(o.tokens, reference(&b, &greedy(4)));
    // Different system prompt sharing only the first 100 tokens: chunk at 64.
    let mut c = a[..100].to_vec();
    c.extend(user(5, 60));
    c.push(BND);
    c.extend([45, 46, 47]);
    let o = run(&mut s, &c, &greedy(2));
    assert_eq!(*s.last_resume(), Resume::Snapshot(64, SnapKind::Chunk));
    assert_eq!(o.eval_tokens, c.len() - 64);
}

#[test]
fn cache_prompt_false_resets() {
    let (fake, log) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let p = chat(1, 60, &[user(1, 5)]);
    run(&mut s, &p, &greedy(2));
    let n_snaps = s.snapshots().len();
    calls(&log);
    let mut g = greedy(2);
    g.cache_prompt = false;
    let o = run(&mut s, &p, &g);
    assert_eq!(o.eval_tokens, p.len());
    let c = calls(&log);
    assert_eq!(c[0], Call::Reset);
    assert!(!c
        .iter()
        .any(|c| matches!(c, Call::Restore { .. } | Call::Snapshot { .. })));
    assert_eq!(evaluated(&c), p.len() + 1);
    assert_eq!(*s.last_resume(), Resume::Disabled);
    assert_eq!(s.snapshots().len(), n_snaps, "snapshots are kept");
}

#[test]
fn eviction_respects_budget_and_prefers_superseded() {
    let (fake, _log) = Fake::new(8192);
    let mut c = cfg();
    c.max_snapshots = 4;
    c.snapshot_interval = 0;
    let mut s = session_with(fake, c);
    // A conversation of several turns, each re-rendering the generated text exactly.
    let mut turns = vec![user(1, 10)];
    let mut p = chat(1, 50, &turns);
    for k in 0..5 {
        let o = run(&mut s, &p, &greedy(4));
        assert!(s.snapshots().len() <= 4);
        turns.push(o.tokens.clone());
        turns.push(user(k + 2, 6));
        p = chat(1, 50, &turns);
    }
    // System + the latest Tail/End survive; older tails were superseded.
    let snaps = s.snapshots();
    assert!(
        snaps.contains(&decodrs_engine::SnapInfo {
            pos: 51,
            kind: SnapKind::System
        }),
        "{snaps:?}"
    );
    let ends: Vec<usize> = snaps
        .iter()
        .filter(|x| x.kind == SnapKind::End)
        .map(|x| x.pos)
        .collect();
    let last_prompt_len = chat(1, 50, &turns[..turns.len() - 2]).len();
    assert!(
        ends.contains(&last_prompt_len),
        "{snaps:?} {last_prompt_len}"
    );
}

#[test]
fn snapshot_failure_evicts_and_continues() {
    let (mut fake, _log) = Fake::new(4096);
    fake.snap_cap = Some(2);
    let mut s = session_with(fake, cfg());
    let p = chat(1, 150, &[user(1, 20)]);
    let o = run(&mut s, &p, &greedy(4));
    assert_eq!(o.tokens, reference(&p, &greedy(4)));
    assert!(s.snapshots().len() <= 2);
    // Still a usable cache.
    let o2 = run(&mut s, &p, &greedy(4));
    assert_eq!(o2.tokens, o.tokens);
    assert!(o2.eval_tokens < p.len());
    // Zero memory: snapshots always fail, generation still works.
    let (mut fake, _log) = Fake::new(4096);
    fake.snap_cap = Some(0);
    let mut s = session_with(fake, cfg());
    let o = run(&mut s, &p, &greedy(4));
    assert_eq!(o.tokens, reference(&p, &greedy(4)));
    assert!(s.snapshots().is_empty());
}

#[test]
fn restore_failure_falls_back() {
    let (mut fake, _log) = Fake::new(4096);
    fake.fail_restore = true;
    let mut s = session_with(fake, cfg());
    let p = chat(1, 100, &[user(1, 20)]);
    let o1 = run(&mut s, &p, &greedy(4));
    let o2 = run(&mut s, &p, &greedy(4));
    assert_eq!(o1.tokens, o2.tokens);
    assert_eq!(o2.eval_tokens, p.len());
}

#[test]
fn interleaved_request_saves_live_state() {
    let (fake, log) = Fake::new(4096);
    let mut s = session_with(fake, cfg());
    let main1 = chat(1, 100, &[user(1, 20)]);
    let o1 = run(&mut s, &main1, &greedy(10));
    // An unrelated short request (title generation) in between.
    let title = chat(7, 30, &[user(3, 5)]);
    run(&mut s, &title, &greedy(3));
    // Main conversation continues, history re-rendered exactly.
    let mut main2 = main1.clone();
    main2.extend(&o1.tokens);
    main2.push(BND);
    main2.extend(user(2, 8));
    main2.push(BND);
    main2.extend([45, 46, 47]);
    calls(&log);
    let o2 = run(&mut s, &main2, &greedy(3));
    // Live state was 9 generated tokens past main1 (the 10th was not evaluated).
    assert_eq!(
        *s.last_resume(),
        Resume::Snapshot(main1.len() + 9, SnapKind::Live)
    );
    assert_eq!(o2.eval_tokens, main2.len() - main1.len() - 9);
    assert_eq!(o2.tokens, reference(&main2, &greedy(3)));
}

#[test]
fn cancellation_eog_and_length() {
    let (mut fake, _log) = Fake::new(4096);
    // Force EOG once the history reaches 70 tokens.
    fake.force = Some(Arc::new(|h: &[u32]| (h.len() >= 70).then_some(EOG)));
    let mut s = session_with(fake, cfg());
    let p: Vec<u32> = (0..60).map(|i| 2 + i % 40).collect();

    // EOG: tokens 61..70 evaluated, then EOG sampled -> never passed on.
    let o = run(&mut s, &p, &greedy(100));
    assert_eq!(o.reason, StopReason::Eos);
    assert_eq!(o.tokens.len(), 10);
    assert!(!o.tokens.contains(&EOG));

    // Cancellation after 3 tokens.
    let mut seen = 0;
    let (stats, reason) = s
        .generate(&p, &greedy(100), &is_eog, &mut |_| {
            seen += 1;
            seen < 3
        })
        .unwrap();
    assert_eq!(reason, StopReason::Cancelled);
    assert_eq!(stats.completion_tokens, 3);

    // max_tokens.
    let o = run(&mut s, &p, &greedy(4));
    assert_eq!((o.reason, o.tokens.len()), (StopReason::Length, 4));
    let o = run(&mut s, &p, &greedy(0));
    assert_eq!((o.reason, o.tokens.len()), (StopReason::Length, 0));
}

#[test]
fn context_full_and_overflow() {
    let (fake, _log) = Fake::new(64);
    let mut s = session_with(fake, cfg());
    let p: Vec<u32> = (0..60).map(|i| 2 + i % 40).collect();
    let o = run(&mut s, &p, &greedy(100));
    assert_eq!(o.reason, StopReason::Length);
    assert_eq!(o.tokens.len(), 5); // 60 + 4 evaluated = 64, 5th sampled
    let long: Vec<u32> = (0..65).map(|i| 2 + i % 40).collect();
    assert!(s
        .generate(&long, &greedy(1), &is_eog, &mut |_| true)
        .is_err());
    let full: Vec<u32> = (0..64).map(|i| 3 + i % 40).collect();
    let o = run(&mut s, &full, &greedy(100));
    assert_eq!((o.reason, o.tokens.len()), (StopReason::Length, 1));
    assert!(s.generate(&[], &greedy(1), &is_eog, &mut |_| true).is_err());
}

/// Random conversation-like workload: caching must never change results.
#[test]
fn caching_is_transparent() {
    let (fake, _log) = Fake::new(4096);
    let mut c = cfg();
    c.max_snapshots = 3;
    c.snapshot_interval = 32;
    let mut s = session_with(fake, c);
    let mut rng: u64 = 12345;
    let mut next = |m: u64| {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 33) % m
    };
    let mut history: Vec<Vec<u32>> = vec![chat(1, 40, &[user(1, 8)])];
    let (mut total, mut evaluated) = (0, 0);
    for i in 0..40 {
        let base = history[next(history.len() as u64) as usize].clone();
        let p = match next(4) {
            0 => base.clone(),                                          // repeat
            1 => base[..1 + next(base.len() as u64) as usize].to_vec(), // prefix
            2 => {
                let mut q = base.clone();
                q.extend(user(i, 1 + next(20) as usize)); // extension
                q
            }
            _ => {
                let cut = next(base.len() as u64) as usize;
                let mut q = base[..cut].to_vec();
                q.extend(user(i + 100, 1 + next(30) as usize)); // branch
                q
            }
        };
        let params = GenParams {
            max_tokens: 1 + next(6) as usize,
            temperature: if next(2) == 0 { 0.0 } else { 0.9 },
            seed: Some(i as u64),
            ..Default::default()
        };
        let o = run(&mut s, &p, &params);
        total += p.len();
        evaluated += o.eval_tokens;
        assert_eq!(o.tokens, reference(&p, &params), "request {i}");
        assert!(s.snapshots().len() <= 3);
        let mut grown = p.clone();
        grown.extend(&o.tokens);
        history.push(grown);
    }
    // Budget 3 on a random branching workload: few hits, but some.
    assert!(
        evaluated < total,
        "cache never used: {evaluated} of {total}"
    );
}
