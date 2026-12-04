//! The shape of `bench/agentbench.py` against the fake, at the sizes of the
//! measured Inkling run (pool of 764 units, a state slot of 26, pages of 256
//! positions, 8 sequences at once): a lead agent (two turns, then two more
//! after its subagents), six subagents with five turns each, 34 requests
//! over one system prompt. Replies are scripted, as in the benchmark, so a
//! request extends the previous *prompt* of its conversation, never the
//! reply the model gave.

use decodrs_sched::fake::{FakeBatchForward, FakeConfig, BND, EOG};
use decodrs_sched::{BatchForward, SchedConfig, Scheduler};

use super::{eog_fn, greedy, sink, vclock, Handle, Xs};

/// Tokens the model generates per request.
const REPLY: usize = 80;

pub fn fake_cfg() -> FakeConfig {
    FakeConfig { n_vocab: 48, n_ctx: 65536, max_rows: 256, page_size: 256, page_bytes: 8, state_bytes: 208, budget_bytes: 6112, draft_accuracy: None, eog_every: 0 }
}

/// What `decodrs-server -np 8` sets, the rest default.
pub fn sched_cfg() -> SchedConfig {
    SchedConfig { max_live: 8, boundary: vec![EOG, BND], check_invariants: true, ..SchedConfig::default() }
}

pub fn scheduler() -> (Scheduler, FakeBatchForward) {
    let (fake, _) = FakeBatchForward::new(fake_cfg());
    let s = Scheduler::new(fake.caps(), sched_cfg(), eog_fn(), vclock());
    (s, fake)
}

fn toks(seed: u64, n: usize) -> Vec<u32> {
    let mut x = Xs::new(seed);
    (0..n).map(|_| 2 + x.below(40) as u32).collect()
}

fn with(mut base: Vec<u32>, seed: u64, n: usize) -> Vec<u32> {
    base.extend(toks(seed, n));
    base
}

/// The next prompt of a conversation: the scripted reply, a message
/// boundary, a tool result (`n` tokens in all).
fn next_turn(prompt: &[u32], seed: u64, n: usize) -> Vec<u32> {
    let mut p = with(prompt.to_vec(), seed, REPLY + 30);
    p.push(BND);
    with(p, seed + 1, n - REPLY - 31)
}

/// One request of a run.
pub struct Turn {
    pub name: String,
    pub prompt_len: usize,
    pub cached: usize,
}

/// A run's requests in submission order.
pub struct Run(pub Vec<Turn>);

impl Run {
    /// Prompt tokens evaluated (the benchmark's "evaluated").
    pub fn evaluated(&self) -> usize {
        self.0.iter().map(|t| t.prompt_len - t.cached).sum()
    }
    pub fn turn(&self, name: &str) -> &Turn {
        self.0.iter().find(|t| t.name == name).expect("turn")
    }
    pub fn report(&self) -> String {
        self.0.iter().map(|t| format!("{} {}/{}", t.name, t.cached, t.prompt_len)).collect::<Vec<_>>().join(", ")
    }
}

struct Driver<'a> {
    s: &'a mut Scheduler,
    f: &'a mut FakeBatchForward,
    pending: Vec<(String, usize, Handle)>,
    done: Vec<Turn>,
}

impl Driver<'_> {
    fn submit(&mut self, name: String, prompt: &[u32]) {
        let (sk, h) = sink(None);
        self.s.submit(prompt.to_vec(), greedy(REPLY), sk).unwrap();
        self.pending.push((name, prompt.len(), h));
    }
    fn steps(&mut self, n: usize) {
        for _ in 0..n {
            self.s.step(self.f);
        }
    }
    fn drain(&mut self) {
        let mut steps = 0;
        while !self.s.is_idle() {
            self.s.step(self.f);
            steps += 1;
            assert!(steps < 1_000_000);
        }
        for (name, prompt_len, h) in self.pending.drain(..) {
            self.done.push(Turn { name, prompt_len, cached: h.finished().counters.cached_tokens });
        }
    }
}

/// Run the benchmark once. Runs with different `salt`s share the first
/// 6,000 tokens (the tool definitions) and nothing after.
pub fn run(s: &mut Scheduler, f: &mut FakeBatchForward, salt: u64) -> Run {
    let k = salt * 1000;
    let system = with(toks(7, 6000), k + 1, 3000);
    let mut lead = with(system.clone(), k + 2, 3002);
    let shared = with(system, k + 3, 2851);
    let mut subs: Vec<Vec<u32>> = (0..6).map(|a| with(shared.clone(), k + 10 + a, 74 + 11 * a as usize)).collect();
    let mut d = Driver { s, f, pending: Vec::new(), done: Vec::new() };
    for t in 0..2 {
        d.submit(format!("lead.{t}"), &lead);
        d.drain();
        lead = next_turn(&lead, k + 20 + 2 * t, 500);
    }
    for t in 0..5 {
        for (a, c) in subs.iter_mut().enumerate() {
            d.submit(format!("sub{a}.{t}"), c);
            d.steps(2);
            *c = next_turn(c, k + 100 + 20 * t + 2 * a as u64, 400 + 17 * a);
        }
        d.drain();
    }
    // the lead comes back with its subagents' results
    lead = with(lead, k + 30, 1168);
    for t in 2..4 {
        d.submit(format!("lead.{t}"), &lead);
        d.drain();
        lead = next_turn(&lead, k + 20 + 2 * t, 500);
    }
    d.s.check().unwrap();
    Run(d.done)
}
