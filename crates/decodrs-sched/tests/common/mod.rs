//! Shared test helpers: a collecting sink, the single-sequence reference
//! (`decodrs_engine::Session` over `FakeForward`), a xorshift.

#![allow(dead_code)]

pub mod agentbench;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use decodrs_api::{GenParams, StopReason};
use decodrs_engine::{CacheConfig, Session};
use decodrs_sched::fake::{is_eog, FakeConfig, FakeForward, BND, EOG};
use decodrs_sched::{Finished, TokenSink, VirtualClock};

pub struct Xs(pub u64);

impl Xs {
    pub fn new(seed: u64) -> Self {
        Xs(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
    pub fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u64) as usize]
    }
    pub fn chance(&mut self, pct: u64) -> bool {
        self.below(100) < pct
    }
}

/// What a request produced.
#[derive(Default)]
pub struct Outcome {
    pub tokens: Vec<u32>,
    pub result: Option<Result<Finished, String>>,
}

#[derive(Clone, Default)]
pub struct Handle {
    pub out: Arc<Mutex<Outcome>>,
    pub cancel: Arc<AtomicBool>,
}

impl Handle {
    pub fn tokens(&self) -> Vec<u32> {
        self.out.lock().unwrap().tokens.clone()
    }
    pub fn done(&self) -> bool {
        self.out.lock().unwrap().result.is_some()
    }
    pub fn finished(&self) -> Finished {
        self.out.lock().unwrap().result.clone().expect("done").expect("ok")
    }
    pub fn reason(&self) -> StopReason {
        self.finished().reason
    }
}

/// Collects tokens; `token` returns false once `cancel_after` tokens came.
pub struct Collect {
    pub h: Handle,
    pub cancel_after: Option<usize>,
}

impl TokenSink for Collect {
    fn token(&mut self, t: u32) -> bool {
        let mut o = self.h.out.lock().unwrap();
        assert!(o.result.is_none(), "token after done");
        o.tokens.push(t);
        self.cancel_after.is_none_or(|k| o.tokens.len() < k)
    }
    fn done(&mut self, r: Result<Finished, String>) {
        let mut o = self.h.out.lock().unwrap();
        assert!(o.result.is_none(), "done twice");
        o.result = Some(r);
    }
    fn cancelled(&self) -> bool {
        self.h.cancel.load(Ordering::Relaxed)
    }
}

pub fn sink(cancel_after: Option<usize>) -> (Box<dyn TokenSink>, Handle) {
    let h = Handle::default();
    (Box::new(Collect { h: h.clone(), cancel_after }), h)
}

pub fn eog_fn() -> Arc<dyn Fn(u32) -> bool + Send + Sync> {
    Arc::new(is_eog)
}

pub fn vclock() -> Arc<VirtualClock> {
    Arc::new(VirtualClock::default())
}

/// The request alone on a fresh single-sequence forward, no cache.
pub fn reference(cfg: &FakeConfig, prompt: &[u32], params: &GenParams, cancel_after: Option<usize>) -> (Vec<u32>, StopReason) {
    let f = FakeForward::new(cfg.clone());
    let mut s = Session::new(Box::new(f), CacheConfig { max_snapshots: 0, ..Default::default() }, vec![EOG, BND]);
    let mut p = params.clone();
    p.cache_prompt = false;
    let mut out = Vec::new();
    let (_, reason) = s
        .generate(prompt, &p, &is_eog, &mut |t| {
            out.push(t);
            cancel_after.is_none_or(|k| out.len() < k)
        })
        .expect("reference generate");
    (out, reason)
}

pub fn greedy(max_tokens: usize) -> GenParams {
    GenParams { max_tokens, temperature: 0.0, draft: true, ..Default::default() }
}
