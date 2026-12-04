//! Host-path profiling of a scheduler thread (`DECODRS_SCHED_PROFILE=N`):
//! [`Timed`] wraps the model and measures the time spent inside its calls;
//! [`StepClock`] reports, every `N` steps, the wall time per step split
//! into the model's time and everything else (admission, row lists,
//! sampling, token delivery, bookkeeping).

use std::time::{Duration, Instant};

use crate::forward::{BatchCaps, BatchForward, PageId, SeqId, SeqOut, SeqRows, SlotId};
use crate::sched::StepTiming;

/// A [`BatchForward`] that adds up the time spent in the model.
pub struct Timed {
    pub inner: Box<dyn BatchForward>,
    pub model: Duration,
    pub rows: usize,
    pub entries: usize,
}

impl Timed {
    pub fn new(inner: Box<dyn BatchForward>) -> Self {
        Timed { inner, model: Duration::ZERO, rows: 0, entries: 0 }
    }
    fn timed<T>(&mut self, f: impl FnOnce(&mut dyn BatchForward) -> T) -> T {
        let t = Instant::now();
        let r = f(self.inner.as_mut());
        self.model += t.elapsed();
        r
    }
}

impl BatchForward for Timed {
    fn caps(&self) -> BatchCaps {
        self.inner.caps()
    }
    fn seq_open(&mut self, seq: SeqId, slot: Option<SlotId>, from: Option<SlotId>, pos: usize) -> Result<(), String> {
        self.timed(|f| f.seq_open(seq, slot, from, pos))
    }
    fn seq_close(&mut self, seq: SeqId) {
        self.timed(|f| f.seq_close(seq))
    }
    fn save_state(&mut self, seq: SeqId, dst: SlotId) -> Result<(), String> {
        self.timed(|f| f.save_state(seq, dst))
    }
    fn copy_page(&mut self, src: PageId, dst: PageId, n: usize) -> Result<(), String> {
        self.timed(|f| f.copy_page(src, dst, n))
    }
    fn eval_batch(&mut self, rows: &[SeqRows<'_>]) -> Result<Vec<SeqOut>, String> {
        self.rows += rows.iter().map(|r| r.rows()).sum::<usize>();
        self.entries += rows.len();
        self.timed(|f| f.eval_batch(rows))
    }
    fn draft_resolve(&mut self, seq: SeqId, accepted: bool) {
        self.timed(|f| f.draft_resolve(seq, accepted))
    }
    fn release(&mut self, pages: &[PageId], slots: &[SlotId]) {
        self.timed(|f| f.release(pages, slots))
    }
}

/// Every `every` steps: steps, wall ms per step, model ms per step, host ms
/// per step, rows and entries per step (to stderr).
pub struct StepClock {
    every: usize,
    steps: usize,
    t0: Instant,
}

impl StepClock {
    /// From `DECODRS_SCHED_PROFILE`, or `None`.
    pub fn from_env() -> Option<Self> {
        let every = std::env::var("DECODRS_SCHED_PROFILE").ok()?.parse().ok().filter(|&n: &usize| n > 0)?;
        Some(StepClock { every, steps: 0, t0: Instant::now() })
    }

    /// After a step: every `every` steps, print the window's figures.
    /// `t` is the scheduler's accumulated phase timing.
    pub fn tick(&mut self, f: &mut Timed, t: &mut StepTiming) {
        self.steps += 1;
        if self.steps < self.every {
            return;
        }
        let n = self.steps as f64;
        let us = |d: Duration| d.as_secs_f64() * 1e6 / n;
        let wall = self.t0.elapsed().as_secs_f64() * 1e6 / n;
        let model = us(f.model);
        let (admit, plan, post) = (us(t.admit), us(t.plan), us(t.pass) - model);
        let entries = f.entries as f64 / n;
        eprintln!(
            "sched profile: {} steps, us/step: wall {wall:.0} = model {model:.0} + host {:.0} [admit {admit:.0}, plan {plan:.0}, after the model (sampling, delivery, tree) {post:.0}, loop {:.0}]; {:.1} rows, {entries:.1} entries per step; host us per entry {:.2}",
            self.steps,
            wall - model,
            wall - model - admit - plan - post,
            f.rows as f64 / n,
            (wall - model) / entries.max(1.0)
        );
        self.idle(f, t);
    }

    /// The scheduler went idle: restart the window.
    pub fn idle(&mut self, f: &mut Timed, t: &mut StepTiming) {
        (self.steps, self.t0, f.model, f.rows, f.entries) = (0, Instant::now(), Duration::ZERO, 0, 0);
        *t = StepTiming::default();
    }
}
