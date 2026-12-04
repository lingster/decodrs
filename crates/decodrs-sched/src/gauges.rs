//! Lock-free copy of what the scheduler tracks, for `/metrics`.
//!
//! The scheduler lives on its own thread and is never shared; after each
//! step that thread stores its numbers here (relaxed atomics), and any other
//! thread reads them without taking a lock or waiting for a pass.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use decodrs_api::EngineMetric;

use crate::sched::Scheduler;

#[derive(Debug, Default)]
pub struct SchedGauges {
    live: AtomicU64,
    queued: AtomicU64,
    checkpoints: AtomicU64,
    pool_used_bytes: AtomicU64,
    pool_free_bytes: AtomicU64,
    passes: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    checkpoints_made: AtomicU64,
    evictions: AtomicU64,
    preemptions: AtomicU64,
    prefix_waits: AtomicU64,
}

impl SchedGauges {
    /// Store the scheduler's current numbers.
    pub fn update(&self, s: &Scheduler) {
        let st = s.stats();
        let a = s.allocator();
        self.live.store(s.n_live() as u64, Relaxed);
        self.queued.store(s.n_queued() as u64, Relaxed);
        self.checkpoints.store(s.tree().len() as u64, Relaxed);
        self.pool_used_bytes.store(a.used_bytes(), Relaxed);
        self.pool_free_bytes.store(a.free_bytes(), Relaxed);
        self.passes.store(st.passes as u64, Relaxed);
        self.prompt_tokens.store(st.prompt_tokens as u64, Relaxed);
        self.cached_tokens.store(st.cached_tokens as u64, Relaxed);
        self.checkpoints_made.store(st.checkpoints_made as u64, Relaxed);
        self.evictions.store(st.evictions as u64, Relaxed);
        self.preemptions.store(st.preemptions as u64, Relaxed);
        self.prefix_waits.store(st.prefix_waits as u64, Relaxed);
    }

    /// The numbers as [`EngineMetric`]s (no label).
    pub fn metrics(&self) -> Vec<EngineMetric> {
        let m = |name, help, counter, a: &AtomicU64| EngineMetric { name, help, counter, label: None, value: a.load(Relaxed) as f64 };
        vec![
            m("decodrs_sched_live_sequences", "Sequences being evaluated or generating.", false, &self.live),
            m("decodrs_sched_queued_requests", "Requests admitted to the scheduler but not yet running.", false, &self.queued),
            m("decodrs_sched_checkpoints", "Prefix-cache checkpoints held.", false, &self.checkpoints),
            m("decodrs_sched_pool_used_bytes", "Sequence pool bytes in use.", false, &self.pool_used_bytes),
            m("decodrs_sched_pool_free_bytes", "Sequence pool bytes free.", false, &self.pool_free_bytes),
            m("decodrs_sched_passes_total", "Forward passes run.", true, &self.passes),
            m("decodrs_sched_prompt_tokens_total", "Prompt tokens of admitted requests.", true, &self.prompt_tokens),
            m("decodrs_sched_cached_tokens_total", "Prompt tokens found in the prefix cache.", true, &self.cached_tokens),
            m("decodrs_sched_checkpoints_made_total", "Checkpoints created.", true, &self.checkpoints_made),
            m("decodrs_sched_evictions_total", "Checkpoints evicted.", true, &self.evictions),
            m("decodrs_sched_preemptions_total", "Requests preempted and recomputed.", true, &self.preemptions),
            m("decodrs_sched_prefix_waits_total", "Requests that waited for another's in-flight prefix.", true, &self.prefix_waits),
        ]
    }
}
