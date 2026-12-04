//! `DECODRS_SCHED_TRACE=1`: a log line for every checkpoint evicted (what,
//! why, how stale) and for every admission (where it resumed), and, when an
//! admitted prompt would have resumed deeper from a checkpoint evicted
//! earlier, which eviction cost it how many tokens. For finding why a
//! second benchmark run evaluates more prompt tokens than the first.

use crate::tree::CkptKind;

pub(crate) struct Evicted {
    tokens: Vec<u32>,
    kind: CkptKind,
    req: u64,
    tick: u64,
    why: &'static str,
}

#[derive(Default)]
pub(crate) struct EvictTrace {
    pub on: bool,
    /// What the scheduler is making room for (set before an eviction can happen).
    pub why: &'static str,
    evicted: Vec<Evicted>,
}

impl EvictTrace {
    pub fn from_env() -> Self {
        EvictTrace { on: std::env::var("DECODRS_SCHED_TRACE").is_ok_and(|v| v == "1"), why: "", evicted: Vec::new() }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evict(&mut self, tokens: Vec<u32>, kind: CkptKind, req: u64, last_used: u64, now: u64, stale_before: u64) {
        if !self.on {
            return;
        }
        eprintln!(
            "sched trace: tick {now}: evict {kind:?} at depth {} (request {req}, last used tick {last_used}{}) for {}",
            tokens.len(),
            if last_used < stale_before { ", stale" } else { "" },
            self.why
        );
        self.evicted.push(Evicted { tokens, kind, req, tick: now, why: self.why });
    }

    /// Request `id` starts at `depth` of `prompt`.
    pub fn admit(&mut self, id: u64, prompt: &[u32], depth: usize, now: u64) {
        if !self.on {
            return;
        }
        let lost = self.evicted.iter().filter(|e| e.tokens.len() > depth && prompt.len() > e.tokens.len() && prompt.starts_with(&e.tokens)).max_by_key(|e| e.tokens.len());
        match lost {
            Some(e) => eprintln!(
                "sched trace: tick {now}: request {id} resumes at {depth} of {}; the {:?} checkpoint at {} (request {}) evicted at tick {} for {} would have saved {} tokens",
                prompt.len(),
                e.kind,
                e.tokens.len(),
                e.req,
                e.tick,
                e.why,
                e.tokens.len() - depth
            ),
            None => eprintln!("sched trace: tick {now}: request {id} resumes at {depth} of {}", prompt.len()),
        }
    }
}
