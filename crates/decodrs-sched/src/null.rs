//! [`NullForward`]: a model that computes nothing and takes a set time per
//! pass (`a + b * rows` microseconds), for measuring everything around the
//! model (scheduler, server, HTTP) without a device. Each entry that wants
//! logits gets one candidate, a token id that varies with the position.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use decodrs_api::Logits;

use crate::forward::{BatchCaps, BatchForward, PageId, SeqId, SeqOut, SeqRows, SlotId};

pub struct NullForward {
    caps: BatchCaps,
    /// Microseconds per pass and per row.
    pub a_us: f64,
    pub b_us: f64,
    open: HashSet<SeqId>,
}

impl NullForward {
    pub fn new(caps: BatchCaps, a_us: f64, b_us: f64) -> Self {
        NullForward { caps, a_us, b_us, open: HashSet::new() }
    }

    /// `"a,b"` (microseconds), e.g. from an environment variable.
    pub fn parse_times(s: &str) -> Option<(f64, f64)> {
        let (a, b) = s.split_once(',')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    }
}

impl BatchForward for NullForward {
    fn caps(&self) -> BatchCaps {
        self.caps.clone()
    }
    fn seq_open(&mut self, seq: SeqId, _slot: Option<SlotId>, _from: Option<SlotId>, _pos: usize) -> Result<(), String> {
        self.open.insert(seq).then_some(()).ok_or_else(|| format!("null: {seq:?} already open"))
    }
    fn seq_close(&mut self, seq: SeqId) {
        self.open.remove(&seq);
    }
    fn save_state(&mut self, _seq: SeqId, _dst: SlotId) -> Result<(), String> {
        Ok(())
    }
    fn copy_page(&mut self, _src: PageId, _dst: PageId, _n: usize) -> Result<(), String> {
        Ok(())
    }
    fn eval_batch(&mut self, rows: &[SeqRows<'_>]) -> Result<Vec<SeqOut>, String> {
        let t = Instant::now();
        let n: usize = rows.iter().map(|r| r.rows()).sum();
        let dt = Duration::from_secs_f64((self.a_us + self.b_us * n as f64) * 1e-6);
        // spin the last stretch: sleep alone overshoots by tens of microseconds
        if dt > Duration::from_micros(200) {
            std::thread::sleep(dt - Duration::from_micros(150));
        }
        while t.elapsed() < dt {
            std::hint::spin_loop();
        }
        let vocab = self.caps.n_vocab.max(2) as u32;
        Ok(rows
            .iter()
            .map(|r| {
                let tok = 1000 + (r.pos + r.tokens.len()) as u32 * 7919 % (vocab - 1000).max(1);
                SeqOut { logits: r.logits.map(|_| Logits::Sparse(vec![(tok % vocab, 0.0)])), draft: None }
            })
            .collect())
    }
    fn draft_resolve(&mut self, _seq: SeqId, _accepted: bool) {}
}
