//! Building one pass: a pure function from the live sequences' phases to the
//! rows of the next pass (design section 5).
//!
//! 1. Every decoding sequence gets its row.
//! 2. Draft rows, oldest decoder first, while the pass has fewer than
//!    [`PassLimits::draft_below`] rows.
//! 3. Prefill rows fill the rest, oldest request first, in chunks of at most
//!    [`PassLimits::prefill_chunk`] that also stop at the sequence's next
//!    checkpoint position, up to [`PassLimits::mixed_row_cap`] rows when the
//!    pass has decode rows and [`PassLimits::row_cap`] when it has none.

use crate::forward::RowKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassLimits {
    /// Rows per pass when nothing decodes (today's prefill pass).
    pub row_cap: usize,
    /// Rows per pass when something decodes: prefill rows beyond the decode
    /// rows lengthen every decoder's step, so this is usually smaller.
    pub mixed_row_cap: usize,
    /// Prompt tokens of one sequence per pass.
    pub prefill_chunk: usize,
    /// A draft row is added only while the pass has fewer rows than this
    /// (the bandwidth-bound row count of design section 4, open question 1).
    pub draft_below: usize,
    /// When true and prompt rows are waiting, fill `row_cap` with prefill rows
    /// first (then any remaining capacity with decode rows), keeping decode
    /// entries first in the returned plan. Cuts burst TTFT on small models.
    pub prefill_first: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqPhase {
    /// Generating; `can_draft`: drafting is on for the request and there is
    /// room for two more positions.
    Decode { can_draft: bool },
    /// Prompt tokens left, and how many until the next checkpoint position
    /// (a chunk must stop there so the state can be saved).
    Prefill { remaining: usize, until_ckpt: usize },
}

/// One live sequence as the pass builder sees it. `req` orders by age
/// (smaller = older).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeqState {
    pub req: u64,
    pub phase: SeqPhase,
}

/// The rows of one sequence in the planned pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPlan {
    pub req: u64,
    pub kind: RowKind,
    /// Tokens (prompt tokens for prefill, 1 for decode).
    pub n: usize,
    /// One extra speculative row.
    pub draft: bool,
}

impl RowPlan {
    pub fn rows(&self) -> usize {
        self.n + self.draft as usize
    }
}

/// The rows of the next pass. Decode entries first (oldest first), then
/// prefill entries (oldest first). Assumes the decoders fit in `row_cap`
/// (the scheduler caps live sequences at it); if they do not, the oldest get
/// rows.
pub fn build_pass(seqs: &[SeqState], lim: &PassLimits) -> Vec<RowPlan> {
    let mut order: Vec<&SeqState> = seqs.iter().collect();
    order.sort_by_key(|s| s.req);
    if lim.prefill_first && order.iter().any(|s| matches!(s.phase, SeqPhase::Prefill { .. })) {
        let mut pre_plan: Vec<RowPlan> = Vec::new();
        let mut pre_rows = 0usize;
        for s in &order {
            if let SeqPhase::Prefill { remaining, until_ckpt } = s.phase {
                debug_assert!(remaining > 0 && until_ckpt > 0);
                let n = remaining.min(until_ckpt).min(lim.prefill_chunk).min(lim.row_cap - pre_rows);
                if n == 0 {
                    break;
                }
                pre_plan.push(RowPlan { req: s.req, kind: RowKind::Prefill, n, draft: false });
                pre_rows += n;
            }
        }
        let mut plan: Vec<RowPlan> = Vec::new();
        let mut rows = pre_rows;
        for s in &order {
            if let SeqPhase::Decode { .. } = s.phase {
                if rows < lim.row_cap {
                    plan.push(RowPlan { req: s.req, kind: RowKind::Decode, n: 1, draft: false });
                    rows += 1;
                }
            }
        }
        plan.extend(pre_plan);
        return plan;
    }
    let mut plan: Vec<RowPlan> = Vec::new();
    let mut rows = 0usize;
    for s in &order {
        if let SeqPhase::Decode { .. } = s.phase {
            if rows < lim.row_cap {
                plan.push(RowPlan { req: s.req, kind: RowKind::Decode, n: 1, draft: false });
                rows += 1;
            }
        }
    }
    let n_decode = plan.len();
    for (i, s) in order.iter().filter(|s| matches!(s.phase, SeqPhase::Decode { .. })).take(n_decode).enumerate() {
        if rows >= lim.draft_below || rows >= lim.row_cap {
            break;
        }
        if let SeqPhase::Decode { can_draft: true } = s.phase {
            plan[i].draft = true;
            rows += 1;
        }
    }
    let cap = if n_decode > 0 { lim.mixed_row_cap.min(lim.row_cap).max(rows) } else { lim.row_cap };
    for s in &order {
        if let SeqPhase::Prefill { remaining, until_ckpt } = s.phase {
            debug_assert!(remaining > 0 && until_ckpt > 0);
            let n = remaining.min(until_ckpt).min(lim.prefill_chunk).min(cap - rows);
            if n == 0 {
                break;
            }
            plan.push(RowPlan { req: s.req, kind: RowKind::Prefill, n, draft: false });
            rows += n;
        }
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lim() -> PassLimits {
        PassLimits { row_cap: 256, mixed_row_cap: 32, prefill_chunk: 64, draft_below: 4, prefill_first: false }
    }
    fn dec(req: u64, can_draft: bool) -> SeqState {
        SeqState { req, phase: SeqPhase::Decode { can_draft } }
    }
    fn pre(req: u64, remaining: usize, until_ckpt: usize) -> SeqState {
        SeqState { req, phase: SeqPhase::Prefill { remaining, until_ckpt } }
    }
    fn summary(p: &[RowPlan]) -> Vec<(u64, usize, bool)> {
        p.iter().map(|r| (r.req, r.n, r.draft)).collect()
    }

    #[test]
    fn single_sequence_is_todays_pass() {
        // prefill alone: a chunk, cut at the checkpoint
        assert_eq!(summary(&build_pass(&[pre(1, 1000, 1000)], &lim())), vec![(1, 64, false)]);
        assert_eq!(summary(&build_pass(&[pre(1, 1000, 10)], &lim())), vec![(1, 10, false)]);
        assert_eq!(summary(&build_pass(&[pre(1, 7, 100)], &lim())), vec![(1, 7, false)]);
        // decode alone: one row, plus its draft
        assert_eq!(summary(&build_pass(&[dec(1, true)], &lim())), vec![(1, 1, true)]);
        assert_eq!(summary(&build_pass(&[dec(1, false)], &lim())), vec![(1, 1, false)]);
    }

    #[test]
    fn decode_first_drafts_below_threshold_prefill_fills_oldest_first() {
        let seqs = [pre(2, 100, 100), dec(5, true), dec(3, true), pre(1, 20, 5), dec(4, true), dec(6, false)];
        let p = build_pass(&seqs, &lim());
        // 4 decoders: no drafts (4 rows, not below 4); prefill oldest first,
        // req 1 stops at its checkpoint, req 2 takes the rest up to 32 rows
        assert_eq!(summary(&p), vec![(3, 1, false), (4, 1, false), (5, 1, false), (6, 1, false), (1, 5, false), (2, 23, false)]);
        assert!(p[..4].iter().all(|r| r.kind == RowKind::Decode));
        // two decoders: drafts while under 4 rows
        let p = build_pass(&[dec(2, true), dec(1, true), pre(3, 100, 100)], &lim());
        assert_eq!(summary(&p), vec![(1, 1, true), (2, 1, true), (3, 28, false)]);
        let p = build_pass(&[dec(2, true), dec(1, false), dec(7, true)], &lim());
        assert_eq!(summary(&p), vec![(1, 1, false), (2, 1, true), (7, 1, false)]);
    }

    #[test]
    fn mixed_cap_never_starves_decoders() {
        let l = PassLimits { row_cap: 8, mixed_row_cap: 2, prefill_chunk: 64, draft_below: 1, prefill_first: false };
        let seqs: Vec<SeqState> = (0..5).map(|i| dec(i, true)).chain([pre(9, 50, 50)]).collect();
        let p = build_pass(&seqs, &l);
        assert_eq!(p.len(), 5); // every decoder, no room for prefill
        let p = build_pass(&[pre(9, 50, 50), pre(10, 50, 50)], &l);
        assert_eq!(summary(&p), vec![(9, 8, false)]);
    }

    #[test]
    fn prefill_first_drains_prompt_backlog_and_keeps_decoders_leading() {
        let l = PassLimits { row_cap: 10, mixed_row_cap: 4, prefill_chunk: 64, draft_below: 1, prefill_first: true };
        // 6 prefill rows fit first, leaving room for 4 of 5 decoders; decoders appear first in plan
        let seqs = [dec(1, false), dec(2, false), dec(3, false), dec(4, false), dec(5, false), pre(6, 6, 6)];
        let p = build_pass(&seqs, &l);
        assert_eq!(summary(&p), vec![(1, 1, false), (2, 1, false), (3, 1, false), (4, 1, false), (6, 6, false)]);
        assert!(p[..4].iter().all(|r| r.kind == RowKind::Decode));
        assert_eq!(p[4].kind, RowKind::Prefill);
        // Large prefill fills the whole row_cap
        let p = build_pass(&[dec(1, false), pre(2, 20, 20)], &l);
        assert_eq!(summary(&p), vec![(2, 10, false)]);
    }
}
