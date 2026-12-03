//! A fake model for tests and the simulator: [`FakeBatchForward`] (the
//! batched contract, checked loudly) and [`FakeForward`] (today's
//! single-sequence [`Forward`], the reference).
//!
//! The logits after a history are a deterministic function of the *whole*
//! history (an FNV hash of every token, read back through the page table)
//! and of a simulated recurrent state (a different hash folded token by
//! token, kept in a state slot). So any bookkeeping mistake changes the
//! output: a wrong fork point, a stale or foreign page, a row applied to the
//! wrong sequence, a state restored from the wrong checkpoint. Contract
//! violations panic: reading a released page or an unwritten position,
//! writing a position that is already written (evaluating into a shared,
//! immutable page), a sequence twice in a pass, rows out of order, more rows
//! than the cap, more memory live than the budget, a state slot used by two
//! sequences, a restore at a position other than the checkpoint's.
//!
//! With `state_bytes == 0` the fake has no recurrent state: the history
//! read from the pages alone decides the logits, and a sequence may be
//! opened at any position.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use decodrs_api::{Forward, Logits, SnapshotId};

use crate::clock::VirtualClock;
use crate::forward::{BatchCaps, BatchForward, PageId, RowKind, SeqId, SeqOut, SeqRows, SlotId};

/// End-of-generation token of the fake vocabulary.
pub const EOG: u32 = 0;
/// Message boundary (like `<|im_end|>`: also end-of-generation).
pub const BND: u32 = 1;

pub fn is_eog(t: u32) -> bool {
    t == EOG || t == BND
}

#[derive(Clone, Debug)]
pub struct FakeConfig {
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub max_rows: usize,
    pub page_size: usize,
    pub page_bytes: u64,
    /// 0 = no recurrent state.
    pub state_bytes: u64,
    pub budget_bytes: u64,
    /// `Some(p)`: a draft head whose guess is the greedy next token `p`% of
    /// the time. `None`: no draft head.
    pub draft_accuracy: Option<u32>,
    /// EOG is the arg-max after about one history in `eog_every` (0 = never).
    pub eog_every: u64,
}

impl Default for FakeConfig {
    fn default() -> Self {
        Self {
            n_vocab: 48,
            n_ctx: 4096,
            max_rows: 256,
            page_size: 16,
            page_bytes: 16,
            state_bytes: 64,
            budget_bytes: 1 << 20,
            draft_accuracy: Some(70),
            eog_every: 0,
        }
    }
}

/// Assumed pass cost for the simulator: `pass_s + row_s * rows`, plus copies.
#[derive(Clone, Copy, Debug)]
pub struct CostModel {
    pub pass_s: f64,
    pub row_s: f64,
    /// Device copy bandwidth for page and state copies (bytes per second).
    pub copy_bytes_per_s: f64,
}

const S0: u64 = 0x5eed_0f5e_ed0f_5eed;

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const H0: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(h: u64, t: u32) -> u64 {
    (h ^ t as u64).wrapping_mul(0x100_0000_01b3)
}

/// The recurrent state after one more token.
fn state_step(s: u64, t: u32) -> u64 {
    mix(s ^ (t as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407))
}

/// History hash and state after `tokens` from the start.
pub fn digest(tokens: &[u32], recurrent: bool) -> (u64, u64) {
    let mut h = H0;
    let mut s = S0;
    for &t in tokens {
        h = fnv(h, t);
        if recurrent {
            s = state_step(s, t);
        }
    }
    (h, s)
}

fn logits_of(cfg: &FakeConfig, h: u64, s: u64) -> Vec<f32> {
    let base = mix(h ^ s.rotate_left(17));
    let mut l: Vec<f32> = (0..cfg.n_vocab as u64).map(|i| (mix(base ^ i.wrapping_mul(0x1000_0001)) % 10_000) as f32 / 1500.0).collect();
    l[BND as usize] = -50.0;
    l[EOG as usize] = if cfg.eog_every > 0 && base.is_multiple_of(cfg.eog_every) { 50.0 } else { -50.0 };
    l
}

fn argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for (i, v) in l.iter().enumerate() {
        if *v > l[b] {
            b = i;
        }
    }
    b as u32
}

/// The draft head's guess for the token after a history (h, s).
fn guess_of(cfg: &FakeConfig, h: u64, s: u64) -> u32 {
    let acc = cfg.draft_accuracy.unwrap_or(0) as u64;
    let am = argmax(&logits_of(cfg, h, s));
    let r = mix(h ^ s ^ 0xd1a7);
    if r % 100 < acc {
        am
    } else {
        ((am as u64 + 1 + (r >> 8) % 3) % cfg.n_vocab as u64) as u32
    }
}

// ------------------------------------------------------------ batched fake

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Empty,
    Spec(u32),
    Tok(u32),
}

#[derive(Debug)]
struct Page {
    live: bool,
    cells: Vec<Cell>,
}

#[derive(Debug)]
struct FSeq {
    slot: Option<SlotId>,
    pos: usize,
    /// State without a slot (no recurrent state): constant.
    pending: Option<(u32, PageId, usize)>,
}

/// One entry of a pass as the fake saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryLog {
    pub seq: SeqId,
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub kind: RowKind,
    /// The guess, when one was evaluated.
    pub guess: Option<u32>,
}

/// What the fake did (shared with the test through an `Arc`).
#[derive(Clone, Debug, Default)]
pub struct FakeLog {
    pub passes: Vec<Vec<EntryLog>>,
    pub prefill_rows: usize,
    pub decode_rows: usize,
    pub draft_rows: usize,
    pub page_copies: usize,
    pub state_copies: usize,
    pub peak_bytes: u64,
    /// Keep every pass in `passes` (off for long simulations).
    pub keep_passes: bool,
    pub n_passes: usize,
}

pub struct FakeBatchForward {
    cfg: FakeConfig,
    pages: Vec<Page>,
    /// (position, state) per slot; None = not live.
    slots: Vec<Option<(usize, u64)>>,
    seqs: HashMap<SeqId, FSeq>,
    log: Arc<Mutex<FakeLog>>,
    cost: Option<(CostModel, Arc<VirtualClock>)>,
}

impl FakeBatchForward {
    pub fn new(cfg: FakeConfig) -> (Self, Arc<Mutex<FakeLog>>) {
        let log = Arc::new(Mutex::new(FakeLog { keep_passes: true, ..Default::default() }));
        let max_pages = (cfg.budget_bytes / cfg.page_bytes) as usize;
        let max_slots = cfg.budget_bytes.checked_div(cfg.state_bytes).unwrap_or(0) as usize;
        let pages = (0..max_pages).map(|_| Page { live: false, cells: vec![Cell::Empty; cfg.page_size] }).collect();
        (Self { cfg, pages, slots: vec![None; max_slots], seqs: HashMap::new(), log: log.clone(), cost: None }, log)
    }

    /// Advance `clock` by `cost` for every pass and copy.
    pub fn with_cost(mut self, cost: CostModel, clock: Arc<VirtualClock>) -> Self {
        self.cost = Some((cost, clock));
        self
    }

    fn recurrent(&self) -> bool {
        self.cfg.state_bytes > 0
    }

    fn live_bytes(&self) -> u64 {
        let p = self.pages.iter().filter(|p| p.live).count() as u64;
        let s = self.slots.iter().filter(|s| s.is_some()).count() as u64;
        p * self.cfg.page_bytes + s * self.cfg.state_bytes
    }

    fn check_budget(&self) {
        let b = self.live_bytes();
        assert!(b <= self.cfg.budget_bytes, "fake: {b} bytes live, budget {}", self.cfg.budget_bytes);
        let mut log = self.log.lock().unwrap();
        log.peak_bytes = log.peak_bytes.max(b);
    }

    fn charge(&self, rows: usize, copy_bytes: u64) {
        if let Some((c, clock)) = &self.cost {
            let mut t = copy_bytes as f64 / c.copy_bytes_per_s;
            if rows > 0 {
                t += c.pass_s + c.row_s * rows as f64;
            }
            clock.advance(t);
        }
    }

    fn page(&self, p: PageId) -> &Page {
        self.pages.get(p.0 as usize).unwrap_or_else(|| panic!("fake: {p:?} out of range"))
    }

    fn slot_state(&self, s: SlotId) -> (usize, u64) {
        self.slots.get(s.0 as usize).copied().flatten().unwrap_or_else(|| panic!("fake: {s:?} is not live"))
    }

    fn slot_in_use(&self, s: SlotId) -> bool {
        self.seqs.values().any(|q| q.slot == Some(s))
    }

    /// Write `cell` at position `q` through `pages`.
    fn write(&mut self, seq: SeqId, pages: &[PageId], q: usize, cell: Cell) -> (PageId, usize) {
        let ps = self.cfg.page_size;
        let pid = pages[q / ps];
        let off = q % ps;
        let page = self.pages.get_mut(pid.0 as usize).unwrap_or_else(|| panic!("fake: {pid:?} out of range"));
        if !page.live {
            assert_eq!(off, 0, "fake: {seq:?} writes position {q} into {pid:?}, which is not in use (stale page table?)");
            page.live = true;
            page.cells.iter_mut().for_each(|c| *c = Cell::Empty);
        }
        assert_eq!(page.cells[off], Cell::Empty, "fake: {seq:?} writes position {q} into {pid:?} slot {off}, already written (a shared, immutable page)");
        page.cells[off] = cell;
        (pid, off)
    }
}

impl BatchForward for FakeBatchForward {
    fn caps(&self) -> BatchCaps {
        BatchCaps {
            n_ctx: self.cfg.n_ctx,
            n_vocab: self.cfg.n_vocab,
            max_rows: self.cfg.max_rows,
            page_size: self.cfg.page_size,
            page_bytes: self.cfg.page_bytes,
            state_bytes: self.cfg.state_bytes,
            budget_bytes: self.cfg.budget_bytes,
            draft: self.cfg.draft_accuracy.is_some(),
        }
    }

    fn seq_open(&mut self, seq: SeqId, slot: Option<SlotId>, from: Option<SlotId>, pos: usize) -> Result<(), String> {
        assert!(!self.seqs.contains_key(&seq), "fake: {seq:?} opened twice");
        assert!(pos <= self.cfg.n_ctx);
        if self.recurrent() {
            let slot = slot.expect("fake: a recurrent model needs a state slot");
            assert!((slot.0 as usize) < self.slots.len(), "fake: {slot:?} out of range");
            assert!(!self.slot_in_use(slot), "fake: {slot:?} already belongs to an open sequence");
            assert!(self.slots[slot.0 as usize].is_none(), "fake: {slot:?} still holds a state (a checkpoint's?)");
            let st = match from {
                Some(f) => {
                    let (n, s) = self.slot_state(f);
                    assert_eq!(n, pos, "fake: {seq:?} opened at {pos} from a checkpoint at {n}");
                    if f != slot {
                        self.log.lock().unwrap().state_copies += 1;
                        self.charge(0, self.cfg.state_bytes);
                    }
                    (n, s)
                }
                None => {
                    assert_eq!(pos, 0, "fake: a recurrent sequence can only start empty at 0");
                    (0, S0)
                }
            };
            self.slots[slot.0 as usize] = Some(st);
        } else {
            assert!(slot.is_none() && from.is_none(), "fake: no recurrent state, no slots");
        }
        self.seqs.insert(seq, FSeq { slot, pos, pending: None });
        self.check_budget();
        Ok(())
    }

    fn seq_close(&mut self, seq: SeqId) {
        let s = self.seqs.remove(&seq).unwrap_or_else(|| panic!("fake: close of unknown {seq:?}"));
        assert!(s.pending.is_none(), "fake: {seq:?} closed with a pending draft");
    }

    fn save_state(&mut self, seq: SeqId, dst: SlotId) -> Result<(), String> {
        assert!(self.recurrent(), "fake: save_state without recurrent state");
        let s = self.seqs.get(&seq).unwrap_or_else(|| panic!("fake: save of unknown {seq:?}"));
        assert!(s.pending.is_none(), "fake: save with a pending draft");
        let st = self.slot_state(s.slot.expect("slot"));
        assert_eq!(st.0, s.pos);
        assert!((dst.0 as usize) < self.slots.len(), "fake: {dst:?} out of range");
        assert!(self.slots[dst.0 as usize].is_none(), "fake: save into live {dst:?}");
        self.slots[dst.0 as usize] = Some(st);
        self.log.lock().unwrap().state_copies += 1;
        self.charge(0, self.cfg.state_bytes);
        self.check_budget();
        Ok(())
    }

    fn copy_page(&mut self, src: PageId, dst: PageId, n: usize) -> Result<(), String> {
        assert!(n > 0 && n <= self.cfg.page_size);
        let cells: Vec<Cell> = {
            let p = self.page(src);
            assert!(p.live, "fake: copy from released {src:?}");
            p.cells[..n].to_vec()
        };
        assert!(cells.iter().all(|c| matches!(c, Cell::Tok(_))), "fake: copy of unwritten positions of {src:?}");
        let d = self.pages.get_mut(dst.0 as usize).unwrap_or_else(|| panic!("fake: {dst:?} out of range"));
        assert!(!d.live, "fake: copy into {dst:?}, which is in use");
        d.live = true;
        d.cells.iter_mut().for_each(|c| *c = Cell::Empty);
        d.cells[..n].copy_from_slice(&cells);
        self.log.lock().unwrap().page_copies += 1;
        self.charge(0, self.cfg.page_bytes);
        self.check_budget();
        Ok(())
    }

    fn eval_batch(&mut self, rows: &[SeqRows<'_>]) -> Result<Vec<SeqOut>, String> {
        let total: usize = rows.iter().map(|r| r.rows()).sum();
        assert!(total > 0, "fake: empty pass");
        assert!(total <= self.cfg.max_rows, "fake: {total} rows, cap {}", self.cfg.max_rows);
        let mut seen: Vec<SeqId> = rows.iter().map(|r| r.seq).collect();
        seen.sort();
        let n_seen = seen.len();
        seen.dedup();
        assert_eq!(seen.len(), n_seen, "fake: a sequence appears twice in one pass");
        let ps = self.cfg.page_size;
        let recurrent = self.recurrent();
        let mut out = Vec::with_capacity(rows.len());
        let mut entries = Vec::new();
        let (mut n_pre, mut n_dec, mut n_draft) = (0, 0, 0);
        for r in rows {
            let (slot, pos, pending) = {
                let s = self.seqs.get(&r.seq).unwrap_or_else(|| panic!("fake: {:?} is not open", r.seq));
                (s.slot, s.pos, s.pending)
            };
            assert!(pending.is_none(), "fake: {:?} has an unresolved draft", r.seq);
            assert_eq!(r.pos, pos, "fake: {:?} rows at {} but the sequence is at {pos} (out of order)", r.seq, r.pos);
            assert!(!r.tokens.is_empty(), "fake: empty entry");
            assert!(r.tokens.iter().all(|&t| (t as usize) < self.cfg.n_vocab));
            let end = pos + r.tokens.len() + r.draft as usize;
            assert!(end <= self.cfg.n_ctx, "fake: context overflow");
            assert!(r.pages.len() >= end.div_ceil(ps), "fake: page table of {:?} does not cover {end} positions", r.seq);
            if r.draft {
                assert!(r.kind == RowKind::Decode && r.tokens.len() == 1, "fake: draft on a non-decode entry");
                assert!(self.cfg.draft_accuracy.is_some(), "fake: draft without a draft head");
            }
            // read the history through the page table
            let mut h = H0;
            for q in 0..pos {
                let p = self.page(r.pages[q / ps]);
                assert!(p.live, "fake: {:?} reads position {q} from released {:?}", r.seq, r.pages[q / ps]);
                match p.cells[q % ps] {
                    Cell::Tok(t) => h = fnv(h, t),
                    c => panic!("fake: {:?} reads position {q} of {:?}: {c:?}", r.seq, r.pages[q / ps]),
                }
            }
            let mut s = if recurrent {
                let (n, s) = self.slot_state(slot.expect("slot"));
                assert_eq!(n, pos, "fake: state of {:?} is at {n}, rows at {pos}", r.seq);
                s
            } else {
                S0
            };
            for (i, &t) in r.tokens.iter().enumerate() {
                self.write(r.seq, r.pages, pos + i, Cell::Tok(t));
                h = fnv(h, t);
                if recurrent {
                    s = state_step(s, t);
                }
            }
            let logits = r.logits.map(|_| Logits::Dense(logits_of(&self.cfg, h, s)));
            let mut draft = None;
            let mut pend = None;
            if r.draft {
                let g = guess_of(&self.cfg, h, s);
                let at = self.write(r.seq, r.pages, end - 1, Cell::Spec(g));
                let (h2, s2) = (fnv(h, g), if recurrent { state_step(s, g) } else { S0 });
                draft = Some((g, Logits::Dense(logits_of(&self.cfg, h2, s2))));
                pend = Some((g, at.0, at.1));
                n_draft += 1;
            }
            match r.kind {
                RowKind::Prefill => n_pre += r.tokens.len(),
                RowKind::Decode => n_dec += r.tokens.len(),
            }
            let npos = pos + r.tokens.len();
            if recurrent {
                self.slots[slot.expect("slot").0 as usize] = Some((npos, s));
            }
            let fs = self.seqs.get_mut(&r.seq).expect("open");
            fs.pos = npos;
            fs.pending = pend;
            entries.push(EntryLog { seq: r.seq, pos, tokens: r.tokens.to_vec(), kind: r.kind, guess: pend.map(|p| p.0) });
            out.push(SeqOut { logits, draft });
        }
        self.check_budget();
        {
            let mut log = self.log.lock().unwrap();
            log.prefill_rows += n_pre;
            log.decode_rows += n_dec;
            log.draft_rows += n_draft;
            log.n_passes += 1;
            if log.keep_passes {
                log.passes.push(entries);
            }
        }
        self.charge(total, 0);
        Ok(out)
    }

    fn draft_resolve(&mut self, seq: SeqId, accepted: bool) {
        let recurrent = self.recurrent();
        let fs = self.seqs.get_mut(&seq).unwrap_or_else(|| panic!("fake: resolve of unknown {seq:?}"));
        let (g, pid, off) = fs.pending.take().unwrap_or_else(|| panic!("fake: resolve of {seq:?} without a pending draft"));
        let slot = fs.slot;
        if accepted {
            fs.pos += 1;
        }
        let pos = fs.pos;
        let page = &mut self.pages[pid.0 as usize];
        assert_eq!(page.cells[off], Cell::Spec(g));
        page.cells[off] = if accepted { Cell::Tok(g) } else { Cell::Empty };
        if accepted && recurrent {
            let i = slot.expect("slot").0 as usize;
            let (_, s) = self.slots[i].expect("live");
            self.slots[i] = Some((pos, state_step(s, g)));
        }
    }

    fn release(&mut self, pages: &[PageId], slots: &[SlotId]) {
        for p in pages {
            let page = self.pages.get_mut(p.0 as usize).unwrap_or_else(|| panic!("fake: {p:?} out of range"));
            page.live = false;
            page.cells.iter_mut().for_each(|c| *c = Cell::Empty);
        }
        for s in slots {
            assert!(!self.slot_in_use(*s), "fake: release of {s:?} while a sequence uses it");
            self.slots[s.0 as usize] = None;
        }
    }
}

impl FakeBatchForward {
    /// Pages and slots still live (should be 0 after everything is dropped).
    pub fn live(&self) -> (usize, usize) {
        (self.pages.iter().filter(|p| p.live).count(), self.slots.iter().filter(|s| s.is_some()).count())
    }
    pub fn open_seqs(&self) -> usize {
        self.seqs.len()
    }
}

// ------------------------------------------------------ single-sequence fake

/// What the reference [`FakeForward`] was asked to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FwdCall {
    /// `n` tokens at position `at`; `draft`: with a speculative second row.
    Eval { at: usize, n: usize, draft: bool },
}

/// Today's single-sequence [`Forward`] over the same logits: the reference
/// the scheduler is compared against (through `decodrs_engine::Session`).
pub struct FakeForward {
    cfg: FakeConfig,
    hist: Vec<u32>,
    h: u64,
    s: u64,
    snaps: HashMap<SnapshotId, (Vec<u32>, u64, u64)>,
    next: SnapshotId,
    pending: Option<u32>,
    pub log: Arc<Mutex<Vec<FwdCall>>>,
}

impl FakeForward {
    pub fn new(cfg: FakeConfig) -> Self {
        Self { cfg, hist: Vec::new(), h: H0, s: S0, snaps: HashMap::new(), next: 1, pending: None, log: Arc::new(Mutex::new(Vec::new())) }
    }
    fn push(&mut self, t: u32) {
        self.hist.push(t);
        self.h = fnv(self.h, t);
        if self.cfg.state_bytes > 0 {
            self.s = state_step(self.s, t);
        }
    }
    fn logits(&self) -> Vec<f32> {
        logits_of(&self.cfg, self.h, self.s)
    }
}

impl Forward for FakeForward {
    fn n_ctx(&self) -> usize {
        self.cfg.n_ctx
    }
    fn n_vocab(&self) -> usize {
        self.cfg.n_vocab
    }
    fn n_past(&self) -> usize {
        self.hist.len()
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.pending = None;
        assert!(!tokens.is_empty() && self.hist.len() + tokens.len() <= self.cfg.n_ctx);
        self.log.lock().unwrap().push(FwdCall::Eval { at: self.hist.len(), n: tokens.len(), draft: false });
        for &t in tokens {
            self.push(t);
        }
        Ok(self.logits())
    }
    fn reset(&mut self) {
        self.pending = None;
        self.hist.clear();
        self.h = H0;
        self.s = S0;
    }
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        self.pending = None;
        let id = self.next;
        self.next += 1;
        self.snaps.insert(id, (self.hist.clone(), self.h, self.s));
        Ok(id)
    }
    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        self.pending = None;
        let (hist, h, s) = self.snaps.get(&id).ok_or("unknown snapshot")?.clone();
        self.hist = hist;
        self.h = h;
        self.s = s;
        Ok(())
    }
    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }
    fn draft(&mut self, token: u32) -> Result<Option<u32>, String> {
        if self.cfg.draft_accuracy.is_none() {
            return Ok(None);
        }
        let h = fnv(self.h, token);
        let s = if self.cfg.state_bytes > 0 { state_step(self.s, token) } else { S0 };
        Ok(Some(guess_of(&self.cfg, h, s)))
    }
    fn eval_draft(&mut self, token: u32, draft: u32) -> Result<Vec<f32>, String> {
        self.pending = None;
        self.log.lock().unwrap().push(FwdCall::Eval { at: self.hist.len(), n: 1, draft: true });
        self.push(token);
        self.pending = Some(draft);
        Ok(self.logits())
    }
    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        let d = self.pending.take().ok_or("no speculative token is pending")?;
        self.push(d);
        Ok(self.logits())
    }
    fn reject_draft(&mut self) {
        self.pending = None;
    }
}
