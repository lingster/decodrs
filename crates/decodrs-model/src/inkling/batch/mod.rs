//! The `inkling2_loop` forward pass on a [`decodrs_gpu`] backend, for many
//! sequences per pass (`docs/inkling2-architecture.md`; the ops are
//! [`decodrs_gpu::ink::InklingOps`]).
//!
//! A pass is a list of entries, each appending tokens to one sequence; all
//! their rows go through every op together, and a row's result depends on
//! its own sequence only. Memory (pages, state slots) is named by the
//! caller, as in `decodrs_sched::BatchForward`; see [`layout`] for where
//! everything lives and why.
//!
//! | module | what |
//! |---|---|
//! | [`layout`] | units, pages, state slots (sliding rings + conv history) |
//! | [`memory`] | binding ids to units, the per-pass row table |
//! | [`weights`] | the tensors on the backend |
//! | [`arena`] | activation buffers |
//! | [`pass`], [`layer`] | the schedule of a pass and one layer visit |

pub mod arena;
pub mod layer;
pub mod layout;
pub mod memory;
pub mod pass;
pub mod weights;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use decodrs_api::Logits;
use decodrs_gguf::GgufFile;
use decodrs_gpu::ink::InklingOps;
use decodrs_gpu::Buf;

use super::hparams::InklingHparams;
use super::weights::Weights;
use arena::Arena;
pub use layout::InkLayout;
use memory::{dev, PassSeq, Pool, RowTable};
pub use pass::{Prof, Tracer};
use pass::Pass;
use weights::DevWeights;

/// How to size an [`InklingBatch`].
#[derive(Clone, Debug)]
pub struct InkBatchOptions {
    /// Longest sequence.
    pub n_ctx: usize,
    /// Positions per page.
    pub page_rows: usize,
    /// Rows per pass, and rows of one sequence per pass.
    pub max_rows: usize,
    pub max_seq_rows: usize,
    /// Sequences per pass (also the rows that may want logits).
    pub max_seqs: usize,
    /// Bytes for pages and state slots together; 0 = what the backend has
    /// free after the weights and activations, less `keep_free`.
    pub budget_bytes: usize,
    pub keep_free: usize,
}

/// One entry of a pass: `tokens` appended to `seq` at `pos`.
#[derive(Clone, Copy, Debug)]
pub struct InkEntry<'a> {
    pub seq: u32,
    pub pos: usize,
    pub tokens: &'a [u32],
    /// Page ids covering positions `0 .. pos + tokens.len()`.
    pub pages: &'a [u32],
    /// `Some(k)`: the logits after the last token, at least the `k` best (0 = all).
    pub logits: Option<usize>,
}

struct SeqState {
    slot: u32,
    pos: usize,
}

pub struct InklingBatch<B: InklingOps> {
    be: B,
    hp: InklingHparams,
    w: DevWeights,
    lay: InkLayout,
    pool: Pool,
    arena: Arena,
    meta: Buf,
    seqs: HashMap<u32, SeqState>,
    trace: Option<Box<Tracer>>,
    prof: Option<Prof>,
}

impl<B: InklingOps> InklingBatch<B> {
    /// Load the GGUF at `path` onto `be`.
    pub fn load(path: impl AsRef<Path>, be: B, o: &InkBatchOptions) -> Result<Self, String> {
        let g = Arc::new(GgufFile::open(path.as_ref()).map_err(|e| e.to_string())?);
        let hp = InklingHparams::from_gguf(&g).map_err(|e| e.to_string())?;
        let w = Weights::load(&g, &hp, false).map_err(|e| e.to_string())?;
        Self::new(be, hp, &w, o)
    }

    pub fn new(mut be: B, hp: InklingHparams, w: &Weights, o: &InkBatchOptions) -> Result<Self, String> {
        let dw = DevWeights::upload(&mut be, w, hp.n_embd, hp.n_relative, hp.n_expert)?;
        let arena = Arena::new(&mut be, &hp, o.max_rows, o.max_seqs.min(o.max_rows))?;
        let budget = match o.budget_bytes {
            0 => be.mem_info().map_err(dev)?.0.checked_sub(o.keep_free).ok_or("inkling batch: no device memory left for a sequence pool")?,
            b => b,
        };
        let lay = InkLayout::new(&hp, o.n_ctx, o.page_rows, o.max_rows, o.max_seq_rows.min(o.max_rows), o.max_seqs, budget)?;
        let meta = be.alloc(lay.meta_words() * 4).map_err(dev)?;
        let pool = Pool::new(&mut be, &lay)?;
        Ok(InklingBatch { be, hp, w: dw, lay, pool, arena, meta, seqs: HashMap::new(), trace: None, prof: None })
    }

    pub fn hparams(&self) -> &InklingHparams {
        &self.hp
    }
    pub fn layout(&self) -> &InkLayout {
        &self.lay
    }
    pub fn backend(&mut self) -> &mut B {
        &mut self.be
    }
    /// Call `f(cache slot, residual stream)` after every layer visit of the
    /// following passes (debugging), or stop with `None`.
    pub fn set_trace(&mut self, f: Option<Box<Tracer>>) {
        self.trace = f;
    }
    /// Bytes of weights on the backend (as stored in the file).
    pub fn weight_bytes(&self) -> usize {
        self.w.bytes
    }

    /// The memory plan in words: pool, page, state slot, what fits.
    pub fn memory_plan(&self) -> String {
        let (l, mib) = (&self.lay, |b: usize| b >> 20);
        let seq_units = l.table_len + l.units_per_slot;
        format!(
            "weights {} MiB; pool {} MiB = {} units of {} MiB; a page = {} positions of the {} full-attention slots (1 unit, shared between sequences with a common prefix); a live sequence or checkpoint holds a state slot of {} units ({} MiB: sliding rings of {} positions + conv history); a sequence of {} positions takes {} MiB: {} of them fit with nothing shared, {} sequences of 4096 positions",
            mib(self.w.bytes),
            mib(l.budget_bytes()),
            l.n_units,
            mib(l.unit_bytes),
            l.page_rows,
            l.group,
            l.units_per_slot,
            mib(l.state_bytes()),
            l.wrap * l.page_rows,
            l.n_ctx,
            mib(seq_units * l.unit_bytes),
            l.n_units / seq_units,
            l.n_units / (4096usize.div_ceil(l.page_rows) + l.units_per_slot),
        )
    }

    /// Time every op of the following passes (a device sync after each), or stop.
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Prof::default);
    }

    /// `(op, seconds, calls)` accumulated since profiling was switched on.
    pub fn profile(&self) -> Vec<(&'static str, f64, usize)> {
        self.prof.as_ref().map(|p| p.ops.iter().map(|(k, v)| (*k, v.0, v.1)).collect()).unwrap_or_default()
    }

    pub fn free_units(&self) -> usize {
        self.pool.free_units()
    }
    pub fn pos(&self, seq: u32) -> Option<usize> {
        self.seqs.get(&seq).map(|s| s.pos)
    }

    fn copy_units(&mut self, src: &[u32], dst: &[u32]) -> Result<(), String> {
        for (&s, &d) in src.iter().zip(dst) {
            let (sv, dv) = (self.pool.unit_view(&self.lay, s), self.pool.unit_view(&self.lay, d));
            self.be.copy(sv, dv, self.lay.unit_bytes).map_err(dev)?;
        }
        Ok(())
    }

    /// Open `seq` at `pos` with its state in `slot`: copied from slot `from`
    /// (a checkpoint taken at exactly `pos`), or empty (`pos == 0`).
    pub fn seq_open(&mut self, seq: u32, slot: u32, from: Option<u32>, pos: usize) -> Result<(), String> {
        if self.seqs.contains_key(&seq) {
            return Err(format!("inkling batch: sequence {seq} is already open"));
        }
        let dst = self.pool.slot(slot)?;
        match from {
            Some(f) => {
                let src = self.pool.slot(f)?;
                self.copy_units(&src, &dst)?;
            }
            None if pos == 0 => {
                for u in self.lay.conv_units() {
                    let v = self.pool.unit_view(&self.lay, dst[u]);
                    self.be.zero(v, self.lay.unit_bytes).map_err(dev)?;
                }
            }
            None => return Err(format!("inkling batch: sequence {seq} opens at {pos} without a saved state")),
        }
        self.seqs.insert(seq, SeqState { slot, pos });
        Ok(())
    }

    /// Close `seq`; its slot keeps its state at its final position.
    pub fn seq_close(&mut self, seq: u32) {
        self.seqs.remove(&seq);
    }

    /// Copy the state of `seq` into slot `dst` (a checkpoint at its position).
    pub fn save_state(&mut self, seq: u32, dst: u32) -> Result<(), String> {
        let slot = self.seqs.get(&seq).ok_or_else(|| format!("inkling batch: sequence {seq} is not open"))?.slot;
        let (s, d) = (self.pool.slot(slot)?, self.pool.slot(dst)?);
        self.copy_units(&s, &d)
    }

    /// Copy page `src` into page `dst` (a fork's partly filled last page).
    pub fn copy_page(&mut self, src: u32, dst: u32) -> Result<(), String> {
        let (s, d) = (self.pool.page(src)?, self.pool.page(dst)?);
        self.copy_units(&[s], &[d])
    }

    /// Pages and slots no longer used by the caller.
    pub fn release(&mut self, pages: &[u32], slots: &[u32]) {
        self.pool.release(pages, slots);
    }

    fn check(&self, entries: &[InkEntry]) -> Result<(), String> {
        let lay = &self.lay;
        let rows: usize = entries.iter().map(|e| e.tokens.len()).sum();
        if entries.len() > lay.max_seqs || rows > lay.max_rows {
            return Err(format!("inkling batch: {} entries / {rows} rows exceed {} / {}", entries.len(), lay.max_seqs, lay.max_rows));
        }
        for (i, e) in entries.iter().enumerate() {
            let s = self.seqs.get(&e.seq).ok_or_else(|| format!("inkling batch: sequence {} is not open", e.seq))?;
            let end = e.pos + e.tokens.len();
            if s.pos != e.pos || e.tokens.is_empty() || e.tokens.len() > lay.max_seq_rows || end > lay.n_ctx {
                return Err(format!("inkling batch: entry of sequence {} at {} (+{}) (sequence at {}, at most {} rows, context {})", e.seq, e.pos, e.tokens.len(), s.pos, lay.max_seq_rows, lay.n_ctx));
            }
            if e.pages.len() * lay.page_rows < end || entries[..i].iter().any(|o| o.seq == e.seq) {
                return Err(format!("inkling batch: sequence {}: pages short of position {end}, or listed twice", e.seq));
            }
            if e.tokens.iter().any(|&t| t as usize >= self.hp.n_vocab_padded) {
                return Err(format!("inkling batch: sequence {}: token id out of range", e.seq));
            }
        }
        Ok(())
    }

    /// One pass. Returns, per entry, the logits it asked for.
    pub fn eval(&mut self, entries: &[InkEntry]) -> Result<Vec<Option<Logits>>, String> {
        self.check(entries)?;
        let mut seqs = Vec::with_capacity(entries.len());
        let mut slots = Vec::with_capacity(entries.len());
        for e in entries {
            slots.push(self.pool.slot(self.seqs[&e.seq].slot)?);
        }
        for (e, slot) in entries.iter().zip(&slots) {
            let n_pages = (e.pos + e.tokens.len()).div_ceil(self.lay.page_rows);
            let pages = e.pages[..n_pages].iter().map(|&p| self.pool.page(p)).collect::<Result<Vec<_>, _>>()?;
            seqs.push(PassSeq { pos: e.pos, n_rows: e.tokens.len(), pages, slot });
        }
        let table = RowTable::upload(&mut self.be, &self.lay, self.meta, &seqs)?;
        let tokens: Vec<u32> = entries.iter().flat_map(|e| e.tokens.iter().copied()).collect();
        let mut want = Vec::new();
        let mut row = 0;
        for e in entries {
            row += e.tokens.len();
            if let Some(k) = e.logits {
                want.push((row - 1, k));
            }
        }
        let mut pass = Pass { be: &mut self.be, hp: &self.hp, lay: &self.lay, w: &self.w, a: &self.arena, t: &table, pool: self.pool.buf, n: tokens.len(), trace: self.trace.as_deref_mut(), prof: self.prof.as_mut() };
        pass.run(&tokens)?;
        let mut logits = pass.head(&want)?.into_iter();
        for e in entries {
            self.seqs.get_mut(&e.seq).expect("checked").pos += e.tokens.len();
        }
        Ok(entries.iter().map(|e| e.logits.and_then(|_| logits.next())).collect())
    }
}
