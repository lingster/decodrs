//! The `qwen4exp` forward pass on a [`decodrs_gpu`] backend, for many
//! sequences per pass (`docs/qwen4exp-architecture.md`; the ops are
//! [`decodrs_gpu::q4::Qwen4Ops`]).
//!
//! A pass is a list of entries, each appending tokens to one sequence; all
//! their rows go through every op together, and a row's result depends on
//! its own sequence only. Memory (pages, state slots) is named by the
//! caller, as in `decodrs_sched::BatchForward`; see [`layout`].
//!
//! | module | what |
//! |---|---|
//! | [`layout`] | parts, units, pages, state slots |
//! | [`memory`] | binding ids to units, the per-pass row table |
//! | [`weights`], [`upload`] | the tensors on the backend, each on its part |
//! | [`arena`] | activation buffers |
//! | [`host`] | the rows' streams and n-gram embeddings, made on the host |
//! | [`pass`], [`block`] | the schedule of a pass and one block |
//! | [`seqs`] | opening, checkpointing and forking sequences |

pub mod arena;
pub mod block;
pub mod host;
pub mod layout;
pub mod memory;
pub mod paged_exp;
pub mod pass;
pub mod seqs;
pub mod spec;
pub mod upload;
pub mod weights;

use std::collections::HashMap;
use std::path::Path;

use decodrs_api::Logits;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::Buf;

use super::model::Qwen4Model;
use arena::Arena;
pub use layout::Q4Layout;
use memory::{dev, PassSeq, Pool, RowTable};
use pass::{Pass, Prof};
pub use pass::{TraceFilter, Tracer};
use seqs::SeqState;
use weights::DevWeights;

/// How to size a [`Qwen4Batch`].
#[derive(Clone, Debug)]
pub struct Q4BatchOptions {
    /// Longest sequence.
    pub n_ctx: usize,
    /// Positions per page (a multiple of the pool ratio).
    pub page_rows: usize,
    /// Rows per pass, and rows of one sequence per pass.
    pub max_rows: usize,
    pub max_seq_rows: usize,
    /// Sequences per pass (also the rows that may want logits).
    pub max_seqs: usize,
    /// First block of the second part (`None`: half the blocks).
    pub split: Option<usize>,
    /// Bytes for pages and state slots of each part; 0 = what the backend
    /// has free after the weights and activations, less `keep_free`.
    pub budget_bytes: usize,
    pub keep_free: usize,
    /// Store attention K/V rows in planar Q4_0 (`144 B` / head, 3.56x smaller than FP16)
    /// while keeping QSA sparse top-k selection active.
    pub kv_q4: bool,
}

/// One entry of a pass: `tokens` appended to `seq` at `pos`.
#[derive(Clone, Copy, Debug)]
pub struct Q4Entry<'a> {
    pub seq: u32,
    pub pos: usize,
    pub tokens: &'a [u32],
    /// Page ids covering positions `0 .. pos + tokens.len()`.
    pub pages: &'a [u32],
    /// `Some(k)`: the logits after the last token, at least the `k` best (0 = all).
    pub logits: Option<usize>,
}

pub struct Qwen4Batch<B: Qwen4Ops> {
    be: B,
    model: std::sync::Arc<Qwen4Model>,
    w: DevWeights,
    lay: Q4Layout,
    pool: Pool,
    arena: Arena,
    meta: Buf,
    seqs: HashMap<u32, SeqState>,
    /// The last `ngram_size - 1` tokens of the sequence each slot's state is at.
    recent: HashMap<u32, Vec<u32>>,
    prof: Option<Prof>,
    trace: Option<Box<Tracer>>,
    want: Option<Box<TraceFilter>>,
}

impl<B: Qwen4Ops> Qwen4Batch<B> {
    /// Load the GGUF (first shard) at `path` onto `be`.
    pub fn load(path: impl AsRef<Path>, be: B, o: &Q4BatchOptions) -> Result<Self, String> {
        let m = Qwen4Model::load(path.as_ref()).map_err(|e| e.to_string())?;
        let b = Self::new(be, std::sync::Arc::new(m), o)?;
        b.settle_host_cache();
        Ok(b)
    }

    /// The host side (hyper-parameters, `token_embd`, the n-gram table) stays
    /// in `model`; every other weight is uploaded.
    pub fn new(be: B, model: std::sync::Arc<Qwen4Model>, o: &Q4BatchOptions) -> Result<Self, String> {
        Self::new_with_expert_cache(be, model, o, paged_exp::env_expert_cache_slots())
    }

    /// Like [`Self::new`], with an explicit per-layer LRU expert cache slot count
    /// (`Some(slots)` where `k <= slots < n_expert` enables host-backed Paged Experts).
    pub fn new_with_expert_cache(mut be: B, model: std::sync::Arc<Qwen4Model>, o: &Q4BatchOptions, expert_cache_slots: Option<usize>) -> Result<Self, String> {
        let hp = model.hparams().clone();
        let split = o.split.unwrap_or(hp.n_layer / 2).min(hp.n_layer);
        let w = DevWeights::upload_with_cache(&mut be, &hp, model.weights(), split, o.n_ctx, expert_cache_slots)?;
        let arena = Arena::new(&mut be, &hp, o.max_rows, o.max_seqs.min(o.max_rows))?;
        let budget = match o.budget_bytes {
            0 => be.mem_info().map_err(dev)?.0.checked_sub(o.keep_free).ok_or("qwen4 batch: no device memory left for a sequence pool")?,
            b => b,
        };
        let lay = Q4Layout::new_with_kv(&hp, split, o.n_ctx, o.page_rows, o.max_rows, o.max_seq_rows.min(o.max_rows), o.max_seqs, budget, o.kv_q4)?;
        let meta = be.alloc(lay.meta_words() * 4).map_err(dev)?;
        let pool = Pool::new(&mut be, &lay)?;
        Ok(Qwen4Batch { be, model, w, lay, pool, arena, meta, seqs: HashMap::new(), recent: HashMap::new(), prof: None, trace: None, want: None })
    }

    /// After the upload (of every replica sharing this host model): drop
    /// the first shard from the page cache and read the n-gram table in
    /// (`host.rs`). [`Self::load`] does it; callers of [`Self::new`] call it
    /// once their last replica is up.
    pub fn settle_host_cache(&self) {
        host::settle_page_cache(&self.model);
    }

    pub fn hparams(&self) -> &super::Qwen4Hparams {
        self.model.hparams()
    }
    pub fn layout(&self) -> &Q4Layout {
        &self.lay
    }
    pub fn backend(&mut self) -> &mut B {
        &mut self.be
    }
    /// Safe split-borrow of backend, host model, and output head for DFlash2 drafting.
    pub fn dflash_parts(&mut self) -> (&mut B, &Qwen4Model, decodrs_gpu::QMat) {
        (&mut self.be, &self.model, self.w.output)
    }
    /// Safe split-borrow of backend, host model, arena, and output/rope handles for built-in MTP.
    pub(crate) fn mtp_parts(&mut self) -> (&mut B, &Qwen4Model, &Arena, &DevWeights) {
        (&mut self.be, &self.model, &self.arena, &self.w)
    }
    pub fn weight_bytes(&self) -> usize {
        self.w.bytes
    }

    /// Aggregate `(hits, misses)` across all layers if paged experts are active (`None` otherwise).
    pub fn paged_expert_stats(&self) -> Option<(u64, u64)> {
        if !self.w.has_paged_experts {
            return None;
        }
        let (mut h, mut m) = (0u64, 0u64);
        for b in &self.w.blocks {
            if let Some(p) = &b.moe.paged {
                let (lh, lm) = p.stats();
                h += lh;
                m += lm;
            }
        }
        Some((h, m))
    }

    /// The memory plan in words, with what it means for the scheduler:
    /// how many sequences of the full context fit, and how many checkpoints
    /// (a state slot each) are left beside them.
    pub fn memory_plan(&self) -> String {
        let (l, mib) = (&self.lay, |b: usize| b >> 20);
        let ups = l.units_per_slot;
        let seq_units = |n: usize| n.div_ceil(l.page_rows) + ups;
        let full = l.n_units / seq_units(l.n_ctx);
        let live = full.min(l.max_seqs);
        let ckpts = (l.n_units - live * seq_units(l.n_ctx)) / ups;
        let (agent, agent_live) = (16384usize, l.max_seqs);
        let n_layer = self.hparams().n_layer;
        let parts = match l.parts {
            1 => format!("all {n_layer} blocks and the head on one device (one part)"),
            _ => format!("blocks 0-{} on part 0, {}-{} and the head on part 1", l.split - 1, l.split, n_layer - 1),
        };
        let agent_ckpts = l.n_units.saturating_sub(agent_live * seq_units(agent)) / ups;
        format!(
            "weights {} MiB (token_embd and the n-gram table on the host); {}; \
             per part a pool of {} MiB = {} units of {:.2} MiB; a page = {} positions of the part's attention blocks (one unit per part, shared by prefix); \
             a state slot (live sequence or checkpoint) = {} units per part, {} MiB in all; \
             a sequence of {} positions = {} units per part ({} MiB in all): {} fit alone; with {} live at full length, {} checkpoints fit beside them; \
             with {} live sequences of 16,384 positions (no sharing), {} checkpoints; \
             a state slot costs as much as the pages of {} positions, so chunk checkpoints every 8,192 positions (the server's default for this model)",
            mib(self.w.bytes),
            parts,
            mib(l.n_units * l.unit_bytes),
            l.n_units,
            l.unit_bytes as f64 / (1 << 20) as f64,
            l.page_rows,
            ups,
            mib(l.state_bytes()),
            l.n_ctx,
            seq_units(l.n_ctx),
            mib(seq_units(l.n_ctx) * l.page_bytes()),
            full,
            live,
            ckpts,
            agent_live,
            agent_ckpts,
            ups * l.page_rows,
        )
    }

    /// Call `f(block, name, [R][width])` at the checkpoints of the following
    /// passes ([`Tracer`]; a download each), or stop with `None`.
    pub fn set_trace(&mut self, f: Option<Box<Tracer>>) {
        self.trace = f;
    }

    /// Limit the trace to the checkpoints `f(block, name)` accepts (`None`: all).
    pub fn set_trace_filter(&mut self, f: Option<Box<TraceFilter>>) {
        self.want = f;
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

    /// One pass. Returns, per entry, the logits it asked for.
    pub fn eval(&mut self, entries: &[Q4Entry]) -> Result<Vec<Option<Logits>>, String> {
        self.check(entries)?;
        let mut seqs = Vec::with_capacity(entries.len());
        for e in entries {
            let slot = self.pool.slot(self.seqs[&e.seq].slot)?;
            let n_pages = (e.pos + e.tokens.len()).div_ceil(self.lay.page_rows);
            let pages = e.pages[..n_pages].iter().map(|&p| self.pool.page(p)).collect::<Result<Vec<_>, _>>()?;
            seqs.push(PassSeq { pos: e.pos, n_rows: e.tokens.len(), pages, slot });
        }
        let (res0, emb) = self.host_rows(entries);
        let table = RowTable::upload(&mut self.be, &self.lay, self.meta, &seqs)?;
        let mut want = Vec::new();
        let mut row = 0;
        for e in entries {
            row += e.tokens.len();
            if let Some(k) = e.logits {
                want.push((row - 1, k));
            }
        }
        let hp = self.model.hparams();
        let mut pass = Pass {
            be: &mut self.be,
            hp,
            lay: &self.lay,
            w: &self.w,
            a: &self.arena,
            t: &table,
            pool: &self.pool,
            n: row,
            prof: self.prof.as_mut(),
            trace: self.trace.as_deref_mut(),
            want: self.want.as_deref(),
            capture: None,
            rollback: None,
        };
        pass.run(&res0, emb.as_deref())?;
        let mut logits = pass.head(&want)?.into_iter();
        for e in entries {
            self.advance(e.seq, e.tokens);
        }
        Ok(entries.iter().map(|e| e.logits.and_then(|_| logits.next())).collect())
    }
}
