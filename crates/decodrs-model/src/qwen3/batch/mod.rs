//! The `qwen3` forward pass on a [`decodrs_gpu`] backend for many sequences
//! per pass (ops: [`decodrs_gpu::q3::Qwen3Ops`]).
//!
//! A pass is a list of entries, each appending tokens to one sequence; all
//! their rows go through every op together, and a row's result depends on
//! its own sequence only. Pages are named by the caller, as in
//! `decodrs_sched::BatchForward`; a sequence carries nothing but its K/V
//! rows, so there are no state slots and a sequence may be opened at any
//! position whose pages hold its prefix.
//!
//! | module | what |
//! |---|---|
//! | [`memory`] | pages, the pool, the per-pass row table |
//! | [`weights`] | the tensors on the backend |
//! | [`arena`] | activation buffers |
//! | [`pass`] | the schedule of a pass and the output head |

pub mod arena;
pub mod memory;
pub mod pass;
pub mod weights;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use decodrs_api::Logits;
use decodrs_gguf::GgufFile;
use decodrs_gpu::q3::Qwen3Ops;
use decodrs_gpu::Buf;

use super::hparams::Qwen3Hparams;
use super::weights::Weights;
use arena::Arena;
pub use memory::Q3Layout;
use memory::{PassSeq, Pool, RowTable};
pub use pass::Prof;
use pass::Pass;
use weights::{dev, DevWeights};

/// Keys per chunk of the attention kernel (the unit of `shared_keys`).
const ATTN_CHUNK: usize = 512;

/// How to size a [`Qwen3Batch`].
#[derive(Clone, Debug)]
pub struct Q3BatchOptions {
    /// Longest sequence.
    pub n_ctx: usize,
    /// Positions per page.
    pub page_rows: usize,
    /// Rows per pass.
    pub max_rows: usize,
    /// Sequences per pass (also the rows that may want logits).
    pub max_seqs: usize,
    /// Bytes for pages; 0 = what the backend has free after the weights and
    /// activations, less `keep_free`.
    pub budget_bytes: usize,
    pub keep_free: usize,
}

/// One entry of a pass: `tokens` appended to `seq` at `pos`.
#[derive(Clone, Copy, Debug)]
pub struct Q3Entry<'a> {
    pub seq: u32,
    pub pos: usize,
    pub tokens: &'a [u32],
    /// Page ids covering positions `0 .. pos + tokens.len()`.
    pub pages: &'a [u32],
    /// `Some(k)`: the logits after the last token, at least the `k` best (0 = all).
    pub logits: Option<usize>,
    /// One generated token (`RowKind::Decode`): attention takes the decode
    /// arithmetic (`Q3Attn::decode_rows`). Prompt rows: `false`.
    pub decode: bool,
}

pub struct Qwen3Batch<B: Qwen3Ops> {
    be: B,
    hp: Qwen3Hparams,
    w: DevWeights,
    lay: Q3Layout,
    pool: Pool,
    arena: Arena,
    meta: Buf,
    opts: Q3BatchOptions,
    /// Open sequences and their positions.
    seqs: HashMap<u32, usize>,
    prof: Option<Prof>,
    words: Vec<u32>,
}

impl<B: Qwen3Ops> Qwen3Batch<B> {
    /// Load the GGUF at `path` onto `be`.
    pub fn load(path: impl AsRef<Path>, be: B, o: &Q3BatchOptions) -> Result<Self, String> {
        let g = Arc::new(GgufFile::open(path.as_ref()).map_err(|e| e.to_string())?);
        let hp = Qwen3Hparams::from_gguf(&g).map_err(|e| e.to_string())?;
        let w = Weights::load(&g, &hp).map_err(|e| e.to_string())?;
        Self::new(be, hp, &w, o)
    }

    pub fn new(mut be: B, hp: Qwen3Hparams, w: &Weights, o: &Q3BatchOptions) -> Result<Self, String> {
        if o.max_rows == 0 || o.max_seqs == 0 || o.n_ctx == 0 {
            return Err("qwen3 batch: rows, sequences and context must be at least 1".into());
        }
        // every op in its row regime: a row's bits never depend on the pass
        be.set_rows_exact(true);
        let dw = DevWeights::upload(&mut be, w, &hp, o.n_ctx)?;
        let logit_rows = o.max_seqs.min(o.max_rows);
        let arena = Arena::new(&mut be, &hp, &dw, o.max_rows, logit_rows)?;
        let table_len = o.n_ctx.div_ceil(o.page_rows.max(1));
        let meta_words = 3 * o.max_rows + 2 * o.max_seqs + logit_rows + o.max_seqs * table_len;
        let meta = be.alloc(meta_words * 4).map_err(dev)?;
        let budget = match o.budget_bytes {
            0 => be.mem_info().map_err(dev)?.0.checked_sub(o.keep_free).ok_or("qwen3 batch: no device memory left for pages")?,
            b => b,
        };
        let lay = Q3Layout::new(o.page_rows, hp.n_layer, hp.n_embd_kv(), budget)?;
        let pool = Pool::new(&mut be, &lay)?;
        Ok(Qwen3Batch { be, hp, w: dw, lay, pool, arena, meta, opts: o.clone(), seqs: HashMap::new(), prof: None, words: Vec::new() })
    }

    pub fn hparams(&self) -> &Qwen3Hparams {
        &self.hp
    }
    pub fn layout(&self) -> &Q3Layout {
        &self.lay
    }
    pub fn options(&self) -> &Q3BatchOptions {
        &self.opts
    }
    pub fn backend(&mut self) -> &mut B {
        &mut self.be
    }
    /// Bytes of weights on the backend (as stored in the file).
    pub fn weight_bytes(&self) -> usize {
        self.w.bytes
    }
    pub fn free_pages(&self) -> usize {
        self.pool.free_pages()
    }
    pub fn pos(&self, seq: u32) -> Option<usize> {
        self.seqs.get(&seq).copied()
    }

    /// The memory plan in words.
    pub fn memory_plan(&self) -> String {
        let (l, mib) = (&self.lay, |b: usize| b >> 20);
        let per_pos = l.page_bytes / l.page_rows;
        format!(
            "weights {} MiB; pool {} MiB = {} pages of {} positions ({} KiB, {} B per position: K and V rows of {} layers, f16); no state slots; {} positions in all, {} sequences of 1024 positions with nothing shared",
            mib(self.w.bytes),
            mib(l.budget_bytes()),
            l.n_pages,
            l.page_rows,
            l.page_bytes >> 10,
            per_pos,
            l.n_layer,
            l.n_pages * l.page_rows,
            l.n_pages / 1024usize.div_ceil(l.page_rows),
        )
    }

    /// Time every op of the following passes (a device sync after each), or stop.
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Prof::default);
    }

    /// `(op, seconds, calls, kernel launches)` accumulated since profiling was switched on.
    pub fn profile(&self) -> Vec<(&'static str, f64, usize, u64)> {
        self.prof.as_ref().map(|p| p.ops.iter().map(|(k, v)| (*k, v.0, v.1, v.2)).collect()).unwrap_or_default()
    }

    /// Open `seq` at `pos`: its pages hold positions `0..pos` (written by
    /// earlier passes of this or another sequence, or by [`Self::copy_page`]).
    pub fn seq_open(&mut self, seq: u32, pos: usize) -> Result<(), String> {
        if self.seqs.insert(seq, pos).is_some() {
            return Err(format!("qwen3 batch: sequence {seq} is already open"));
        }
        Ok(())
    }

    pub fn seq_close(&mut self, seq: u32) {
        self.seqs.remove(&seq);
    }

    /// Copy positions `0..n` of page `src` into page `dst` (a fork's partly
    /// filled last page): every layer's K and V rows.
    pub fn copy_page(&mut self, src: u32, dst: u32, n: usize) -> Result<(), String> {
        let (s, d) = (self.pool.page(src)?, self.pool.page(dst)?);
        let (sv, dv) = (self.pool.block_view(&self.lay, s), self.pool.block_view(&self.lay, d));
        let n = n.min(self.lay.page_rows);
        let row = self.lay.kv_block / self.lay.page_rows;
        for blk in 0..2 * self.lay.n_layer {
            let off = blk * self.lay.kv_block;
            self.be.copy(sv.buf.at(sv.off + off), dv.buf.at(dv.off + off), n * row).map_err(dev)?;
        }
        Ok(())
    }

    /// Pages no longer used by the caller.
    pub fn release(&mut self, pages: &[u32]) {
        self.pool.release(pages);
    }

    fn check(&self, entries: &[Q3Entry]) -> Result<usize, String> {
        let rows: usize = entries.iter().map(|e| e.tokens.len()).sum();
        if entries.len() > self.opts.max_seqs || rows > self.opts.max_rows {
            return Err(format!("qwen3 batch: {} entries / {rows} rows exceed {} / {}", entries.len(), self.opts.max_seqs, self.opts.max_rows));
        }
        for (i, e) in entries.iter().enumerate() {
            let &p = self.seqs.get(&e.seq).ok_or_else(|| format!("qwen3 batch: sequence {} is not open", e.seq))?;
            let end = e.pos + e.tokens.len();
            if p != e.pos || e.tokens.is_empty() || end > self.opts.n_ctx {
                return Err(format!("qwen3 batch: entry of sequence {} at {} (+{}) (sequence at {p}, context {})", e.seq, e.pos, e.tokens.len(), self.opts.n_ctx));
            }
            if e.pages.len() * self.lay.page_rows < end || entries[..i].iter().any(|o| o.seq == e.seq) {
                return Err(format!("qwen3 batch: sequence {}: pages short of position {end}, or listed twice", e.seq));
            }
            if e.tokens.iter().any(|&t| t as usize >= self.hp.n_vocab) {
                return Err(format!("qwen3 batch: sequence {}: token id out of range", e.seq));
            }
        }
        Ok(rows)
    }

    /// One pass. Returns, per entry, the logits it asked for.
    pub fn eval(&mut self, entries: &[Q3Entry]) -> Result<Vec<Option<Logits>>, String> {
        let n = self.check(entries)?;
        if entries.iter().any(|e| e.decode && e.tokens.len() != 1) {
            return Err("qwen3 batch: a decode entry has one row".into());
        }
        // decode entries first (the attention's decode rows), then the others, each in caller order
        let order: Vec<usize> = (0..entries.len()).filter(|&i| entries[i].decode).chain((0..entries.len()).filter(|&i| !entries[i].decode)).collect();
        let decode_rows = entries.iter().filter(|e| e.decode).count();
        let mut seqs = Vec::with_capacity(entries.len());
        for &i in &order {
            let e = &entries[i];
            let n_pages = (e.pos + e.tokens.len()).div_ceil(self.lay.page_rows);
            let blocks = e.pages[..n_pages].iter().map(|&p| self.pool.page(p)).collect::<Result<Vec<_>, _>>()?;
            seqs.push(PassSeq { pos: e.pos, tokens: e.tokens, blocks });
        }
        let (mut want_rows, mut want_k, mut want_of) = (Vec::new(), Vec::new(), Vec::new());
        let mut row = 0;
        for &i in &order {
            let e = &entries[i];
            row += e.tokens.len();
            if let Some(k) = e.logits {
                want_rows.push((row - 1) as u32);
                want_k.push(k);
                want_of.push(i);
            }
        }
        let mut words = std::mem::take(&mut self.words);
        let table = RowTable::upload(&mut self.be, &self.lay, self.meta, &seqs, &want_rows, ATTN_CHUNK, &mut words);
        self.words = words;
        let table = table?;
        let tokens: Vec<u32> = order.iter().flat_map(|&i| entries[i].tokens.iter().copied()).collect();
        self.be.q3_begin_pass(n).map_err(dev)?;
        let mut pass = Pass { be: &mut self.be, hp: &self.hp, lay: &self.lay, w: &self.w, a: &self.arena, t: &table, pool: self.pool.buf, n, decode_rows, prof: self.prof.as_mut() };
        pass.run(&tokens)?;
        let logits = pass.head(&want_k)?;
        for e in entries {
            *self.seqs.get_mut(&e.seq).expect("checked") += e.tokens.len();
        }
        let mut out: Vec<Option<Logits>> = (0..entries.len()).map(|_| None).collect();
        for (i, l) in want_of.into_iter().zip(logits) {
            out[i] = Some(l);
        }
        Ok(out)
    }
}
