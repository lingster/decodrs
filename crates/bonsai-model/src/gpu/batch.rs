//! Multi-sequence serving on the device (docs/agentic-serving.md, sections
//! 4 and 6): the memory a scheduler hands out and the bookkeeping of the
//! sequences that live in it. The pass itself is `batch_pass.rs`.
//!
//! # Memory
//!
//! One pool, cut into **units** of one page. A *page* holds `page_rows`
//! positions of the key and value cache of every attention layer. A *state
//! slot* is `units_per_slot` units (not necessarily adjacent) holding the
//! conv window and the delta-net state of every recurrent layer, each at a
//! fixed `(unit, offset)` inside the slot. Page and slot ids are the
//! scheduler's; a unit is bound to an id the first time the id is used and
//! returned by [`GpuModel::batch_release`]. So any mix of pages and slots
//! within the budget fits, which is the contract of `BatchForward`.
//!
//! A sequence is a state slot, a position and a row of the device page
//! table (`u64` pool offsets, one per page), which the attention kernels
//! read (`Backend::attention_paged`).
//!
//! # Arithmetic
//!
//! The pass runs in the backend's fixed-point regime with per-row glue
//! (`set_fixed_point`, `set_rows_exact`): a row's result does not depend on
//! the other rows of the pass. Decode entries (one row) and prompt entries
//! differ only in the sequence-dependent ops: see `batch_pass.rs`.

use std::collections::HashMap;

use bonsai_gpu::{Backend, Buf, View};

use super::{GpuModel, Mixer};

/// How to size a [`Batch`].
#[derive(Clone, Debug)]
pub struct BatchOptions {
    /// longest sequence (positions); at most the model's RoPE table
    pub n_ctx: usize,
    /// positions per page: a power of two, at least 16
    pub page_rows: usize,
    /// rows per pass
    pub max_rows: usize,
    /// sequences open at once
    pub max_seqs: usize,
    /// bytes for pages and state slots together
    pub budget_bytes: usize,
}

/// What a [`Batch`] costs and holds (the numbers of `BatchCaps`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchLayout {
    pub n_ctx: usize,
    pub page_rows: usize,
    pub max_rows: usize,
    pub page_bytes: usize,
    /// bytes of a state slot (a whole number of pages)
    pub state_bytes: usize,
    pub budget_bytes: usize,
}

/// One entry of a pass: `tokens` appended to `seq` at `pos`.
#[derive(Clone, Copy, Debug)]
pub struct BatchEntry<'a> {
    pub seq: u32,
    pub pos: usize,
    pub tokens: &'a [u32],
    /// page ids covering positions `0 .. pos + tokens.len()`
    pub pages: &'a [u32],
    /// one generated token (decode arithmetic) or prompt tokens (prefill arithmetic)
    pub decode: bool,
    /// `Some(k)`: the logits after the last token, at least the `k` best (0 = all)
    pub logits: Option<usize>,
}

pub(super) struct Seq {
    pub slot: u32,
    pub pos: usize,
    /// row of the device page table
    pub tbl: usize,
    /// page ids the table row holds
    pub pages: Vec<u32>,
}

/// The device side of multi-sequence serving. Made by [`GpuModel::batch_new`].
pub struct Batch {
    pub(super) lay: BatchLayout,
    pub(super) pool: Buf,
    free: Vec<u32>,
    page_unit: HashMap<u32, u32>,
    slot_units: HashMap<u32, Vec<u32>>,
    units_per_slot: usize,
    /// per recurrent layer: `(unit within the slot, byte offset)` of the conv window and of the state
    pub(super) conv_at: Vec<(usize, usize)>,
    pub(super) s_at: Vec<(usize, usize)>,
    /// per attention layer: byte offsets of the key and the value block in a page
    pub(super) kv_at: Vec<(usize, usize)>,
    pub(super) seqs: HashMap<u32, Seq>,
    pub(super) tbl: Buf,
    pub(super) tbl_cap: usize,
    tbl_free: Vec<usize>,
    pub(super) arena: Buf,
    pub(super) logits: Buf,
    pub(super) logit_rows: usize,
    /// seconds per op of the passes since `set_profiling(true)`
    pub(super) prof: Option<std::collections::BTreeMap<&'static str, f64>>,
}

impl Batch {
    pub fn layout(&self) -> BatchLayout {
        self.lay
    }
    pub fn n_seqs(&self) -> usize {
        self.seqs.len()
    }
    pub fn pos(&self, seq: u32) -> Option<usize> {
        self.seqs.get(&seq).map(|s| s.pos)
    }
    /// Units not bound to a page or a slot.
    pub fn free_units(&self) -> usize {
        self.free.len()
    }
    /// Time every op of the following passes (a device sync after each).
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Default::default);
    }
    pub fn profile(&self) -> Vec<(&'static str, f64)> {
        self.prof.as_ref().map(|p| p.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default()
    }

    fn take(&mut self) -> Result<u32, String> {
        self.free.pop().ok_or_else(|| "batch pool exhausted: pages and slots in use exceed the budget".to_string())
    }
    /// Pool byte offset of page `id` (bound on first use).
    pub(super) fn page_off(&mut self, id: u32) -> Result<usize, String> {
        let u = match self.page_unit.get(&id) {
            Some(u) => *u,
            None => {
                let u = self.take()?;
                self.page_unit.insert(id, u);
                u
            }
        };
        Ok(u as usize * self.lay.page_bytes)
    }
    fn slot(&mut self, id: u32) -> Result<&[u32], String> {
        if !self.slot_units.contains_key(&id) {
            if self.free.len() < self.units_per_slot {
                return Err("batch pool exhausted: pages and slots in use exceed the budget".into());
            }
            let at = self.free.len() - self.units_per_slot;
            let units = self.free.split_off(at);
            self.slot_units.insert(id, units);
        }
        Ok(&self.slot_units[&id])
    }
    /// The pieces of slot `id` as `(pool byte offset, bytes)`, conv windows then states.
    fn pieces(&mut self, id: u32, conv_bytes: usize, s_bytes: usize) -> Result<Vec<(usize, usize)>, String> {
        let unit = self.lay.page_bytes;
        let (conv_at, s_at) = (self.conv_at.clone(), self.s_at.clone());
        let units = self.slot(id)?;
        let at = |(u, off): (usize, usize)| units[u] as usize * unit + off;
        Ok(conv_at.iter().map(|p| (at(*p), conv_bytes)).chain(s_at.iter().map(|p| (at(*p), s_bytes))).collect())
    }
    /// Views of layer `ig`'s conv window and state in slot `id` (which is bound).
    pub(super) fn state_views(&self, id: u32, ig: usize) -> (View, View) {
        let units = &self.slot_units[&id];
        let at = |(u, off): (usize, usize)| self.pool.at(units[u] as usize * self.lay.page_bytes + off);
        (at(self.conv_at[ig]), at(self.s_at[ig]))
    }
}

fn dev(e: bonsai_gpu::Error) -> String {
    e.to_string()
}

impl<B: Backend> GpuModel<B> {
    /// Allocate the pool, the page tables and the arena of multi-sequence
    /// passes, and switch the backend to the serving regime.
    pub fn batch_new(&mut self, o: BatchOptions) -> Result<Batch, String> {
        let hp = &self.hp;
        if !o.page_rows.is_power_of_two() || o.page_rows < 16 || o.max_rows == 0 || o.max_seqs == 0 {
            return Err("batch: page_rows must be a power of two >= 16; max_rows and max_seqs at least 1".into());
        }
        if o.n_ctx > self.rope_ctx {
            return Err(format!("batch: n_ctx {} exceeds the model's RoPE table ({})", o.n_ctx, self.rope_ctx));
        }
        let kv_block = o.page_rows * hp.n_embd_kv() * 2;
        let (conv_bytes, s_bytes) = (hp.conv_state_len() * 4, hp.gdn_state_len() * 4);
        let n_attn = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn(_))).count();
        let n_gdn = self.layers.len() - n_attn;
        let unit = (n_attn * 2 * kv_block).max(conv_bytes).max(s_bytes).max(256).next_multiple_of(256);
        let kv_at = (0..n_attn).map(|ia| (ia * 2 * kv_block, ia * 2 * kv_block + kv_block)).collect();
        // a slot's pieces, first fit into units
        let (mut u, mut off) = (0usize, 0usize);
        let mut place = |bytes: usize| {
            if off + bytes > unit {
                u += 1;
                off = 0;
            }
            off += bytes;
            (u, off - bytes)
        };
        let s_at: Vec<(usize, usize)> = (0..n_gdn).map(|_| place(s_bytes)).collect();
        let conv_at: Vec<(usize, usize)> = (0..n_gdn).map(|_| place(conv_bytes)).collect();
        let units_per_slot = if n_gdn == 0 { 0 } else { u + 1 };
        let n_units = o.budget_bytes / unit;
        if n_units < units_per_slot + 1 {
            return Err(format!("batch: a budget of {} bytes holds no sequence (a page is {} bytes, a state slot {})", o.budget_bytes, unit, units_per_slot * unit));
        }
        let widths = super::SlotWidths::new(hp);
        let per_row: usize = widths.w.iter().sum::<usize>() - hp.n_embd; // without `t`
        let tbl_cap = o.n_ctx.div_ceil(o.page_rows);
        let logit_rows = o.max_rows.min(o.max_seqs);
        let pool = self.be.alloc(n_units * unit).map_err(dev)?;
        let tbl = self.be.alloc((o.max_seqs * tbl_cap * 8).max(16)).map_err(dev)?;
        // one more residual-width column: the rows the head reads
        let arena = self.be.alloc(o.max_rows * (per_row + hp.n_embd) * 4).map_err(dev)?;
        let logits = self.be.alloc(logit_rows * hp.n_vocab * 4).map_err(dev)?;
        self.be.set_fixed_point(true);
        self.be.set_rows_exact(true);
        Ok(Batch {
            lay: BatchLayout { n_ctx: o.n_ctx, page_rows: o.page_rows, max_rows: o.max_rows, page_bytes: unit, state_bytes: units_per_slot * unit, budget_bytes: n_units * unit },
            pool,
            free: (0..n_units as u32).rev().collect(),
            page_unit: HashMap::new(),
            slot_units: HashMap::new(),
            units_per_slot,
            conv_at,
            s_at,
            kv_at,
            seqs: HashMap::new(),
            tbl,
            tbl_cap,
            tbl_free: (0..o.max_seqs).rev().collect(),
            arena,
            logits,
            logit_rows,
            prof: None,
        })
    }

    /// Free a batch's device memory and leave the serving regime.
    pub fn batch_free(&mut self, b: Batch) {
        let _ = self.be.sync();
        for buf in [b.pool, b.tbl, b.arena, b.logits] {
            let _ = self.be.free(buf);
        }
        self.be.set_fixed_point(false);
        self.be.set_rows_exact(false);
    }

    /// Open `seq` at `pos` on state slot `slot`: a copy of slot `from` (a
    /// checkpoint taken at `pos`), or the empty state (`pos` must be 0).
    pub fn batch_seq_open(&mut self, b: &mut Batch, seq: u32, slot: u32, from: Option<u32>, pos: usize) -> Result<(), String> {
        if b.seqs.contains_key(&seq) {
            return Err(format!("batch: sequence {seq} is already open"));
        }
        if from.is_none() && pos != 0 {
            return Err("batch: a sequence without a checkpoint starts at position 0".into());
        }
        let (cb, sb) = (self.hp.conv_state_len() * 4, self.hp.gdn_state_len() * 4);
        let dst = b.pieces(slot, cb, sb)?;
        match from {
            Some(f) if f != slot => {
                let src = b.pieces(f, cb, sb)?;
                for ((s, n), (d, _)) in src.iter().zip(&dst) {
                    self.be.copy(b.pool.at(*s), b.pool.at(*d), *n).map_err(dev)?;
                }
            }
            Some(_) => {}
            None => {
                for (d, n) in &dst {
                    self.be.zero(b.pool.at(*d), *n).map_err(dev)?;
                }
            }
        }
        let tbl = b.tbl_free.pop().ok_or("batch: too many open sequences")?;
        b.seqs.insert(seq, Seq { slot, pos, tbl, pages: Vec::new() });
        Ok(())
    }

    /// Close `seq`; its slot keeps its state.
    pub fn batch_seq_close(&mut self, b: &mut Batch, seq: u32) {
        if let Some(s) = b.seqs.remove(&seq) {
            b.tbl_free.push(s.tbl);
        }
    }

    /// Copy the state of `seq` into slot `dst` (a checkpoint).
    pub fn batch_save_state(&mut self, b: &mut Batch, seq: u32, dst: u32) -> Result<(), String> {
        let slot = b.seqs.get(&seq).ok_or_else(|| format!("batch: unknown sequence {seq}"))?.slot;
        let (cb, sb) = (self.hp.conv_state_len() * 4, self.hp.gdn_state_len() * 4);
        let (src, dst) = (b.pieces(slot, cb, sb)?, b.pieces(dst, cb, sb)?);
        for ((s, n), (d, _)) in src.iter().zip(&dst) {
            self.be.copy(b.pool.at(*s), b.pool.at(*d), *n).map_err(dev)?;
        }
        Ok(())
    }

    /// Copy page `src` into page `dst` (a fork's partly filled last page).
    pub fn batch_copy_page(&mut self, b: &mut Batch, src: u32, dst: u32) -> Result<(), String> {
        let (s, d) = (b.page_off(src)?, b.page_off(dst)?);
        let bytes = b.kv_at.last().map(|(_, v)| v + (v - b.kv_at[b.kv_at.len() - 1].0)).unwrap_or(0);
        self.be.copy(b.pool.at(s), b.pool.at(d), bytes).map_err(dev)
    }

    /// The scheduler no longer uses these pages and slots.
    pub fn batch_release(&mut self, b: &mut Batch, pages: &[u32], slots: &[u32]) {
        for p in pages {
            if let Some(u) = b.page_unit.remove(p) {
                b.free.push(u);
            }
        }
        for s in slots {
            if let Some(us) = b.slot_units.remove(s) {
                b.free.extend(us);
            }
        }
    }

    /// Bring `seq`'s row of the device page table in line with `pages`
    /// (the first `need` of them). Nothing is queued on the device between
    /// passes, so the upload cannot race a kernel.
    pub(super) fn batch_table(&mut self, b: &mut Batch, seq: u32, pages: &[u32], need: usize) -> Result<View, String> {
        if need > pages.len() || need > b.tbl_cap {
            return Err(format!("batch: sequence {seq} needs {need} pages, its entry brings {} (the table holds {})", pages.len(), b.tbl_cap));
        }
        let row = b.seqs[&seq].tbl;
        let have = b.seqs[&seq].pages.clone();
        let lo = (0..need).find(|i| have.get(*i) != Some(&pages[*i]));
        if let Some(lo) = lo {
            let mut raw = Vec::with_capacity((need - lo) * 8);
            for p in &pages[lo..need] {
                raw.extend_from_slice(&(b.page_off(*p)? as u64).to_le_bytes());
            }
            self.be.upload(b.tbl.at((row * b.tbl_cap + lo) * 8), &raw).map_err(dev)?;
            let s = b.seqs.get_mut(&seq).unwrap();
            s.pages.truncate(lo);
            s.pages.extend_from_slice(&pages[lo..need]);
        }
        Ok(b.tbl.at(row * b.tbl_cap * 8))
    }
}
