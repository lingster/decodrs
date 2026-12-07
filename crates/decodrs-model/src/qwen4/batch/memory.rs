//! The two pools of units, their binding to the scheduler's page and slot
//! ids, and the per-pass row table every op of a pass reads.
//!
//! Row table (u32 words, uploaded once per pass), for `R` rows of `S`
//! sequences:
//!
//! ```text
//! pos [R] | seq [R] | span [S][2] | pages [S][table_len] | slot [units_per_slot][S]
//! ```
//!
//! `pages` are the unit ids of each sequence's page table, `slot` every
//! unit of its state slot; both index either part's pool.

use std::collections::HashMap;

use decodrs_gpu::q4::{ConvState, InkRows, KvPages, Q4Pages, Qwen4Ops};
use decodrs_gpu::{Backend, Buf, View};

use super::layout::{BlockPlace, Q4Layout};

pub(crate) fn dev(e: decodrs_gpu::Error) -> String {
    e.to_string()
}

/// Units bound to page and slot ids on first use, returned on release.
pub struct Pool {
    /// One buffer per part in use.
    pub bufs: Vec<Buf>,
    free: Vec<u32>,
    pages: HashMap<u32, u32>,
    slots: HashMap<u32, Vec<u32>>,
    units_per_slot: usize,
}

impl Pool {
    /// Allocate each part's pool after announcing the part (`place_hint`),
    /// so a two-card backend keeps it on that part's card.
    pub fn new<B: Qwen4Ops>(be: &mut B, lay: &Q4Layout) -> Result<Pool, String> {
        let mut part = |p: usize| -> Result<Buf, String> {
            be.place_hint(p, 2).map_err(dev)?;
            be.q4_alloc_placed(lay.n_units * lay.unit_bytes).map_err(dev)
        };
        let bufs = (0..lay.parts).map(&mut part).collect::<Result<Vec<_>, _>>()?;
        Ok(Pool { bufs, free: (0..lay.n_units as u32).rev().collect(), pages: HashMap::new(), slots: HashMap::new(), units_per_slot: lay.units_per_slot })
    }

    /// Allocate a 1-part pool placed on a specific device `part_hint` (used by
    /// the built-in MTP layer so it sits on the last card alongside `hc_head`).
    pub fn new_on_part<B: Qwen4Ops>(be: &mut B, lay: &Q4Layout, part_hint: usize) -> Result<Pool, String> {
        assert_eq!(lay.parts, 1);
        be.place_hint(part_hint, 2).map_err(dev)?;
        let buf = be.q4_alloc_placed(lay.n_units * lay.unit_bytes).map_err(dev)?;
        Ok(Pool { bufs: vec![buf], free: (0..lay.n_units as u32).rev().collect(), pages: HashMap::new(), slots: HashMap::new(), units_per_slot: lay.units_per_slot })
    }

    pub fn free_units(&self) -> usize {
        self.free.len()
    }

    fn exhausted() -> String {
        "qwen4 batch: pool exhausted (pages and slots in use exceed the budget)".into()
    }

    pub fn page(&mut self, id: u32) -> Result<u32, String> {
        if let Some(&u) = self.pages.get(&id) {
            return Ok(u);
        }
        let u = self.free.pop().ok_or_else(Self::exhausted)?;
        self.pages.insert(id, u);
        Ok(u)
    }

    pub fn slot(&mut self, id: u32) -> Result<Vec<u32>, String> {
        if let Some(u) = self.slots.get(&id) {
            return Ok(u.clone());
        }
        if self.free.len() < self.units_per_slot {
            return Err(Self::exhausted());
        }
        let units = self.free.split_off(self.free.len() - self.units_per_slot);
        self.slots.insert(id, units.clone());
        Ok(units)
    }

    pub fn release(&mut self, pages: &[u32], slots: &[u32]) {
        for p in pages {
            if let Some(u) = self.pages.remove(p) {
                self.free.push(u);
            }
        }
        for s in slots {
            if let Some(us) = self.slots.remove(s) {
                self.free.extend(us);
            }
        }
    }

    /// Unit `u` of part `p`.
    pub fn unit_view(&self, lay: &Q4Layout, p: usize, u: u32) -> View {
        self.bufs[p].at(u as usize * lay.unit_bytes)
    }

    /// Copy units `src` to `dst` in both parts.
    pub fn copy_units<B: Backend>(&self, be: &mut B, lay: &Q4Layout, src: &[u32], dst: &[u32]) -> Result<(), String> {
        for p in 0..self.bufs.len() {
            for (&s, &d) in src.iter().zip(dst) {
                be.copy(self.unit_view(lay, p, s), self.unit_view(lay, p, d), lay.unit_bytes).map_err(dev)?;
            }
        }
        Ok(())
    }

    /// Zero units `us` in both parts.
    pub fn zero_units<B: Backend>(&self, be: &mut B, lay: &Q4Layout, us: &[u32]) -> Result<(), String> {
        for p in 0..self.bufs.len() {
            for &u in us {
                be.zero(self.unit_view(lay, p, u), lay.unit_bytes).map_err(dev)?;
            }
        }
        Ok(())
    }
}

/// One sequence of a pass as the row table sees it.
pub struct PassSeq {
    pub pos: usize,
    pub n_rows: usize,
    /// Units of its pages (covering `0 .. pos + n_rows`).
    pub pages: Vec<u32>,
    /// Units of its state slot.
    pub slot: Vec<u32>,
}

/// The views of one pass's row table.
pub struct RowTable {
    pub rows: InkRows,
    /// Leading positions (whole pages) every sequence of the pass reads
    /// from the same units and none writes. 0 with a single sequence.
    pub shared_keys: usize,
    pages: View,
    slot: View,
    n_seqs: usize,
}

fn shared_keys(page_rows: usize, seqs: &[PassSeq]) -> usize {
    if seqs.len() < 2 {
        return 0;
    }
    let limit = seqs.iter().map(|q| q.pos / page_rows).min().unwrap_or(0);
    let first = &seqs[0].pages;
    (0..limit).take_while(|&i| seqs.iter().all(|q| q.pages[i] == first[i])).count() * page_rows
}

impl RowTable {
    /// Build and upload the table of `seqs` into `meta`.
    pub fn upload<B: Backend>(be: &mut B, lay: &Q4Layout, meta: Buf, seqs: &[PassSeq]) -> Result<RowTable, String> {
        let (r, s) = (seqs.iter().map(|q| q.n_rows).sum::<usize>(), seqs.len());
        let mut w: Vec<u32> = Vec::with_capacity(lay.meta_words());
        for q in seqs {
            w.extend((q.pos..q.pos + q.n_rows).map(|p| p as u32));
        }
        for (i, q) in seqs.iter().enumerate() {
            w.extend(std::iter::repeat_n(i as u32, q.n_rows));
        }
        let mut first = 0u32;
        for q in seqs {
            w.extend([first, q.n_rows as u32]);
            first += q.n_rows as u32;
        }
        let at_pages = w.len();
        for q in seqs {
            let mut t = q.pages.clone();
            t.resize(lay.table_len, 0);
            w.extend(t);
        }
        let at_slot = w.len();
        for u in 0..lay.units_per_slot {
            w.extend(seqs.iter().map(|q| q.slot[u]));
        }
        let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        be.upload(meta.into(), &b).map_err(dev)?;
        // exact: device kernels plan their grids from these
        let max_kv = seqs.iter().map(|q| q.pos + q.n_rows).max().unwrap_or(0);
        let max_seq_rows = seqs.iter().map(|q| q.n_rows).max().unwrap_or(0);
        let rows = InkRows { n_rows: r, n_seqs: s, pos: meta.at(0), seq: meta.at(4 * r), span: meta.at(8 * r), max_kv, max_seq_rows };
        Ok(RowTable { rows, shared_keys: shared_keys(lay.page_rows, seqs), pages: meta.at(4 * at_pages), slot: meta.at(4 * at_slot), n_seqs: s })
    }

    /// The cache of attention block `il`.
    pub fn pages(&self, lay: &Q4Layout, pool: &Pool, il: usize) -> Q4Pages {
        let BlockPlace::Attn { part, k_off, v_off, raw_off, pooled_off } = lay.blocks[il] else { panic!("block {il} is not an attention block") };
        let kv = KvPages { pool: pool.bufs[part].into(), table: self.pages, table_stride: lay.table_len, wrap: 0, page_rows: lay.page_rows, block_bytes: lay.unit_bytes, k_off, v_off };
        Q4Pages { kv, raw_off, pooled_off, kv_q4: lay.kv_q4 }
    }

    /// A state piece at `(unit, offset)` of part `part`.
    pub fn state(&self, lay: &Q4Layout, pool: &Pool, part: usize, at: (usize, usize)) -> ConvState {
        ConvState { pool: pool.bufs[part].into(), blocks: View { off: self.slot.off + 4 * at.0 * self.n_seqs, ..self.slot }, block_bytes: lay.unit_bytes, off: at.1 }
    }
}
