//! The page pool, its binding to the scheduler's page ids, and the per-pass
//! row table every op of a pass reads.
//!
//! # Memory plan
//!
//! The only per-sequence memory is key/value rows: a **page** holds
//! `page_rows` positions of the keys and values of every layer, f16
//! (`page_rows x n_layer x 2 x n_head_kv x hd x 2` bytes: 1.75 MiB at 16
//! positions on Qwen3-0.6B). Layer `l`'s keys start at `2 l kv_block`
//! inside a page, its values at `(2 l + 1) kv_block`. Rows are prefix-pure
//! (no state carried past them), so a page is shared by reference between
//! sequences with a common prefix and a sequence can be truncated or forked
//! at any position: no state slots.
//!
//! # Row table
//!
//! u32 words uploaded once per pass, for `R` rows of `S` sequences, `L`
//! rows wanting logits and `P` page-table entries per sequence (the most
//! any sequence of the pass needs):
//!
//! ```text
//! pos [R] | seq [R] | span [S][2] | tokens [R] | logit rows [L] | pages [S][P]
//! ```

use std::collections::HashMap;

use decodrs_gpu::ink::{InkRows, KvPages};
use decodrs_gpu::{Backend, Buf, View};

use super::weights::dev;

/// Geometry of the pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q3Layout {
    pub page_rows: usize,
    /// Bytes of one layer's keys (or values) in a page.
    pub kv_block: usize,
    pub page_bytes: usize,
    pub n_pages: usize,
    pub n_layer: usize,
}

impl Q3Layout {
    pub fn new(page_rows: usize, n_layer: usize, kv_width: usize, budget_bytes: usize) -> Result<Self, String> {
        if page_rows == 0 {
            return Err("qwen3 batch: a page holds at least one position".into());
        }
        let kv_block = page_rows * kv_width * 2;
        let page_bytes = 2 * n_layer * kv_block;
        let n_pages = budget_bytes / page_bytes;
        if n_pages < 2 {
            return Err(format!("qwen3 batch: {budget_bytes} bytes hold no sequence (page {page_bytes} bytes)"));
        }
        Ok(Q3Layout { page_rows, kv_block, page_bytes, n_pages, n_layer })
    }

    pub fn budget_bytes(&self) -> usize {
        self.n_pages * self.page_bytes
    }
}

/// Blocks of the pool bound to page ids on first use, returned on release.
pub struct Pool {
    pub buf: Buf,
    free: Vec<u32>,
    pages: HashMap<u32, u32>,
}

impl Pool {
    pub fn new<B: Backend>(be: &mut B, lay: &Q3Layout) -> Result<Pool, String> {
        let buf = be.alloc(lay.n_pages * lay.page_bytes).map_err(dev)?;
        Ok(Pool { buf, free: (0..lay.n_pages as u32).rev().collect(), pages: HashMap::new() })
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// The block of page `id` (bound now if it is new).
    pub fn page(&mut self, id: u32) -> Result<u32, String> {
        if let Some(&u) = self.pages.get(&id) {
            return Ok(u);
        }
        let u = self.free.pop().ok_or("qwen3 batch: pool exhausted (pages in use exceed the budget)")?;
        self.pages.insert(id, u);
        Ok(u)
    }

    pub fn release(&mut self, pages: &[u32]) {
        for p in pages {
            if let Some(u) = self.pages.remove(p) {
                self.free.push(u);
            }
        }
    }

    pub fn block_view(&self, lay: &Q3Layout, b: u32) -> View {
        self.buf.at(b as usize * lay.page_bytes)
    }
}

/// One sequence of a pass as the row table sees it.
pub struct PassSeq<'a> {
    pub pos: usize,
    pub tokens: &'a [u32],
    /// Blocks covering positions `0 .. pos + tokens.len()`.
    pub blocks: Vec<u32>,
}

/// The views of one pass's row table.
pub struct RowTable {
    pub rows: InkRows,
    pub tokens: View,
    pub logit_rows: View,
    /// Leading positions (whole 512-key chunks) every sequence holds in the
    /// same blocks and none writes (`Q3Attn::shared_keys`).
    pub shared_keys: usize,
    pages: View,
    stride: usize,
}

/// Leading positions every sequence of the pass reads from the same blocks,
/// all before every sequence's first row, rounded down to `unit`.
fn shared_keys(page_rows: usize, unit: usize, seqs: &[PassSeq]) -> usize {
    if seqs.len() < 2 {
        return 0;
    }
    let limit = seqs.iter().map(|q| q.pos / page_rows).min().unwrap_or(0);
    let first = &seqs[0].blocks;
    let n = (0..limit).take_while(|&i| seqs.iter().all(|q| q.blocks[i] == first[i])).count();
    n * page_rows / unit * unit
}

impl RowTable {
    /// Build the table of `seqs` and the logit rows `want`, upload it into `meta`.
    pub fn upload<B: Backend>(be: &mut B, lay: &Q3Layout, meta: Buf, seqs: &[PassSeq], want: &[u32], chunk: usize, words: &mut Vec<u32>) -> Result<RowTable, String> {
        let (r, s) = (seqs.iter().map(|q| q.tokens.len()).sum::<usize>(), seqs.len());
        let stride = seqs.iter().map(|q| q.blocks.len()).max().unwrap_or(1).max(1);
        let w = words;
        w.clear();
        for q in seqs {
            w.extend((q.pos..q.pos + q.tokens.len()).map(|p| p as u32));
        }
        for (i, q) in seqs.iter().enumerate() {
            w.extend(std::iter::repeat_n(i as u32, q.tokens.len()));
        }
        let mut first = 0u32;
        for q in seqs {
            w.extend([first, q.tokens.len() as u32]);
            first += q.tokens.len() as u32;
        }
        let at_tok = w.len();
        for q in seqs {
            w.extend_from_slice(q.tokens);
        }
        let at_want = w.len();
        w.extend_from_slice(want);
        let at_pages = w.len();
        for q in seqs {
            w.extend_from_slice(&q.blocks);
            w.extend(std::iter::repeat_n(0, stride - q.blocks.len()));
        }
        let cap = be.size_of(meta).map_err(dev)? / 4;
        if w.len() > cap {
            return Err(format!("qwen3 batch: row table of {} words exceeds its buffer of {cap}", w.len()));
        }
        be.upload(meta.into(), decodrs_gpu::host::u32_bytes(w)).map_err(dev)?;
        let max_kv = seqs.iter().map(|q| q.pos + q.tokens.len()).max().unwrap_or(0);
        let max_seq_rows = seqs.iter().map(|q| q.tokens.len()).max().unwrap_or(0);
        let rows = InkRows { n_rows: r, n_seqs: s, pos: meta.at(0), seq: meta.at(4 * r), span: meta.at(8 * r), max_kv, max_seq_rows };
        let at = |i: usize| meta.at(4 * i);
        Ok(RowTable { rows, tokens: at(at_tok), logit_rows: at(at_want), shared_keys: shared_keys(lay.page_rows, chunk, seqs), pages: at(at_pages), stride })
    }

    /// Where layer `l`'s keys and values live.
    pub fn kv(&self, lay: &Q3Layout, pool: Buf, l: usize) -> KvPages {
        let k_off = 2 * l * lay.kv_block;
        KvPages { pool: pool.into(), table: self.pages, table_stride: self.stride, wrap: 0, page_rows: lay.page_rows, block_bytes: lay.page_bytes, k_off, v_off: k_off + lay.kv_block }
    }
}
