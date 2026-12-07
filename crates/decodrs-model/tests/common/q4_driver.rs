//! A minimal caller of `Qwen4Batch` for tests (`ink_driver.rs` for the qwen4exp pass): hands out page and slot ids
//! the way a scheduler would and records logits by (sequence, position).

use std::collections::BTreeMap;

use decodrs_api::Logits;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Q4Entry, Qwen4Batch};

pub struct Seq {
    pub id: u32,
    pub pos: usize,
    pub pages: Vec<u32>,
    pub slot: u32,
}

/// Ids and recorded logits around an [`Qwen4Batch`].
pub struct Driver<B: Qwen4Ops> {
    pub b: Qwen4Batch<B>,
    next_page: u32,
    next_slot: u32,
    /// `(sequence, position of the token after which the logits are)` -> logits
    pub out: BTreeMap<(u32, usize), Vec<f32>>,
}

pub fn dense(l: Logits) -> Vec<f32> {
    match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("dense logits expected"),
    }
}

impl<B: Qwen4Ops> Driver<B> {
    pub fn new(b: Qwen4Batch<B>) -> Self {
        Driver { b, next_page: 0, next_slot: 0, out: BTreeMap::new() }
    }

    pub fn slot(&mut self) -> u32 {
        self.next_slot += 1;
        self.next_slot - 1
    }

    /// A new empty sequence `id`.
    pub fn open(&mut self, id: u32) -> Seq {
        let slot = self.slot();
        self.b.seq_open(id, slot, None, 0).unwrap();
        Seq { id, pos: 0, pages: Vec::new(), slot }
    }

    /// A checkpoint of `s` in a new slot.
    pub fn checkpoint(&mut self, s: &Seq) -> u32 {
        let slot = self.slot();
        self.b.save_state(s.id, slot).unwrap();
        slot
    }

    /// Sequence `id` forked from `src` at its position (checkpoint `ckpt`):
    /// full pages shared, a partly filled last page copied.
    pub fn fork(&mut self, id: u32, src: &Seq, ckpt: u32) -> Seq {
        let pr = self.b.layout().page_rows;
        let full = src.pos / pr;
        let mut pages = src.pages[..full].to_vec();
        if src.pos % pr != 0 {
            let p = self.page();
            self.b.copy_page(src.pages[full], p).unwrap();
            pages.push(p);
        }
        let slot = self.slot();
        self.b.seq_open(id, slot, Some(ckpt), src.pos).unwrap();
        Seq { id, pos: src.pos, pages, slot }
    }

    /// Close a sequence that shares no page, and free its pages and slot.
    pub fn close(&mut self, s: Seq) {
        self.b.seq_close(s.id);
        self.b.release(&s.pages, &[s.slot]);
        self.out.retain(|k, _| k.0 != s.id);
    }

    fn page(&mut self) -> u32 {
        self.next_page += 1;
        self.next_page - 1
    }

    /// One pass: `(sequence, tokens)` per entry, logits after every entry.
    pub fn pass(&mut self, work: &mut [(&mut Seq, &[u32])]) {
        let pr = self.b.layout().page_rows;
        for (s, t) in work.iter_mut() {
            while s.pages.len() * pr < s.pos + t.len() {
                let p = self.page();
                s.pages.push(p);
            }
        }
        let entries: Vec<Q4Entry> = work.iter().map(|(s, t)| Q4Entry { seq: s.id, pos: s.pos, tokens: t, pages: &s.pages, logits: Some(0) }).collect();
        let res = self.b.eval(&entries).unwrap();
        for ((s, t), l) in work.iter_mut().zip(res) {
            s.pos += t.len();
            self.out.insert((s.id, s.pos), dense(l.unwrap()));
        }
    }
}

pub fn tiny_options() -> Q4BatchOptions {
    Q4BatchOptions { n_ctx: 256, page_rows: 8, max_rows: 40, max_seq_rows: 12, max_seqs: 4, split: None, budget_bytes: 64 << 20, keep_free: 0, kv_q4: false }
}
