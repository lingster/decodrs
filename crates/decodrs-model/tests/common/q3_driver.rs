//! A minimal caller of `Qwen3Batch` for tests: hands out page ids the way a
//! scheduler would and records logits by (sequence, position).

use std::collections::BTreeMap;

use decodrs_api::Logits;
use decodrs_gpu::q3::Qwen3Ops;
use decodrs_model::qwen3::batch::{Q3Entry, Qwen3Batch};

pub struct Seq {
    pub id: u32,
    pub pos: usize,
    pub pages: Vec<u32>,
}

pub struct Driver<B: Qwen3Ops> {
    pub b: Qwen3Batch<B>,
    next_page: u32,
    /// `(sequence, position after the token)` -> dense logits
    pub out: BTreeMap<(u32, usize), Vec<f32>>,
}

pub fn dense(l: Logits) -> Vec<f32> {
    match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("dense logits expected"),
    }
}

impl<B: Qwen3Ops> Driver<B> {
    pub fn new(b: Qwen3Batch<B>) -> Self {
        Driver { b, next_page: 0, out: BTreeMap::new() }
    }

    pub fn open(&mut self, id: u32) -> Seq {
        self.b.seq_open(id, 0).unwrap();
        Seq { id, pos: 0, pages: Vec::new() }
    }

    /// Sequence `id` forked from `src` at position `at <= src.pos`: full
    /// pages shared, a partly filled last page copied. No state to copy.
    pub fn fork(&mut self, id: u32, src: &Seq, at: usize) -> Seq {
        let pr = self.b.layout().page_rows;
        let full = at / pr;
        let mut pages = src.pages[..full].to_vec();
        if at % pr != 0 {
            let p = self.page();
            self.b.copy_page(src.pages[full], p, at % pr).unwrap();
            pages.push(p);
        }
        self.b.seq_open(id, at).unwrap();
        Seq { id, pos: at, pages }
    }

    fn page(&mut self) -> u32 {
        self.next_page += 1;
        self.next_page - 1
    }

    /// One pass of prompt rows: `(sequence, tokens)` per entry, dense logits after every entry.
    pub fn pass(&mut self, work: &mut [(&mut Seq, &[u32])]) {
        self.pass_kind(work, false)
    }

    /// One pass of generated tokens (one row per entry, `RowKind::Decode`).
    pub fn decode(&mut self, work: &mut [(&mut Seq, &[u32])]) {
        self.pass_kind(work, true)
    }

    fn pass_kind(&mut self, work: &mut [(&mut Seq, &[u32])], decode: bool) {
        let n = if decode { work.len() } else { 0 };
        self.mixed(work, n)
    }

    /// One pass whose first `n_decode` entries are generated tokens (one row
    /// each) and the rest prompt rows, as a scheduler mixes them.
    pub fn mixed(&mut self, work: &mut [(&mut Seq, &[u32])], n_decode: usize) {
        let pr = self.b.layout().page_rows;
        for (s, t) in work.iter_mut() {
            while s.pages.len() * pr < s.pos + t.len() {
                let p = self.page();
                s.pages.push(p);
            }
        }
        let entries: Vec<Q3Entry> = work.iter().enumerate().map(|(i, (s, t))| Q3Entry { seq: s.id, pos: s.pos, tokens: t, pages: &s.pages, logits: Some(0), decode: i < n_decode }).collect();
        let res = self.b.eval(&entries).unwrap();
        for ((s, t), l) in work.iter_mut().zip(res) {
            s.pos += t.len();
            self.out.insert((s.id, s.pos), dense(l.unwrap()));
        }
    }

    /// Feed each sequence its tokens in chunks of at most `chunk` rows, all
    /// sequences in the same passes; the dense logits after each one's last token.
    pub fn prompts(&mut self, seqs: &mut [Seq], toks: &[Vec<u32>], chunk: usize) -> Vec<Vec<f32>> {
        let mut done = vec![0usize; seqs.len()];
        loop {
            let mut work: Vec<(&mut Seq, &[u32])> = Vec::new();
            let mut room = self.b.options().max_rows;
            for ((s, t), d) in seqs.iter_mut().zip(toks).zip(done.iter_mut()) {
                if *d < t.len() && room > 0 {
                    let e = (*d + chunk.min(room)).min(t.len());
                    room -= e - *d;
                    work.push((s, &t[*d..e]));
                    *d = e;
                }
            }
            if work.is_empty() {
                break;
            }
            self.pass(&mut work);
        }
        seqs.iter().map(|s| self.out[&(s.id, s.pos)].clone()).collect()
    }
}
