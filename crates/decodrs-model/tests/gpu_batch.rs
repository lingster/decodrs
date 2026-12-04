//! Multi-sequence serving passes (`GpuModel::batch_eval`): a sequence's
//! logits do not depend on what else is in the pass, on which pages and
//! slots it lives, or on whether it was forked from a checkpoint.

mod common;

use std::collections::HashMap;

use decodrs_api::Logits;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;
use decodrs_model::{Batch, BatchEntry, BatchOptions, GpuModel, GpuOptions};
use common::*;

const PR: usize = 16;

fn bits(l: &Logits) -> Vec<u32> {
    match l {
        Logits::Dense(v) => v.iter().map(|x| x.to_bits()).collect(),
        Logits::Sparse(_) => panic!("asked for every logit"),
    }
}

/// The scheduler's side of a batch, as simple as it gets: page ids handed
/// out in a scrambled order, one slot per sequence.
struct Host {
    next_page: u32,
    pages: HashMap<u32, Vec<u32>>,
    pos: HashMap<u32, usize>,
}

impl Host {
    fn new() -> Self {
        Host { next_page: 0, pages: HashMap::new(), pos: HashMap::new() }
    }
    fn page(&mut self) -> u32 {
        self.next_page += 1;
        (self.next_page * 7919) % 100_003
    }
    fn open<B: Backend>(&mut self, m: &mut GpuModel<B>, b: &mut Batch, seq: u32) {
        m.batch_seq_open(b, seq, 1000 + seq, None, 0).unwrap();
        self.pages.insert(seq, Vec::new());
        self.pos.insert(seq, 0);
    }
    /// `seq` continues from a copy of `from` as it is now.
    fn fork<B: Backend>(&mut self, m: &mut GpuModel<B>, b: &mut Batch, from: u32, seq: u32) {
        let pos = self.pos[&from];
        let ckpt = 5000 + seq;
        m.batch_save_state(b, from, ckpt).unwrap();
        m.batch_seq_open(b, seq, 1000 + seq, Some(ckpt), pos).unwrap();
        m.batch_release(b, &[], &[ckpt]);
        let mut pages = self.pages[&from][..pos.div_ceil(PR)].to_vec();
        if pos % PR != 0 {
            let fresh = self.page();
            m.batch_copy_page(b, *pages.last().unwrap(), fresh).unwrap();
            *pages.last_mut().unwrap() = fresh;
        }
        self.pages.insert(seq, pages);
        self.pos.insert(seq, pos);
    }
    /// One pass: `(seq, tokens, decode)` each.
    fn pass<B: Backend>(&mut self, m: &mut GpuModel<B>, b: &mut Batch, rows: &[(u32, &[u32], bool)]) -> Vec<Logits> {
        for (seq, t, _) in rows {
            let need = (self.pos[seq] + t.len()).div_ceil(PR);
            while self.pages[seq].len() < need {
                let p = self.page();
                self.pages.get_mut(seq).unwrap().push(p);
            }
        }
        let entries: Vec<BatchEntry> = rows.iter().map(|(seq, t, decode)| BatchEntry { seq: *seq, pos: self.pos[seq], tokens: t, pages: &self.pages[seq], decode: *decode, logits: Some(0) }).collect();
        let out = m.batch_eval(b, &entries).unwrap();
        for (seq, t, _) in rows {
            *self.pos.get_mut(seq).unwrap() += t.len();
        }
        out.into_iter().map(|l| l.unwrap()).collect()
    }
}

fn batch<B: Backend>(m: &mut GpuModel<B>, max_seqs: usize, shared: bool) -> Batch {
    // a page of the tiny model is small: the unit is a state piece
    let o = BatchOptions { n_ctx: 96, page_rows: PR, max_rows: 48, max_seqs, budget_bytes: 0, shared_attention: shared };
    let probe = m.batch_new(BatchOptions { budget_bytes: 1 << 30, ..o.clone() }).unwrap();
    let lay = probe.layout();
    m.batch_free(probe);
    m.batch_new(BatchOptions { budget_bytes: max_seqs * (lay.state_bytes + 8 * lay.page_bytes) + 2 * lay.state_bytes, ..o }).unwrap()
}

/// `prompt` in pieces of `chunk`, then `gen` one token per pass: the logits of every pass.
fn alone<B: Backend>(m: &mut GpuModel<B>, prompt: &[u32], chunk: usize, gen: &[u32], shared: bool) -> Vec<Vec<u32>> {
    let mut b = batch(m, 1, shared);
    let mut h = Host::new();
    h.open(m, &mut b, 0);
    let mut out = Vec::new();
    for c in prompt.chunks(chunk) {
        out.push(bits(&h.pass(m, &mut b, &[(0, c, false)])[0]));
    }
    for t in gen {
        out.push(bits(&h.pass(m, &mut b, &[(0, std::slice::from_ref(t), true)])[0]));
    }
    m.batch_free(b);
    out
}

fn mixed<B: Backend + Send>(mk: &dyn Fn() -> B, what: &str, shared: bool) {
    for (path, kind) in [(ternary_model(301), "plain"), (ternary_model_folded(302), "folded")] {
        let file = TempModel(path);
        let mut m = GpuModel::load_with(&file.0, mk(), GpuOptions { chunk: 8, mtp: false, rope_ctx: 96, ..GpuOptions::new(8) }).unwrap();
        const CH: usize = 5;
        // three sequences: prompts of 7, 23 and 37 tokens (the last two cross pages)
        let prompts = [tokens(7, 11), tokens(23, 12), tokens(37, 13)];
        let gens = [tokens(30, 21), tokens(30, 22), tokens(30, 23)];
        // a fourth forks from sequence 1 after its prompt and 4 generated tokens (27 positions: mid page)
        let gen3 = tokens(20, 24);
        let want: Vec<Vec<Vec<u32>>> = (0..3).map(|i| alone(&mut m, &prompts[i], CH, &gens[i], shared)).collect();
        let fork_gen: Vec<u32> = gens[1][..4].iter().chain(&gen3).copied().collect();
        let want3 = alone(&mut m, &prompts[1], CH, &fork_gen, shared);

        let mut b = batch(&mut m, 4, shared);
        let mut h = Host::new();
        // staggered: sequence i arrives at step 2 * i; each prefills, then decodes
        let n_pre: Vec<usize> = prompts.iter().map(|p| p.len().div_ceil(CH)).collect();
        let mut step = [0usize; 4]; // passes done per sequence
        let mut forked = false;
        for tick in 0..200 {
            if tick % 2 == 0 && tick / 2 < 3 {
                h.open(&mut m, &mut b, (tick / 2) as u32);
            }
            if !forked && step[1] == n_pre[1] + 4 {
                h.fork(&mut m, &mut b, 1, 3);
                step[3] = n_pre[1] + 4;
                forked = true;
            }
            let mut rows: Vec<(u32, &[u32], bool)> = Vec::new();
            for i in 0..4usize {
                let open = if i < 3 { tick >= 2 * i } else { forked };
                // sequence 2 sits out every third pass
                if !open || (i == 2 && tick % 3 == 1) {
                    continue;
                }
                let (p, g, w): (&[u32], &[u32], &Vec<Vec<u32>>) = if i < 3 { (&prompts[i], &gens[i], &want[i]) } else { (&prompts[1], &fork_gen, &want3) };
                let np = p.len().div_ceil(CH);
                if step[i] >= w.len() {
                    continue;
                }
                if step[i] < np {
                    rows.push((i as u32, &p[step[i] * CH..(step[i] * CH + CH).min(p.len())], false));
                } else {
                    rows.push((i as u32, std::slice::from_ref(&g[step[i] - np]), true));
                }
            }
            if rows.is_empty() {
                continue;
            }
            let got = h.pass(&mut m, &mut b, &rows);
            for ((seq, _, _), l) in rows.iter().zip(&got) {
                let i = *seq as usize;
                let w = if i < 3 { &want[i] } else { &want3 };
                assert_eq!(bits(l), w[step[i]], "{what} {kind}: sequence {i}, its pass {}, tick {tick} ({} entries in the pass)", step[i], rows.len());
                step[i] += 1;
            }
        }
        assert!(forked && step[..3].iter().zip(&want).all(|(s, w)| *s == w.len()) && step[3] == want3.len(), "{what} {kind}: every sequence ran to its end");
        // closing and releasing gives every unit back
        for s in 0..4 {
            m.batch_seq_close(&mut b, s);
            let pages = h.pages[&s].clone();
            m.batch_release(&mut b, &pages, &[1000 + s]);
        }
        assert_eq!(b.free_units() * b.layout().page_bytes, b.layout().budget_bytes, "{what} {kind}: units leaked");
        m.batch_free(b);
    }
}

#[test]
fn batch_rows_equal_sequences_alone_cpu() {
    mixed(&CpuBackend::new, "cpu", false);
    mixed(&CpuBackend::new, "cpu, shared attention", true);
}

#[test]
fn batch_rows_equal_sequences_alone_nv() {
    if NvBackend::new().is_err() {
        eprintln!("no NVIDIA device: skipped");
        return;
    }
    mixed(&|| NvBackend::new().unwrap(), "nv", false);
    mixed(&|| NvBackend::new().unwrap(), "nv, shared attention", true);
}

/// On the CPU backend (one arithmetic) a prompt cut differently gives the same bits.
#[test]
fn batch_prompt_chunking_does_not_matter_cpu() {
    let file = TempModel(ternary_model(303));
    let mut m = GpuModel::load_with(&file.0, CpuBackend::new(), GpuOptions { chunk: 8, mtp: false, rope_ctx: 96, ..GpuOptions::new(8) }).unwrap();
    let (p, g) = (tokens(41, 31), tokens(6, 32));
    let a = alone(&mut m, &p, 41, &g, false);
    for chunk in [1usize, 4, 17] {
        let c = alone(&mut m, &p, chunk, &g, false);
        assert_eq!(c[c.len() - 7..], a[a.len() - 7..], "chunks of {chunk}");
    }
}

/// The recorded pass (`DECODRS_PASS_REPLAY`): a prompt in chunks and 30
/// one-token passes give the logits of direct launches, bit for bit, with
/// graphs built and replayed (NVIDIA only; tiny model).
#[test]
fn replayed_passes_equal_direct_launches_nv() {
    if NvBackend::try_new().is_none() {
        return;
    }
    let file = TempModel(ternary_model(305));
    let (p, g) = (tokens(23, 51), tokens(30, 52));
    let run = |replay: bool| {
        let mut nv = NvBackend::new().unwrap();
        nv.set_pass_replay(replay).unwrap();
        let mut m = GpuModel::load_with(&file.0, nv, GpuOptions { chunk: 8, mtp: false, rope_ctx: 96, ..GpuOptions::new(8) }).unwrap();
        let out = alone(&mut m, &p, 5, &g, false);
        (out, m.backend_mut().replay_stats())
    };
    let (direct, _) = run(false);
    let (replayed, st) = run(true);
    let st = st.unwrap();
    eprintln!("{st:?}");
    assert_eq!(replayed, direct, "replayed logits differ");
    assert!(st.replays > 0, "no graph replayed: {st:?}");
}
