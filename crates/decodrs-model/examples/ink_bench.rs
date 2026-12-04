//! Timing of the Inkling-2 pass (`inkling::batch`) on the NVIDIA backend:
//! decode passes of 1 and 8 rows at a given depth, prompt chunks of 256
//! rows, and a per-op breakdown of one decode pass.
//!
//! ```text
//! cargo run --release -p decodrs-model --example ink_bench -- <gguf> [depth=512] [rows=1,8]
//! ```

use std::time::Instant;

use decodrs_api::Logits;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::inkling::batch::{InkBatchOptions, InkEntry, InklingBatch};

struct Seq {
    id: u32,
    pos: usize,
    pages: Vec<u32>,
}

struct Bench {
    b: InklingBatch<NvBackend>,
    next_page: u32,
    /// FNV-1a over every returned logit (id-sorted): DECODRS_PASS_REPLAY on
    /// and off must print the same value
    hash: u64,
}

impl Bench {
    fn open(&mut self, id: u32) -> Seq {
        self.b.seq_open(id, id, None, 0).unwrap();
        Seq { id, pos: 0, pages: Vec::new() }
    }

    fn pass(&mut self, work: &mut [(&mut Seq, Vec<u32>)]) -> f64 {
        for (s, t) in work.iter_mut() {
            while s.pages.len() * 256 < s.pos + t.len() {
                s.pages.push(self.next_page);
                self.next_page += 1;
            }
        }
        let entries: Vec<InkEntry> = work.iter().map(|(s, t)| InkEntry { seq: s.id, pos: s.pos, tokens: t, pages: &s.pages, logits: Some(40) }).collect();
        let t0 = Instant::now();
        let out = self.b.eval(&entries).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        for l in out.into_iter().flatten() {
            let mut v = match l {
                Logits::Dense(v) => v.into_iter().enumerate().map(|(i, x)| (i as u32, x)).collect(),
                Logits::Sparse(v) => v,
            };
            v.sort_by_key(|p| p.0);
            for (i, x) in v {
                self.hash = (self.hash ^ ((i as u64) << 32 | x.to_bits() as u64)).wrapping_mul(0x100_0000_01b3);
            }
        }
        for (s, t) in work.iter_mut() {
            s.pos += t.len();
        }
        dt
    }
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed * 7919)) % 150000 + 1000).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: ink_bench <gguf> [depth] [rows,..]");
    let depth: usize = args.get(2).map_or(512, |d| d.parse().unwrap());
    let rows: Vec<usize> = args.get(3).map_or("1,8".into(), |r| r.clone()).split(',').map(|x| x.parse().unwrap()).collect();
    let max_seqs = *rows.iter().max().unwrap();
    let o = InkBatchOptions { n_ctx: (depth + 512).next_multiple_of(256), page_rows: 256, max_rows: 256, max_seq_rows: 256, max_seqs, budget_bytes: 0, keep_free: 512 << 20 };
    let t0 = Instant::now();
    let b = InklingBatch::load(path, NvBackend::new().unwrap(), &o).unwrap();
    eprintln!("loaded in {:.1} s: {}", t0.elapsed().as_secs_f64(), b.memory_plan());
    let mut bench = Bench { b, next_page: 0, hash: 0xcbf2_9ce4_8422_2325 };
    let mut seqs: Vec<Seq> = (0..max_seqs as u32).map(|i| bench.open(i)).collect();

    // prompt chunks of 256 rows, one sequence per pass
    let mut prompt_s = 0.0;
    for (i, s) in seqs.iter_mut().enumerate() {
        let p = toks(depth, i as u32);
        for ch in p.chunks(256) {
            prompt_s += bench.pass(&mut [(&mut *s, ch.to_vec())]);
        }
    }
    let n_prompt = depth * max_seqs;
    println!("prompt: {n_prompt} tokens in chunks of 256: {:.1} ms, {:.0} tok/s", prompt_s * 1e3, n_prompt as f64 / prompt_s);

    for &r in &rows {
        let reps = 20;
        let mut total = 0.0;
        for k in 0..reps + 2 {
            let mut work: Vec<(&mut Seq, Vec<u32>)> = seqs.iter_mut().take(r).enumerate().map(|(i, s)| (s, vec![1000 + (k * 31 + i) as u32])).collect();
            let dt = bench.pass(&mut work);
            if k >= 2 {
                total += dt;
            }
        }
        let ms = total / reps as f64 * 1e3;
        println!("decode: {r} rows per pass at depth ~{depth}: {ms:.2} ms per pass, {:.1} tok/s summed", r as f64 * 1e3 / ms);
        let nv = bench.b.backend();
        println!("  logits hash so far {:016x}, launches {}, replay {:?}", bench.hash, nv.launch_count(), nv.replay_stats());
    }

    for &r in &rows {
        bench.b.set_profiling(true);
        let mut work: Vec<(&mut Seq, Vec<u32>)> = seqs.iter_mut().take(r).map(|s| (s, vec![1234])).collect();
        let wall = bench.pass(&mut work);
        let mut prof = bench.b.profile();
        bench.b.set_profiling(false);
        prof.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f64 = prof.iter().map(|p| p.1).sum();
        println!("profile of one {r}-row decode pass (sync after every op): {:.2} ms in ops, {:.2} ms wall, {} launches", sum * 1e3, wall * 1e3, prof.iter().map(|p| p.2).sum::<usize>());
        for (name, s, n) in prof {
            println!("  {name:28} {:8.3} ms  {n:4} calls  {:6.1} us/call", s * 1e3, s * 1e6 / n as f64);
        }
    }
}
