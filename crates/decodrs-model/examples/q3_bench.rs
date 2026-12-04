//! In-process throughput of the `qwen3` pass (`qwen3::batch`) on the NVIDIA
//! backend, the workload of the account in the brief without HTTP or
//! tokenisation: R sequences with a prompt of P tokens each are prefilled
//! (chunks of up to 256 rows, several sequences per pass) and then decode S
//! steps together, one row per sequence per pass, greedy (top-1 on the
//! device). Prints aggregate generated tok/s per R, prefill tok/s, and the
//! time per decode pass split into kernels (profiled, a sync after each
//! op) and the rest.
//!
//! ```text
//! cargo run --release -p decodrs-model --example q3_bench -- <gguf> [rows=1,8,32,64,128,256] [prompt=128] [steps=64] [--profile] [--pool-mib=4096] [--prefill-rows=256] [--shared=0]
//! ```

use std::time::Instant;

use decodrs_api::Logits;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Q3Entry, Qwen3Batch};

struct Seq {
    id: u32,
    pos: usize,
    pages: Vec<u32>,
    next: u32,
}

struct Bench {
    b: Qwen3Batch<NvBackend>,
    next_page: u32,
    free: Vec<u32>,
}

impl Bench {
    fn page(&mut self) -> u32 {
        self.free.pop().unwrap_or_else(|| {
            self.next_page += 1;
            self.next_page - 1
        })
    }

    /// One pass; every entry wants its top-1. Returns seconds.
    fn pass(&mut self, work: &mut [(&mut Seq, &[u32])], decode: bool) -> f64 {
        let pr = self.b.layout().page_rows;
        for (s, t) in work.iter_mut() {
            while s.pages.len() * pr < s.pos + t.len() {
                let p = self.page();
                s.pages.push(p);
            }
        }
        let t0 = Instant::now();
        let entries: Vec<Q3Entry> = work.iter().map(|(s, t)| Q3Entry { seq: s.id, pos: s.pos, tokens: t, pages: &s.pages, logits: Some(1), decode }).collect();
        let out = self.b.eval(&entries).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        for ((s, t), l) in work.iter_mut().zip(out) {
            s.pos += t.len();
            if let Some(Logits::Sparse(c)) = l {
                s.next = c.iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))).unwrap().0;
            }
        }
        dt
    }
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed * 7919)) % 150000 + 1000).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: q3_bench <gguf> [rows,..] [prompt] [steps] [--profile]");
    let pos: Vec<&String> = args[2..].iter().filter(|a| !a.starts_with("--")).collect();
    let rows: Vec<usize> = pos.first().map_or("1,8,32,64,128,256".into(), |r| r.to_string()).split(',').map(|x| x.parse().unwrap()).collect();
    let prompt: usize = pos.get(1).map_or(128, |d| d.parse().unwrap());
    let steps: usize = pos.get(2).map_or(64, |d| d.parse().unwrap());
    let profile = args.iter().any(|a| a == "--profile");
    // the page pool, explicit (the card is shared): 4 GiB by default
    let pool_mib: usize = args.iter().find_map(|a| a.strip_prefix("--pool-mib=")).map_or(4096, |v| v.parse().unwrap());
    // rows per prefill pass
    let pre_rows: usize = args.iter().find_map(|a| a.strip_prefix("--prefill-rows=")).map_or(256, |v| v.parse().unwrap());
    // a prefix every sequence shares (its pages by reference; the partly filled last page copied)
    let shared: usize = args.iter().find_map(|a| a.strip_prefix("--shared=")).map_or(0, |v| v.parse().unwrap());
    let max_r = *rows.iter().max().unwrap();
    let o = Q3BatchOptions { n_ctx: (shared + prompt + steps + 16).next_multiple_of(16), page_rows: 16, max_rows: pre_rows.max(max_r), max_seqs: max_r, budget_bytes: pool_mib << 20, keep_free: 0 };
    let t0 = Instant::now();
    let b = Qwen3Batch::load(path, NvBackend::new().unwrap(), &o).unwrap();
    eprintln!("loaded in {:.1} s: {}", t0.elapsed().as_secs_f64(), b.memory_plan());
    let mut bench = Bench { b, next_page: 0, free: Vec::new() };
    println!("| R | prefill tok/s | decode tok/s (aggregate) | ms per decode pass | ms per pass, kernels (profiled) |");
    println!("|---|---|---|---|---|");
    let mut id = 0u32;
    // the shared prefix, evaluated once
    let mut base = Seq { id: u32::MAX, pos: 0, pages: Vec::new(), next: 0 };
    if shared > 0 {
        bench.b.seq_open(base.id, 0).unwrap();
        let p = toks(shared, 999);
        for ch in p.chunks(pre_rows) {
            bench.pass(&mut [(&mut base, ch)], false);
        }
    }
    let pr = bench.b.layout().page_rows;
    let full = shared / pr;
    for &r in &rows {
        let mut seqs: Vec<Seq> = (0..r)
            .map(|_| {
                id += 1;
                let mut pages = base.pages[..full].to_vec();
                if shared % pr != 0 {
                    let pg = bench.page();
                    bench.b.copy_page(base.pages[full], pg, shared % pr).unwrap();
                    pages.push(pg);
                }
                bench.b.seq_open(id, shared).unwrap();
                Seq { id, pos: shared, pages, next: 0 }
            })
            .collect();
        let prompts: Vec<Vec<u32>> = (0..r).map(|i| toks(prompt, i as u32)).collect();
        // prefill: as many sequences' chunks per pass as fit in 256 rows
        let mut pre = 0.0;
        let mut done = vec![0usize; r];
        loop {
            let mut room = pre_rows;
            let mut work: Vec<(&mut Seq, &[u32])> = Vec::new();
            for ((s, p), d) in seqs.iter_mut().zip(&prompts).zip(done.iter_mut()) {
                if *d < p.len() && room > 0 {
                    let e = (*d + room).min(p.len());
                    room -= e - *d;
                    work.push((s, &p[*d..e]));
                    *d = e;
                }
            }
            if work.is_empty() {
                break;
            }
            // with --profile: the per-op split of the last full prefill pass of R = max
            let last = profile && r == max_r && done.iter().zip(&prompts).all(|(d, p)| *d >= p.len());
            if last {
                bench.b.set_profiling(true);
            }
            pre += bench.pass(&mut work, false);
            if last {
                for (name, s, c, l) in bench.b.profile() {
                    eprintln!("  prefill pass {name:<28} {:>8.3} ms {c:>4} calls {l:>4} launches", s * 1e3);
                }
                bench.b.set_profiling(false);
            }
        }
        // decode
        let mut dec = 0.0;
        let mut tok_hash = 0xcbf29ce484222325u64;
        for k in 0..steps {
            let nexts: Vec<[u32; 1]> = seqs.iter().map(|s| [s.next]).collect();
            let mut work: Vec<(&mut Seq, &[u32])> = seqs.iter_mut().zip(&nexts).map(|(s, n)| (s, &n[..])).collect();
            let dt = bench.pass(&mut work, true);
            // the decoded tokens, hashed: replay on and off must agree
            tok_hash = seqs.iter().fold(tok_hash, |h, s| (h ^ s.next as u64).wrapping_mul(0x100000001b3));
            if k >= 2 {
                dec += dt;
            }
        }
        let n_dec = (steps - 2) as f64;
        let mut kern = String::from("-");
        if profile {
            bench.b.set_profiling(true);
            let nexts: Vec<[u32; 1]> = seqs.iter().map(|s| [s.next]).collect();
            let mut work: Vec<(&mut Seq, &[u32])> = seqs.iter_mut().zip(&nexts).map(|(s, n)| (s, &n[..])).collect();
            bench.pass(&mut work, true);
            let p = bench.b.profile();
            bench.b.set_profiling(false);
            let tot: f64 = p.iter().map(|x| x.1).sum();
            kern = format!("{:.3}", tot * 1e3);
            for (name, s, c, l) in &p {
                eprintln!("  R={r} {name:<28} {:>8.3} ms {c:>4} calls {l:>4} launches", s * 1e3);
            }
        }
        println!("| {r} | {:.0} | {:.0} | {:.3} | {kern} |", (r * prompt) as f64 / pre, r as f64 * n_dec / dec, dec / n_dec * 1e3);
        // DECODRS_PASS_REPLAY=1: the recorder's counts so far
        let nv = bench.b.backend();
        eprintln!("  R={r} tokens {tok_hash:016x} launches {} replay {:?}", nv.launch_count(), nv.replay_stats());
        for s in &seqs {
            bench.b.seq_close(s.id);
            bench.free.extend(&s.pages[full..]);
        }
        let all: Vec<u32> = seqs.iter().flat_map(|s| s.pages[full..].iter().copied()).collect();
        bench.b.release(&all);
    }
}
