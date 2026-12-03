//! Multi-sequence serving passes on the real model: prefill speed of one
//! sequence, then decode with R sequences forked from a shared prefix.
//!
//! ```text
//! cargo run --release -p decodrs-model --example batch_bench -- MODEL.gguf [--prefix 15000] [--rs 1,2,4,6,8,16] [--steps 40] [--k 40] [--profile] [--shared]
//! ```

use std::time::Instant;

use decodrs_gpu::nv::NvBackend;
use decodrs_model::{BatchEntry, BatchOptions, GpuModel, GpuOptions};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let path = args.first().filter(|a| !a.starts_with("--")).cloned().expect("usage: batch_bench MODEL.gguf [--prefix N] [--rs ..] [--steps N] [--k K] [--profile]");
    let prefix: usize = val("--prefix").and_then(|s| s.parse().ok()).unwrap_or(15000);
    let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,2,4,6,8,16".into()).split(',').map(|s| s.parse().expect("row count")).collect();
    let steps: usize = val("--steps").and_then(|s| s.parse().ok()).unwrap_or(40);
    let k: usize = val("--k").and_then(|s| s.parse().ok()).unwrap_or(40);
    let profile = args.iter().any(|a| a == "--profile");
    let shared = args.iter().any(|a| a == "--shared");
    let r_max = *rs.iter().max().unwrap();
    const PR: usize = 256;
    let n_ctx = (prefix + 2 * PR + steps * (rs.len() + 2)).next_multiple_of(PR);

    let mut m = GpuModel::load_with(&path, NvBackend::new().expect("NVIDIA backend"), GpuOptions { mtp: false, rope_ctx: n_ctx, ..GpuOptions::new(16) }).expect("load model");
    let pages_per_seq = n_ctx / PR;
    let probe = m.batch_new(BatchOptions { n_ctx, page_rows: PR, max_rows: 256, max_seqs: r_max + 1, budget_bytes: 1 << 30, shared_attention: false }).unwrap();
    let lay = probe.layout();
    m.batch_free(probe);
    let budget = (r_max + 2) * lay.state_bytes + (pages_per_seq + (r_max + 1) * (2 + steps * (rs.len() + 2) / PR)) * lay.page_bytes;
    let mut b = m.batch_new(BatchOptions { n_ctx, page_rows: PR, max_rows: 256, max_seqs: r_max + 1, budget_bytes: budget, shared_attention: shared }).expect("batch");
    println!("page {} MiB ({} positions), state slot {} MiB, pool {} MiB", lay.page_bytes >> 20, PR, lay.state_bytes >> 20, b.layout().budget_bytes >> 20);

    let tok = |i: usize| 1000 + ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 40) as u32 % 50000;
    // ---- prefill: sequence 0, 256 rows per pass
    let base: Vec<u32> = (0..prefix).map(tok).collect();
    let base_pages: Vec<u32> = (0..prefix.div_ceil(PR) as u32).collect();
    m.batch_seq_open(&mut b, 0, 0, None, 0).unwrap();
    let t = Instant::now();
    let mut pos = 0;
    for c in base.chunks(256) {
        m.batch_eval(&mut b, &[BatchEntry { seq: 0, pos, tokens: c, pages: &base_pages, decode: false, logits: None }]).unwrap();
        pos += c.len();
    }
    let dt = t.elapsed().as_secs_f64();
    println!("prefill: {prefix} tokens in {dt:.2} s = {:.0} tok/s (256 rows per pass)", prefix as f64 / dt);

    // ---- decode: R sequences forked from the prefix
    println!("\n  R    ms/pass   sum tok/s   per stream   (context {prefix}, top-{k} read back{})", if shared { ", shared attention" } else { "" });
    let mut next_page = 10_000u32;
    for (round, r) in rs.iter().enumerate() {
        let mut seqs: Vec<(u32, Vec<u32>, usize)> = Vec::new();
        for i in 0..*r {
            let (seq, slot) = (100 * (round as u32 + 1) + i as u32, 1000 * (round as u32 + 1) + i as u32);
            m.batch_save_state(&mut b, 0, slot).unwrap();
            m.batch_seq_open(&mut b, seq, slot, Some(slot), prefix).unwrap();
            let mut pages = base_pages.clone();
            if prefix % PR != 0 {
                m.batch_copy_page(&mut b, *pages.last().unwrap(), next_page).unwrap();
                *pages.last_mut().unwrap() = next_page;
                next_page += 1;
            }
            seqs.push((seq, pages, prefix));
        }
        let run = |m: &mut GpuModel<NvBackend>, b: &mut decodrs_model::Batch, seqs: &mut Vec<(u32, Vec<u32>, usize)>, n: usize, np: &mut u32| {
            for s in 0..n {
                let toks: Vec<[u32; 1]> = seqs.iter().enumerate().map(|(i, _)| [tok(7 * s + 13 * i + 5)]).collect();
                for q in seqs.iter_mut() {
                    if (q.2 + 1).div_ceil(PR) > q.1.len() {
                        q.1.push(*np);
                        *np += 1;
                    }
                }
                let es: Vec<BatchEntry> = seqs.iter().zip(&toks).map(|(q, t)| BatchEntry { seq: q.0, pos: q.2, tokens: t, pages: &q.1, decode: true, logits: Some(k) }).collect();
                m.batch_eval(b, &es).unwrap();
                seqs.iter_mut().for_each(|q| q.2 += 1);
            }
        };
        run(&mut m, &mut b, &mut seqs, 4, &mut next_page);
        let t = Instant::now();
        run(&mut m, &mut b, &mut seqs, steps, &mut next_page);
        let ms = t.elapsed().as_secs_f64() * 1e3 / steps as f64;
        println!("{r:>3}  {ms:>9.2}  {:>10.1}  {:>10.1}", *r as f64 * 1e3 / ms, 1e3 / ms);
        if profile {
            b.set_profiling(true);
            run(&mut m, &mut b, &mut seqs, 8, &mut next_page);
            let p = b.profile();
            let total: f64 = p.iter().map(|x| x.1).sum();
            let line: Vec<String> = p.iter().map(|(n, s)| format!("{n} {:.2}", s * 1e3 / 8.0)).collect();
            println!("       ms per pass with a sync after every op ({:.2} total): {}", total * 1e3 / 8.0, line.join(", "));
            b.set_profiling(false);
        }
        for (seq, pages, _) in &seqs {
            m.batch_seq_close(&mut b, *seq);
            let own: Vec<u32> = pages.iter().copied().filter(|p| *p >= 10_000).collect();
            m.batch_release(&mut b, &own, &[]);
        }
        let slots: Vec<u32> = (0..*r as u32).map(|i| 1000 * (round as u32 + 1) + i).collect();
        m.batch_release(&mut b, &[], &slots);
    }
    m.batch_free(b);
}
