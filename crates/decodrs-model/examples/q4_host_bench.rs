//! The host side of the qwen4exp pass, measured alone: the n-gram table
//! rows of a token (16 random 90-byte reads of the mapped 28.8 GB shard)
//! cold and warm, decoded one token at a time and in parallel, and the
//! `token_embd` row.
//!
//! ```text
//! cargo run --release -p decodrs-model --example q4_host_bench -- <first shard> [tokens=2000]
//! ```
//! "Cold" means rows this run has not read yet; how cold they really are
//! depends on the page cache (`fincore` on the second shard says).

use std::time::Instant;

use rayon::prelude::*;

use decodrs_model::qwen4::ple::ngram_rows;
use decodrs_model::qwen4::Qwen4Model;

fn toks(n: usize, seed: u64) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 240_000) as u32
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: q4_host_bench <first shard> [tokens]");
    let n: usize = args.get(2).map_or(2000, |v| v.parse().unwrap());
    // 1: madvise(RANDOM) on the table first (as Qwen4Batch does)
    let random = args.get(3).is_some_and(|v| v == "1");
    let m = Qwen4Model::load(path).unwrap();
    let (hp, w) = (m.hparams(), m.weights());
    let p = hp.ple.as_ref().expect("n-gram block");
    let table = w.ple_table.as_ref().expect("n-gram table");
    let hd = p.head_dim;
    if random {
        table.advise(true);
        println!("table advised MADV_RANDOM");
    }
    let embed = |t: &[u32], i: usize, out: &mut [f32]| {
        let prev: Vec<u32> = t[..i].iter().rev().take(p.ngram_size - 1).copied().collect();
        for (h, &r) in ngram_rows(p, t[i], &prev).iter().enumerate() {
            table.decode_row(r as usize, &mut out[h * hd..(h + 1) * hd]);
        }
    };
    let mut out = vec![0.0f32; n * hp.n_embd];
    let run = |name: &str, t: &[u32], par: bool, out: &mut [f32]| {
        let t0 = Instant::now();
        if par {
            out.par_chunks_mut(hp.n_embd).enumerate().for_each(|(i, o)| embed(t, i, o));
        } else {
            out.chunks_mut(hp.n_embd).enumerate().for_each(|(i, o)| embed(t, i, o));
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / t.len() as f64;
        println!("n-gram rows, {name}: {us:.1} us per token ({} tokens, {} threads)", t.len(), if par { rayon::current_num_threads() } else { 1 });
    };
    // decode: one token at a time, its 16 rows read in parallel
    let c = toks(n, 3 + random as u64 * 10);
    let t0 = Instant::now();
    for i in 0..n {
        let prev: Vec<u32> = c[..i].iter().rev().take(p.ngram_size - 1).copied().collect();
        let ids = ngram_rows(p, c[i], &prev);
        out[..hp.n_embd].par_chunks_mut(hd).zip(&ids).for_each(|(o, &r)| table.decode_row(r as usize, o));
    }
    println!("n-gram rows, cold, one token at a time with its 16 reads in parallel: {:.1} us per token", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    let (a, b) = (toks(n, 1 + random as u64 * 10), toks(n, 2 + random as u64 * 10));
    run("cold, one at a time", &a, false, &mut out);
    run("cold, parallel", &b, true, &mut out);
    run("warm, one at a time", &a, false, &mut out);
    run("warm, parallel", &b, true, &mut out);
    let t0 = Instant::now();
    for (i, o) in out.chunks_mut(hp.n_embd).enumerate() {
        w.token_embd.decode_row(a[i] as usize, o);
    }
    println!("token_embd row: {:.1} us per token", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
}
