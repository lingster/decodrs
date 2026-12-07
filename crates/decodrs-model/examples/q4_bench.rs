//! Timing of the qwen4exp pass (`qwen4::batch`): decode passes of 1 and 8
//! rows at a given depth, prompt chunks of 256 rows, launch counts, and a
//! per-op breakdown of one decode pass and one prompt chunk. On the two-card
//! backend (layer split, Flash-Next), or with `DECODRS_Q4_BENCH_ONE_CARD=1`
//! on one card as a server replica runs it (one part, 128-position pages:
//! Qwen4-35B-A3B; the card from `DECODRS_NV_DEVICE` / CUDA_VISIBLE_DEVICES).
//!
//! ```text
//! cargo run --release -p decodrs-model --example q4_bench -- <first shard> [depth=512] [rows=1,8]
//! ```

use std::time::Instant;

use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Q4Entry, Qwen4Batch};

struct Seq {
    id: u32,
    pos: usize,
    pages: Vec<u32>,
}

struct Bench<B: Qwen4Ops> {
    b: Qwen4Batch<B>,
    next_page: u32,
    /// kernel launches so far on the backend
    launches: fn(&mut B) -> u64,
}

impl<B: Qwen4Ops> Bench<B> {
    fn open(&mut self, id: u32) -> Seq {
        self.b.seq_open(id, id, None, 0).unwrap();
        Seq { id, pos: 0, pages: Vec::new() }
    }

    fn pass(&mut self, work: &mut [(&mut Seq, Vec<u32>)]) -> f64 {
        for (s, t) in work.iter_mut() {
            let pr = self.b.layout().page_rows;
            while s.pages.len() * pr < s.pos + t.len() {
                s.pages.push(self.next_page);
                self.next_page += 1;
            }
        }
        let entries: Vec<Q4Entry> = work.iter().map(|(s, t)| Q4Entry { seq: s.id, pos: s.pos, tokens: t, pages: &s.pages, logits: Some(40) }).collect();
        let t0 = Instant::now();
        self.b.eval(&entries).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        for (s, t) in work.iter_mut() {
            s.pos += t.len();
        }
        dt
    }
}

/// Token ids drawn below this (the model's vocabulary, less a margin).
static VOCAB: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed * 7919)) % VOCAB.get().unwrap() + 1).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: q4_bench <gguf> [depth] [rows,..]");
    let depth: usize = args.get(2).map_or(512, |d| d.parse().unwrap());
    let rows: Vec<usize> = args.get(3).map_or("1,8".into(), |r| r.clone()).split(',').map(|x| x.parse().unwrap()).collect();
    let max_seqs = *rows.iter().max().unwrap();
    let one_card = std::env::var("DECODRS_Q4_BENCH_ONE_CARD").is_ok_and(|v| v == "1");
    let (page_rows, split) = if one_card { (128, Some(usize::MAX)) } else { (256, None) };
    let o = Q4BatchOptions { n_ctx: (depth + 512).next_multiple_of(256), page_rows, max_rows: 256, max_seq_rows: 256, max_seqs, split, budget_bytes: std::env::var("DECODRS_Q4_BUDGET_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(0, |m| m << 20), keep_free: 768 << 20, kv_q4: false };
    let t0 = Instant::now();
    let replay = !std::env::var("DECODRS_Q4_REPLAY").is_ok_and(|v| v == "0");
    if one_card {
        let mut be = NvBackend::try_new().expect("NVIDIA backend");
        if replay {
            be.set_pass_replay(true).unwrap();
        }
        let b = Qwen4Batch::load(path, be, &o).unwrap();
        eprintln!("loaded in {:.1} s on one card: {}", t0.elapsed().as_secs_f64(), b.memory_plan());
        run(Bench { b, next_page: 0, launches: |be| be.launch_count() }, depth, &rows, max_seqs);
    } else {
        let mut be = Nv2Backend::try_new().expect("two-device NVIDIA backend");
        if replay {
            be.set_pass_replay(true).unwrap();
        }
        let b = Qwen4Batch::load(path, be, &o).unwrap();
        eprintln!("loaded in {:.1} s: {}", t0.elapsed().as_secs_f64(), b.memory_plan());
        run(Bench { b, next_page: 0, launches: |be| be.launch_count() }, depth, &rows, max_seqs);
    }
}

fn run<B: Qwen4Ops>(mut bench: Bench<B>, depth: usize, rows: &[usize], max_seqs: usize) {
    VOCAB.set((bench.b.hparams().n_vocab as u32).saturating_sub(2).max(1)).unwrap();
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

    for &r in rows {
        let reps = 20;
        let (mut total, mut launches) = (0.0, 0);
        for k in 0..reps + 2 {
            let mut work: Vec<(&mut Seq, Vec<u32>)> = seqs.iter_mut().take(r).enumerate().map(|(i, s)| (s, vec![(1000 + (k * 31 + i) as u32) % VOCAB.get().unwrap()])).collect();
            let l0 = (bench.launches)(bench.b.backend());
            let dt = bench.pass(&mut work);
            if k >= 2 {
                total += dt;
                launches = (bench.launches)(bench.b.backend()) - l0;
            }
        }
        let ms = total / reps as f64 * 1e3;
        println!("decode: {r} rows per pass at depth ~{depth}: {ms:.2} ms per pass, {:.1} tok/s summed, {launches} launches per pass", r as f64 * 1e3 / ms);
    }

    for &r in rows {
        bench.b.set_profiling(true);
        let mut work: Vec<(&mut Seq, Vec<u32>)> = seqs.iter_mut().take(r).map(|s| (s, vec![1234 % VOCAB.get().unwrap()])).collect();
        let wall = bench.pass(&mut work);
        let mut prof = bench.b.profile();
        bench.b.set_profiling(false);
        prof.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f64 = prof.iter().map(|p| p.1).sum();
        println!("profile of one {r}-row decode pass (sync after every op): {:.2} ms in ops, {:.2} ms wall, {} op calls", sum * 1e3, wall * 1e3, prof.iter().map(|p| p.2).sum::<usize>());
        for (name, s, n) in prof {
            println!("  {name:28} {:8.3} ms  {n:4} calls  {:6.1} us/call", s * 1e3, s * 1e6 / n as f64);
        }
    }
    // one 256-row prompt chunk of a new sequence, profiled
    let mut fresh = bench.open(max_seqs as u32 + 1);
    bench.b.set_profiling(true);
    let wall = bench.pass(&mut [(&mut fresh, toks(256, 99))]);
    let mut prof = bench.b.profile();
    bench.b.set_profiling(false);
    prof.sort_by(|a, b| b.1.total_cmp(&a.1));
    let sum: f64 = prof.iter().map(|p| p.1).sum();
    println!("profile of one 256-row prompt chunk (sync after every op): {:.2} ms in ops, {:.2} ms wall, {} op calls", sum * 1e3, wall * 1e3, prof.iter().map(|p| p.2).sum::<usize>());
    for (name, s, n) in prof {
        println!("  {name:28} {:8.3} ms  {n:4} calls  {:6.1} us/call", s * 1e3, s * 1e6 / n as f64);
    }
    // real routing: a 256-row chunk of real text (p3000_prose), distinct
    // experts per block, and one block's (row, slot) ids to a file
    let fx: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/qwen4exp/next_token_top20.json")).unwrap();
    let text: Vec<u32> = fx["cases"]["p3000_prose"]["prompt_ids"].as_array().unwrap().iter().take(256).map(|x| x.as_u64().unwrap() as u32 % VOCAB.get().unwrap()).collect();
    let ids = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(usize, Vec<u32>)>::new()));
    let sink = ids.clone();
    bench.b.set_trace(Some(Box::new(move |il, name, data: &[f32]| {
        if name == "moe_ids" {
            sink.lock().unwrap().push((il, data.iter().map(|x| x.to_bits()).collect()));
        }
    })));
    let mut real = bench.open(max_seqs as u32 + 2);
    bench.pass(&mut [(&mut real, text.clone())]);
    bench.b.set_trace(None);
    let ids = ids.lock().unwrap();
    let mut distinct: Vec<usize> = ids.iter().map(|(_, v)| v.iter().collect::<std::collections::BTreeSet<_>>().len()).collect();
    distinct.sort_unstable();
    if !distinct.is_empty() {
        println!("real routing, {} rows of p3000_prose, distinct experts per block: min {} / median {} / max {} (of {} experts, k = {})", text.len(), distinct[0], distinct[distinct.len() / 2], distinct[distinct.len() - 1], bench.b.hparams().n_expert, bench.b.hparams().n_expert_used);
        let dir = std::env::var("DECODRS_Q4_ROUTING_DIR").unwrap_or_else(|_| "/data/cache/bonsai/q-dev-logs".into());
        let k = bench.b.hparams().n_expert_used;
        let (il, v) = &ids[ids.len() / 2];
        let path = format!("{dir}/routing_p3000_prose_256rows_block{il}.txt");
        let body: String = v.chunks(k).enumerate().map(|(r, e)| format!("{r} {}\n", e.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "))).collect();
        std::fs::write(&path, format!("# row, then the {k} expert ids of its slots 0..{k} (descending router weight); block {il}, 256 rows of p3000_prose\n{body}")).unwrap();
        println!("block {il}'s (row, slot) expert ids written to {path}");
    }
}
