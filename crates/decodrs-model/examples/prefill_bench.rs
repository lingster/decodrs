//! End-to-end prompt prefill measurement on the GPU, at several depths.
//!
//! ```text
//! cargo run --release -p decodrs-model --example prefill_bench -- MODEL.gguf \
//!     [--sizes 2066,8210,16400] [--chunk 256] [--reps 2] [--decode 40] \
//!     [--profile-at 0,1792,7936] [--n-ctx N]
//! ```
//!
//! For every size: `reset`, one `eval` of that many tokens (wall time, the
//! logits download included), then `--decode` greedy one-token steps at
//! that depth. `--profile-at D` evaluates `D` tokens unprofiled and then
//! one chunk with every op synchronised and timed.
//!
//! The prompt is this crate's own source text, tokenised and repeated.

use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gguf::GgufFile;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::{GpuModel, GpuOptions};
use decodrs_tok::{Tokenizer, VocabData};

const DOCUMENT: &str = concat!(include_str!("../src/lib.rs"), "\n", include_str!("../src/cpu.rs"));

fn vocab(g: &GgufFile) -> VocabData {
    let strs = |k: &str| g.meta_str_array(k).map(|v| v.to_vec()).unwrap_or_default();
    VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or_default().to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or_default().to_string(),
        tokens: strs("tokenizer.ggml.tokens").into_iter().map(String::into_bytes).collect(),
        token_types: g.meta_i64_array("tokenizer.ggml.token_type").unwrap_or_default().into_iter().map(|t| t as i32).collect(),
        merges: strs("tokenizer.ggml.merges"),
        bos_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
        eos_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
        eot_id: g.meta_u32("tokenizer.ggml.eot_token_id"),
        eom_id: g.meta_u32("tokenizer.ggml.eom_token_id"),
        pad_id: g.meta_u32("tokenizer.ggml.padding_token_id"),
        fim_pad_id: g.meta_u32("tokenizer.ggml.fim_pad_token_id"),
        fim_rep_id: g.meta_u32("tokenizer.ggml.fim_rep_token_id"),
        fim_sep_id: g.meta_u32("tokenizer.ggml.fim_sep_token_id"),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}

fn argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[b] {
            b = i;
        }
    }
    b as u32
}

fn list(s: &str) -> Vec<usize> {
    s.split(',').filter(|p| !p.is_empty()).map(|p| p.trim().parse().expect("number list")).collect()
}

fn main() {
    let mut it = std::env::args().skip(1);
    let mut path = String::new();
    let (mut sizes, mut profile_at) = (vec![2066usize, 8210, 16400], Vec::new());
    let (mut chunk, mut reps, mut decode, mut n_ctx) = (0usize, 2usize, 40usize, 0usize);
    while let Some(a) = it.next() {
        let mut num = || it.next().and_then(|s| s.parse::<usize>().ok()).expect("number");
        match a.as_str() {
            "--chunk" => chunk = num(),
            "--reps" => reps = num(),
            "--decode" => decode = num(),
            "--n-ctx" => n_ctx = num(),
            "--sizes" => sizes = list(&it.next().expect("--sizes LIST")),
            "--profile-at" => profile_at = list(&it.next().expect("--profile-at LIST")),
            other if path.is_empty() && !other.starts_with("--") => path = other.to_string(),
            other => panic!("unknown argument '{other}'"),
        }
    }
    if path.is_empty() {
        eprintln!("usage: prefill_bench MODEL.gguf [--sizes A,B,..] [--chunk N] [--reps N] [--decode N] [--profile-at D,..] [--n-ctx N]");
        std::process::exit(2);
    }
    let g = GgufFile::open(std::path::Path::new(&path)).expect("open GGUF");
    let tok = Tokenizer::new(vocab(&g)).expect("tokenizer");
    drop(g);
    let mut opts = GpuOptions::new(0);
    if chunk != 0 {
        opts.chunk = chunk;
    }
    let chunk = opts.chunk;
    let need = sizes.iter().copied().max().unwrap_or(0).max(profile_at.iter().map(|d| d + chunk).max().unwrap_or(0)) + decode + 16;
    opts.n_ctx = if n_ctx != 0 { n_ctx } else { need };
    let doc = tok.encode(DOCUMENT, false);
    let mut ids = tok.encode("<|im_start|>user\n", true);
    while ids.len() < opts.n_ctx {
        ids.extend_from_slice(&doc);
    }
    let mut m = GpuModel::load_with(&path, NvBackend::new().expect("nv"), opts.clone()).unwrap_or_else(|e| panic!("load: {e}"));
    let (free, total) = decodrs_gpu::Backend::mem_info(m.backend()).unwrap();
    println!("loaded: n_ctx {}, chunk {}, device {} MiB free of {} MiB", opts.n_ctx, chunk, free >> 20, total >> 20);
    m.eval(&ids[..chunk.min(64)]).expect("eval");
    m.eval(&[0]).expect("eval");

    for &depth in &profile_at {
        m.reset();
        if depth > 0 {
            m.eval(&ids[..depth]).expect("eval");
        }
        m.set_profiling(true);
        m.eval(&ids[depth..depth + chunk]).expect("eval");
        let prof = m.profile().cloned().unwrap();
        m.set_profiling(false);
        println!("\n== per-op profile, one pass of {chunk} tokens at depth {depth} (each op synchronised)");
        println!("{:<24} {:>6} {:>10} {:>9} {:>7}", "op", "calls", "us/call", "ms/pass", "share");
        let total = prof.total();
        let mut ops = prof.ops.clone();
        ops.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (name, calls, secs) in &ops {
            println!("{:<24} {:>6} {:>10.1} {:>9.2} {:>6.1}%", name, calls, secs / *calls as f64 * 1e6, secs * 1e3, secs / total * 100.0);
        }
        println!("{:<24} {:>6} {:>10} {:>9.2}  = {:.0} tok/s", "total", "", "", total * 1e3, chunk as f64 / total);
    }

    println!();
    for &n in &sizes {
        let mut best = 0f64;
        let mut all = Vec::new();
        let mut logits = Vec::new();
        for _ in 0..reps.max(1) {
            m.reset();
            let t0 = Instant::now();
            logits = m.eval(&ids[..n]).expect("eval");
            let tps = n as f64 / t0.elapsed().as_secs_f64();
            best = best.max(tps);
            all.push(format!("{tps:.0}"));
        }
        let mut dec = String::new();
        if decode > 0 {
            let t0 = Instant::now();
            for _ in 0..decode {
                let id = argmax(&logits);
                logits = m.eval(&[id]).expect("eval");
            }
            dec = format!("; decode at that depth {:.1} tok/s", decode as f64 / t0.elapsed().as_secs_f64());
        }
        println!("prefill {n:>6} tokens: {best:.0} tok/s (runs: {}){dec}", all.join(", "));
    }
}
