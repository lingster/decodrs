//! Evaluate token ids with the Inkling-2 CPU reference and print the top-k
//! next-token log-probabilities and timings.
//!
//! `cargo run --release -p decodrs-model --example inkling_eval -- MODEL.gguf ID [ID ...] [--greedy N] [--ggml-cpu]`
//!
//! `--ggml-cpu` rounds like ggml's CPU backend ([`Numerics::GgmlCpu`]).

use std::time::Instant;

use decodrs_model::inkling::{InklingModel, Numerics};

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    l.iter().map(|&x| x as f64 - lse).collect()
}

fn top(l: &[f32], k: usize) -> Vec<(usize, f64)> {
    let lp = log_softmax(l);
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
    idx.into_iter().take(k).map(|i| (i, lp[i])).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let mut greedy = 0usize;
    let mut numerics = Numerics::Exact;
    let mut ids = Vec::new();
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        if a == "--ggml-cpu" {
            numerics = Numerics::GgmlCpu;
        } else if a == "--greedy" {
            greedy = it.next().expect("--greedy N").parse().unwrap();
        } else {
            ids.push(a.parse::<u32>().expect("token id"));
        }
    }
    let t0 = Instant::now();
    let model = InklingModel::load_with(path, numerics).expect("load");
    eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let mut st = model.new_state();
    let t0 = Instant::now();
    let mut logits = model.eval(&mut st, &ids);
    eprintln!("{} tokens in {:.2} s", ids.len(), t0.elapsed().as_secs_f64());
    for (i, lp) in top(&logits, 20) {
        println!("{i:>7} {lp:.5}");
    }
    let mut out = Vec::new();
    for _ in 0..greedy {
        let next = top(&logits, 1)[0].0 as u32;
        out.push(next);
        let t0 = Instant::now();
        logits = model.eval(&mut st, &[next]);
        eprintln!("token {next} next in {:.2} s", t0.elapsed().as_secs_f64());
    }
    if greedy > 0 {
        println!("greedy: {out:?}");
    }
    eprintln!("state {:.1} MB", st.bytes() as f64 / 1e6);
}
