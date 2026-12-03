//! Evaluate token ids with the CPU reference and print the top-k logprobs.
//!
//! ```text
//! cargo run --release -p decodrs-model --example cpu_eval -- MODEL.gguf \
//!     [--numerics exact|ggml-cpu] [--top 20] [--stepwise] [--trace] 1 2 3 ...
//! ```
//!
//! Token ids may be separated by spaces and/or commas. `--stepwise` feeds the
//! tokens one at a time (exercising the KV cache and recurrent state) instead
//! of as one batch. `--trace` prints, per checkpoint, the time since the previous
//! checkpoint and the last token's RMS and first values.
//! The last stdout line is a JSON object for scripts.

use decodrs_model::{CpuModel, Numerics};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: cpu_eval MODEL.gguf [--numerics exact|ggml-cpu] [--top N] [--stepwise] [--trace] TOKENS...");
        std::process::exit(2);
    };
    let mut numerics = Numerics::Exact;
    let mut top = 20usize;
    let mut stepwise = false;
    let mut trace = false;
    let mut tokens: Vec<u32> = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--numerics" => {
                numerics = match args.next().as_deref() {
                    Some("exact") => Numerics::Exact,
                    Some("ggml-cpu") => Numerics::GgmlCpu,
                    other => panic!("bad --numerics {other:?}"),
                }
            }
            "--top" => top = args.next().and_then(|v| v.parse().ok()).expect("--top N"),
            "--stepwise" => stepwise = true,
            "--trace" => trace = true,
            other => {
                for part in other.split(',').filter(|p| !p.is_empty()) {
                    tokens.push(
                        part.trim()
                            .parse()
                            .unwrap_or_else(|_| panic!("bad token id '{part}'")),
                    );
                }
            }
        }
    }
    assert!(!tokens.is_empty(), "no token ids given");

    let t0 = Instant::now();
    let model = CpuModel::load_with(&path, numerics).expect("load model");
    eprintln!("loaded in {:.2}s", t0.elapsed().as_secs_f64());

    let mut state = model.new_state();
    let t0 = Instant::now();
    let logits = if stepwise {
        let mut last = Vec::new();
        for &tok in &tokens {
            last = model.eval(&mut state, &[tok]);
        }
        last
    } else if trace {
        let mut last_t = Instant::now();
        model.eval_traced(&mut state, &tokens, &mut |it| {
            let ms = last_t.elapsed().as_secs_f64() * 1e3;
            last_t = Instant::now();
            let w = it.data.len() / it.n_tokens;
            let last = &it.data[it.data.len() - w..];
            let rms = (last.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / w as f64).sqrt();
            let layer = it.layer.map(|l| l.to_string()).unwrap_or_else(|| "-".into());
            println!(
                "trace {layer:>3} {:<22} +{ms:>8.1}ms width {w:>6} last-token rms {rms:<12.6} head {:?}",
                it.name,
                &last[..4.min(w)]
            );
        })
    } else {
        model.eval(&mut state, &tokens)
    };
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "eval {} tokens ({}) in {:.2}s = {:.2} tok/s",
        tokens.len(),
        if stepwise { "stepwise" } else { "one batch" },
        dt,
        tokens.len() as f64 / dt
    );

    // log-softmax in f64
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max
        + logits
            .iter()
            .map(|&l| (l as f64 - max).exp())
            .sum::<f64>()
            .ln();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(top);
    for &i in &idx {
        println!(
            "{i:>7} logit {:>10.5} logprob {:>10.5}",
            logits[i],
            logits[i] as f64 - lse
        );
    }
    let items: Vec<String> = idx
        .iter()
        .map(|&i| {
            format!(
                "{{\"id\":{i},\"logit\":{},\"logprob\":{}}}",
                logits[i],
                logits[i] as f64 - lse
            )
        })
        .collect();
    println!(
        "{{\"n_tokens\":{},\"seconds\":{dt},\"top\":[{}]}}",
        tokens.len(),
        items.join(",")
    );
}
