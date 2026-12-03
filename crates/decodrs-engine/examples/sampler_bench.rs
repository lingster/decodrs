//! `cargo run --release -p decodrs-engine --example sampler_bench`
//! Time per `Sampler::sample` call on a 248,320-entry logit vector.

use decodrs_engine::sampler::{Rng, Sampler, SamplingParams};

fn main() {
    let n = 248_320;
    let mut r = Rng::new(1);
    // Roughly LLM-shaped: a noisy bulk around 0 and a handful of strong tokens.
    let mut logits: Vec<f32> = (0..n)
        .map(|_| ((r.next_f64() + r.next_f64() + r.next_f64() - 1.5) * 4.0) as f32)
        .collect();
    for i in 0..30 {
        logits[(i * 7919) % n] = 14.0 - i as f32 * 0.4;
    }
    let cases = [
        (
            "default t=1 k=20 p=.95 minp=.05",
            SamplingParams {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.05,
            },
        ),
        (
            "greedy t=0",
            SamplingParams {
                temperature: 0.0,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.05,
            },
        ),
        (
            "k=0 p=.95 minp=.05",
            SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.05,
            },
        ),
        (
            "k=0 p=.95 minp=0",
            SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.0,
            },
        ),
        (
            "k=0 p=1 minp=0 (pure dist)",
            SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
            },
        ),
    ];
    let mut s = Sampler::new();
    for (name, p) in cases {
        let iters = 2000;
        let mut acc = 0u64;
        // warm-up
        for _ in 0..50 {
            acc += s.sample(&logits, &p, &mut r) as u64;
        }
        let t = std::time::Instant::now();
        for _ in 0..iters {
            acc += s.sample(&logits, &p, &mut r) as u64;
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("{name:34} {us:8.1} us/token   (checksum {acc})");
    }
}
