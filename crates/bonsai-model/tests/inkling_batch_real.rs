//! The multi-sequence pass (`inkling::batch`) on the real Inkling-2-Mini
//! file against the reference llama-server's top-20 log-probabilities
//! (`fixtures/inkling2/reference.json`, the gate of `inkling_reference.rs`).
//! Skipped unless `BONSAI_INKLING_MODEL` is set.
//!
//! `BONSAI_INK_BACKEND=cpu` (default; short prompts only, the CPU backend
//! takes about 10 s per token) or `nv` (every prompt, GPU 0).
//!
//! ```text
//! BONSAI_INKLING_MODEL=/path/Inkling-2-Mini-UD-Q4_K_XL.gguf \
//!     cargo test --release -p bonsai-model --test inkling_batch_real -- --nocapture
//! ```

mod common;

use bonsai_gpu::ink::InklingOps;
use bonsai_model::inkling::batch::{InkBatchOptions, InklingBatch};
use common::ink_driver::Driver;
use serde_json::Value;

const HEAD_TOL: f64 = 0.15;
const MEAN_TOL: f64 = 0.08;
const TAIL: f64 = -6.0;
const TIE: f64 = 0.1;

fn fixtures() -> Value {
    serde_json::from_str(include_str!("fixtures/inkling2/reference.json")).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    l.iter().map(|&x| x as f64 - lse).collect()
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap() as u32
}

/// `(head max |d|, mean |d|)` against the reference top-20; asserts the gate.
fn check_top(name: &str, logits: &[f32], c: &Value) -> (f64, f64) {
    let top: Vec<(u32, f64)> = c["top"].as_array().unwrap().iter().map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap())).collect();
    let lp = log_softmax(logits);
    let d: Vec<f64> = top.iter().map(|&(id, r)| lp[id as usize] - r).collect();
    let head = top.iter().zip(&d).filter(|((_, r), _)| *r > TAIL).map(|(_, x)| x.abs()).fold(0.0, f64::max);
    let mean = d.iter().map(|x| x.abs()).sum::<f64>() / d.len() as f64;
    let mine = argmax(logits);
    eprintln!("{name}: top1 ref {} ({:.4}) mine {mine} ({:.4}), head max |d| {head:.4}, mean |d| {mean:.4}", top[0].0, top[0].1, lp[mine as usize]);
    let near_tie = top.len() > 1 && top[0].1 - top[1].1 < TIE;
    assert!(mine == top[0].0 || near_tie, "{name}: argmax {mine} != reference {}", top[0].0);
    assert!(head <= HEAD_TOL && mean <= MEAN_TOL, "{name}: head {head} / mean {mean}");
    (head, mean)
}

fn options(n_ctx: usize) -> InkBatchOptions {
    InkBatchOptions { n_ctx, page_rows: 256, max_rows: 256, max_seq_rows: 256, max_seqs: 8, budget_bytes: 0, keep_free: 0 }
}

/// Evaluate each named prompt as its own sequence, `together` in shared
/// passes or one after the other, and check the gate.
fn gate<B: InklingOps>(path: &str, be: B, names: &[&str], together: bool) {
    let f = fixtures();
    let prompts: Vec<Vec<u32>> = names.iter().map(|n| ids(&f["next_token"]["cases"][*n]["tokens"])).collect();
    let longest = prompts.iter().map(|p| p.len()).max().unwrap();
    let mut o = options(longest.next_multiple_of(256));
    let pages: usize = prompts.iter().map(|p| p.len().div_ceil(256)).sum();
    o.budget_bytes = (names.len() * 26 + pages + 1) * (8 << 20);
    let mut d = Driver::new(InklingBatch::load(path, be, &o).unwrap());
    let mut seqs: Vec<_> = (0..names.len()).map(|i| d.open(i as u32)).collect();
    let t0 = std::time::Instant::now();
    let mut at = vec![0usize; names.len()];
    loop {
        let mut work = Vec::new();
        let mut budget = 256;
        for (i, s) in seqs.iter_mut().enumerate() {
            let n = (prompts[i].len() - at[i]).min(budget).min(256);
            if n > 0 && (together || work.is_empty()) {
                work.push((s, &prompts[i][at[i]..at[i] + n]));
                at[i] += n;
                budget -= n;
            }
        }
        if work.is_empty() {
            break;
        }
        d.pass(&mut work);
    }
    eprintln!("{} prompts, {} tokens in {:.1} s", names.len(), prompts.iter().map(|p| p.len()).sum::<usize>(), t0.elapsed().as_secs_f64());
    for (i, n) in names.iter().enumerate() {
        check_top(n, &d.out[&(i as u32, prompts[i].len())], &f["next_token"]["cases"][*n]);
    }
}

fn model_path() -> Option<String> {
    let p = std::env::var("BONSAI_INKLING_MODEL").ok();
    if p.is_none() {
        eprintln!("BONSAI_INKLING_MODEL not set; skipping");
    }
    p
}

fn on_nv() -> bool {
    std::env::var("BONSAI_INK_BACKEND").is_ok_and(|b| b == "nv")
}

#[test]
fn next_token_short_prompts() {
    let Some(path) = model_path() else { return };
    let names = ["p1_one_token", "p10_english"];
    if on_nv() {
        gate(&path, bonsai_gpu::nv::NvBackend::new().unwrap(), &names, true);
    } else {
        gate(&path, bonsai_gpu::cpu::CpuBackend::new(), &names, true);
    }
}

/// All fixture prompts (5K and 10K included), several sequences per pass.
#[test]
fn next_token_all_prompts_on_device() {
    let Some(path) = model_path() else { return };
    if !on_nv() {
        eprintln!("BONSAI_INK_BACKEND is not nv; skipping");
        return;
    }
    let f = fixtures();
    let names: Vec<String> = f["next_token"]["cases"].as_object().unwrap().keys().cloned().collect();
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    gate(&path, bonsai_gpu::nv::NvBackend::new().unwrap(), &names, true);
}

/// Greedy continuations of the fixture prompts, all sequences decoding in
/// the same passes (`together`) or one at a time: equal to the reference's,
/// or diverging only where the reference's top-2 gap was below `TIE`.
/// Returns per prompt `(steps equal, Some((step, reference gap)) at a divergence)`.
fn greedy<B: InklingOps>(path: &str, be: B, names: &[&str], together: bool) -> Vec<(usize, Option<(usize, f64)>)> {
    let f = fixtures();
    let cases: Vec<&Value> = names.iter().map(|n| &f["greedy"]["cases"][*n]).collect();
    let prompts: Vec<Vec<u32>> = cases.iter().map(|c| ids(&c["tokens"])).collect();
    let want: Vec<Vec<u32>> = cases.iter().map(|c| ids(&c["gen"])).collect();
    let n_ctx = prompts.iter().zip(&want).map(|(p, w)| p.len() + w.len()).max().unwrap().next_multiple_of(256);
    let mut o = options(n_ctx);
    o.budget_bytes = names.len() * (27 + n_ctx / 256) * (8 << 20);
    let mut d = Driver::new(InklingBatch::load(path, be, &o).unwrap());
    let mut seqs: Vec<_> = (0..names.len()).map(|i| d.open(i as u32)).collect();
    let mut res = vec![(0usize, None); names.len()];
    let mut done = vec![false; names.len()];
    let order: Vec<Vec<usize>> = if together { vec![(0..names.len()).collect()] } else { (0..names.len()).map(|i| vec![i]).collect() };
    let t0 = std::time::Instant::now();
    for group in order {
        for &i in &group {
            for ch in prompts[i].chunks(256) {
                d.pass(&mut [(&mut seqs[i], ch)]);
            }
        }
        loop {
            let mut next = Vec::new();
            for &i in &group {
                if done[i] {
                    continue;
                }
                let step = res[i].0;
                let logits = &d.out[&(i as u32, seqs[i].pos)];
                let got = argmax(logits);
                if got != want[i][step] {
                    let r = cases[i]["top2"][step].as_array().unwrap();
                    let gap = r[0][1].as_f64().unwrap() - r[1][1].as_f64().unwrap();
                    eprintln!("{}: step {step}: mine {got}, reference {} (reference top-2 {r:?}, gap {gap:.4})", names[i], want[i][step]);
                    res[i].1 = Some((step, gap));
                    done[i] = true;
                    continue;
                }
                res[i].0 += 1;
                if res[i].0 == want[i].len() {
                    done[i] = true;
                    continue;
                }
                next.push((i, [got]));
            }
            if next.is_empty() {
                break;
            }
            let toks: std::collections::HashMap<usize, [u32; 1]> = next.into_iter().collect();
            let mut work: Vec<_> = seqs.iter_mut().enumerate().filter_map(|(i, s)| toks.get(&i).map(|t| (s, &t[..]))).collect();
            d.pass(&mut work);
        }
    }
    eprintln!("greedy, {} prompts ({}): {:.1} s", names.len(), if together { "together" } else { "one at a time" }, t0.elapsed().as_secs_f64());
    for (n, r) in names.iter().zip(&res) {
        eprintln!("{n}: {} steps equal{}", r.0, r.1.map_or(String::new(), |(s, g)| format!(", diverged at step {s} (reference gap {g:.4})")));
        if let Some((_, gap)) = r.1 {
            assert!(gap < TIE, "{n}: greedy diverges without a near-tie in the reference");
        }
    }
    res
}

fn greedy_names() -> Vec<String> {
    fixtures()["greedy"]["cases"].as_object().unwrap().keys().cloned().collect()
}

/// Greedy 300-token continuations on the device: one sequence at a time,
/// then all of them in the same passes.
#[test]
fn greedy_on_device() {
    let Some(path) = model_path() else { return };
    if !on_nv() {
        eprintln!("BONSAI_INK_BACKEND is not nv; skipping");
        return;
    }
    let names = greedy_names();
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let alone = greedy(&path, bonsai_gpu::nv::NvBackend::new().unwrap(), &names, false);
    let together = greedy(&path, bonsai_gpu::nv::NvBackend::new().unwrap(), &names, true);
    assert_eq!(alone, together, "a sequence's tokens depend on what else is in the pass");
}
