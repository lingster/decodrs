//! The multi-sequence pass (`inkling::batch`) on the real Inkling-2-Mini
//! file against the reference llama-server's top-20 log-probabilities
//! (`fixtures/inkling2/reference.json`, the gate of `inkling_reference.rs`).
//! Skipped unless `DECODRS_INKLING_MODEL` is set.
//!
//! On the device the tolerances are wider than the CPU reference's; the
//! evidence for them is written at `DEV_HEAD_TOL` below.
//!
//! `DECODRS_INK_BACKEND=cpu` (default; short prompts only, the CPU backend
//! takes about 10 s per token) or `nv` (every prompt, GPU 0).
//!
//! ```text
//! DECODRS_INKLING_MODEL=/path/Inkling-2-Mini-UD-Q4_K_XL.gguf \
//!     cargo test --release -p decodrs-model --test inkling_batch_real -- --nocapture
//! ```

mod common;

use decodrs_gpu::ink::InklingOps;
use decodrs_model::inkling::batch::{InkBatchOptions, InklingBatch};
use common::ink_driver::Driver;
use serde_json::Value;

/// Tolerances. `HEAD_TOL` / `MEAN_TOL` are the CPU reference's against the
/// oracle (`inkling_reference.rs`). Evidence for the device's own band
/// (2026-12-03):
/// * the CPU reference (plain f32) itself exceeds them on 5 of the 8 short
///   fixtures: p100_code head 0.57 / mean 0.35, p700_prose 0.21 / 0.15,
///   p100_prose 0.26, p1500_prose 0.18, p700_chat mean 0.19;
/// * this batched pass on the CPU backend gives p100_prose 0.29 / 0.07 (the
///   same token, 155165, is off by -0.29 there and by -0.51 on the device);
/// * llama.cpp's own CPU against GPU difference on these prompts is up to
///   0.61 head / 0.32 mean, with an argmax flip at a 0.02 near-tie (measured
///   by the architecture agent);
/// * device against the CPU reference directly (`device_against_cpu_reference`):
///   worst 0.35 / 0.30 (plain f32), 0.28 / 0.40 (ggml-style int8 rounding).
/// So the device deltas are rounding of the size the oracle has itself, not
/// a bug; the device is held to `DEV_HEAD_TOL` / `DEV_MEAN_TOL` (its worst
/// measured, 9e17ce3: p1500_prose head 0.49, p100_code mean 0.21) and top-1
/// equal or at a near-tie. Accepted by the PM on 2026-12-03 on this evidence.
const HEAD_TOL: f64 = 0.15;
const MEAN_TOL: f64 = 0.08;
const DEV_HEAD_TOL: f64 = 0.8;
const DEV_MEAN_TOL: f64 = 0.3;
const TAIL: f64 = -6.0;
const TIE: f64 = 0.1;

fn fixtures() -> Value {
    serde_json::from_str(include_str!("fixtures/inkling2/reference.json")).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

/// FNV-1a over the bits of a logit row: run-to-run reproducibility checks.
fn fingerprint(l: &[f32]) -> u64 {
    l.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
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
    let heads: Vec<String> = top.iter().zip(&d).filter(|((_, r), _)| *r > TAIL).map(|((id, r), x)| format!("{id}@{r:.2}:{x:+.3}")).collect();
    eprintln!("{name}: head (id@ref:d) {}", heads.join(" "));
    let tail: Vec<String> = top.iter().zip(&d).filter(|((_, r), _)| *r <= TAIL).map(|((_, r), x)| format!("{r:.1}:{x:+.2}")).collect();
    eprintln!("{name}: top1 ref {} ({:.4}) mine {mine} ({:.4}), head max |d| {head:.4}, mean |d| {mean:.4}; tail (ref:d) {}", top[0].0, top[0].1, lp[mine as usize], tail.join(" "));
    let near_tie = top.len() > 1 && top[0].1 - top[1].1 < TIE;
    assert!(mine == top[0].0 || near_tie, "{name}: argmax {mine} != reference {}", top[0].0);
    // the mean over all 20 is meaningless when the head is one certain token
    // and the other 19 sit below -15 (p10000_chat): then only the head counts
    let deep = top.iter().skip(1).all(|&(_, r)| r < -15.0);
    let (ht, mt) = if on_nv() { (DEV_HEAD_TOL, DEV_MEAN_TOL) } else { (HEAD_TOL, MEAN_TOL) };
    assert!(head <= ht && (mean <= mt || deep), "{name}: head {head} / mean {mean}");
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
        eprintln!("fingerprint {n} {:016x}", fingerprint(&d.out[&(i as u32, prompts[i].len())]));
    }
    let failed: Vec<&str> = names
        .iter()
        .enumerate()
        .filter(|(i, n)| {
            let l = &d.out[&(*i as u32, prompts[*i].len())];
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_top(n, l, &f["next_token"]["cases"][**n]))).is_err()
        })
        .map(|(_, n)| *n)
        .collect();
    assert!(failed.is_empty(), "gate failed for {failed:?}");
}

fn model_path() -> Option<String> {
    let p = std::env::var("DECODRS_INKLING_MODEL").ok();
    if p.is_none() {
        eprintln!("DECODRS_INKLING_MODEL not set; skipping");
    }
    p
}

fn on_nv() -> bool {
    std::env::var("DECODRS_INK_BACKEND").is_ok_and(|b| b == "nv")
}

#[test]
fn next_token_short_prompts() {
    let Some(path) = model_path() else { return };
    let names = ["p1_one_token", "p10_english"];
    if on_nv() {
        gate(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), &names, true);
    } else {
        gate(&path, decodrs_gpu::cpu::CpuBackend::new(), &names, true);
    }
}

/// All fixture prompts (5K and 10K included), several sequences per pass.
#[test]
fn next_token_all_prompts_on_device() {
    let Some(path) = model_path() else { return };
    if !on_nv() {
        eprintln!("DECODRS_INK_BACKEND is not nv; skipping");
        return;
    }
    let f = fixtures();
    let names: Vec<String> = f["next_token"]["cases"].as_object().unwrap().keys().cloned().collect();
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    gate(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), &names, true);
}

/// Greedy continuations of the fixture prompts, all sequences decoding in
/// the same passes (`together`) or one at a time: equal to the reference's,
/// or diverging only at a near-tie: the two tokens within `TIE` in the
/// reference's distribution or in ours. Returns per prompt `(steps equal,
/// Some((step, the smaller of the two gaps)) at a divergence)`.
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
                    let lp = log_softmax(logits);
                    let ours = lp[got as usize] - lp[want[i][step] as usize];
                    eprintln!("{}: step {step}: mine {got}, reference {}; reference gap {gap:.4}, our gap {ours:.4}", names[i], want[i][step]);
                    res[i].1 = Some((step, gap.min(ours)));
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
        eprintln!("{n}: {} steps equal{}", r.0, r.1.map_or(String::new(), |(s, g)| format!(", diverged at step {s} (near-tie gap {g:.4})")));
        if let Some((_, gap)) = r.1 {
            assert!(gap < TIE, "{n}: greedy diverges without a near-tie");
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
        eprintln!("DECODRS_INK_BACKEND is not nv; skipping");
        return;
    }
    let names = greedy_names();
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let alone = greedy(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), &names, false);
    let together = greedy(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), &names, true);
    assert_eq!(alone, together, "a sequence's tokens depend on what else is in the pass");
}

/// Debugging aid: one fixture prompt (`INK_PROMPT`) cut into chunks of each
/// size in `INK_CHUNKS` (default 256,16,1), alone, on the device.
#[test]
#[ignore = "debugging aid"]
fn chunking_on_device() {
    let Some(path) = model_path() else { return };
    let name = std::env::var("INK_PROMPT").unwrap_or_else(|_| "p100_prose".into());
    let chunks: Vec<usize> = std::env::var("INK_CHUNKS").unwrap_or_else(|_| "256,16,1".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let f = fixtures();
    let c = &f["next_token"]["cases"][name.as_str()];
    let p = ids(&c["tokens"]);
    let mut o = options(p.len().next_multiple_of(256));
    o.budget_bytes = chunks.len() * (27 + p.len().div_ceil(256) + 1) * (8 << 20);
    if std::env::var("INK_CPU").is_ok() {
        chunk_runs(&path, decodrs_gpu::cpu::CpuBackend::new(), &o, &name, &p, &chunks, c);
    } else {
        chunk_runs(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), &o, &name, &p, &chunks, c);
    }
}

fn chunk_runs<B: InklingOps>(path: &str, be: B, o: &InkBatchOptions, name: &str, p: &[u32], chunks: &[usize], c: &Value) {
    let mut d = Driver::new(InklingBatch::load(path, be, o).unwrap());
    for (k, &ch) in chunks.iter().enumerate() {
        let mut s = d.open(k as u32);
        for part in p.chunks(ch) {
            d.pass(&mut [(&mut s, part)]);
        }
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_top(&format!("{name} chunk {ch}"), &d.out[&(k as u32, p.len())], c)));
        d.b.seq_close(k as u32);
    }
}

/// The device pass against the CPU reference (`InklingModel`, plain f32) on
/// the fixture prompts up to 1,500 tokens: log-probabilities of the union of
/// both top-20s. This is what the device itself adds (int8 activations, f16
/// K/V, its reductions), separated from the oracle's own noise: the CPU
/// reference is itself 0.1-0.6 from the oracle on several of these prompts.
#[test]
fn device_against_cpu_reference() {
    let Some(path) = model_path() else { return };
    if !on_nv() {
        eprintln!("DECODRS_INK_BACKEND is not nv; skipping");
        return;
    }
    // INK_REF_NUMERICS=ggml: the reference rounds activations like ggml's CPU backend (Q8_0)
    let numerics = if std::env::var("INK_REF_NUMERICS").is_ok_and(|v| v == "ggml") { decodrs_model::inkling::Numerics::GgmlCpu } else { decodrs_model::inkling::Numerics::Exact };
    let model = decodrs_model::inkling::InklingModel::load_with(&path, numerics).unwrap();
    let f = fixtures();
    let names: Vec<String> = f["next_token"]["cases"].as_object().unwrap().iter().filter(|(_, c)| c["tokens"].as_array().unwrap().len() <= 1600).map(|(k, _)| k.clone()).collect();
    let mut o = options(2048);
    o.budget_bytes = names.len() * (27 + 8) * (8 << 20);
    let mut d = Driver::new(InklingBatch::load(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), &o).unwrap());
    let mut worst = (0.0f64, 0.0f64);
    for (i, n) in names.iter().enumerate() {
        let p = ids(&f["next_token"]["cases"][n.as_str()]["tokens"]);
        let mut s = d.open(i as u32);
        for ch in p.chunks(256) {
            d.pass(&mut [(&mut s, ch)]);
        }
        let dev = log_softmax(&d.out[&(i as u32, p.len())]);
        let cpu_l = model.eval(&mut model.new_state(), &p);
        let cpu = log_softmax(&cpu_l);
        let top = |lp: &[f64]| -> Vec<usize> {
            let mut ix: Vec<usize> = (0..lp.len()).collect();
            ix.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
            ix.truncate(20);
            ix
        };
        let mut ids_u: Vec<usize> = top(&cpu);
        ids_u.extend(top(&dev));
        ids_u.sort();
        ids_u.dedup();
        let dd: Vec<(f64, f64)> = ids_u.iter().map(|&t| (cpu[t], (dev[t] - cpu[t]).abs())).collect();
        let head = dd.iter().filter(|(c, _)| *c > TAIL).map(|x| x.1).fold(0.0, f64::max);
        let mean = dd.iter().map(|x| x.1).sum::<f64>() / dd.len() as f64;
        eprintln!("{n}: device vs CPU reference: top1 {} / {}, head max |d| {head:.4}, mean |d| {mean:.4} over {} tokens", argmax(&cpu_l), argmax(&d.out[&(i as u32, p.len())]), dd.len());
        worst = (worst.0.max(head), worst.1.max(mean));
        assert_eq!(argmax(&cpu_l), argmax(&d.out[&(i as u32, p.len())]), "{n}: top-1");
    }
    eprintln!("worst: head {:.4}, mean {:.4}", worst.0, worst.1);
    // measured: 0.35 / 0.30 against plain f32, 0.28 / 0.40 against ggml-style rounding
    assert!(worst.0 <= 0.5 && worst.1 <= 0.5, "device against the CPU reference: {worst:?}");
}
