//! The multi-sequence `inkling2_loop` pass (`inkling::batch`) on the CPU
//! backend, against the CPU reference `InklingModel`, on a tiny random
//! model with every feature on (`common/inkling.rs`): loop passes, sliding
//! and full slots, more tokens than the window, conv, MoE.
//!
//! * the pass equals the reference (`Numerics::F16Cache`: f32 with the K/V
//!   cache rounded to f16 like the device's) to rounding level. Not bit for
//!   bit: the CPU backend accumulates dots in f64, the reference in 8-lane
//!   f32, and a difference of 1e-7 that straddles an f16 rounding boundary
//!   of a cached key or value becomes 5e-4 of that element. On the tiny
//!   model with full-size weights the network amplifies that chaotically,
//!   so the comparisons use weights scaled by 0.1 (`INK_GAIN`);
//! * a row's result does not depend on the other rows of its pass nor on
//!   how its sequence was cut into passes: bit for bit;
//! * forked sequences (page-aligned and not) equal the same sequences
//!   evaluated alone: bit for bit.

mod common;

use bonsai_gpu::cpu::CpuBackend;
use bonsai_model::inkling::batch::InklingBatch;
use bonsai_model::inkling::{InklingModel, Numerics};
use common::ink_driver::{tiny_options, Driver};
use common::inkling::{tiny_inkling, VOCAB};

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % VOCAB as u64) as u32
        })
        .collect()
}

fn driver(path: &std::path::Path) -> Driver<CpuBackend> {
    Driver::new(InklingBatch::load(path, CpuBackend::new(), &tiny_options()).unwrap())
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap()
}

/// Chunks of a sequence of 60 tokens: prompt pieces, then decode steps.
const CUTS: [usize; 12] = [1, 1, 5, 12, 1, 9, 12, 3, 11, 1, 2, 2];

#[test]
fn batch_equals_reference() {
    let gain: f32 = std::env::var("INK_GAIN").ok().and_then(|g| g.parse().ok()).unwrap_or(0.1);
    let path = common::inkling::tiny_inkling_gain(1, gain);
    let model = InklingModel::load_with(&path, Numerics::F16Cache).unwrap();
    let mut d = driver(&path);
    let toks = tokens(60, 1);
    let mut st = model.new_state();
    let mut s = d.open(0);
    let (mut at, mut worst) = (0, 0.0f32);
    for c in CUTS {
        let chunk = &toks[at..at + c];
        let want = model.eval(&mut st, chunk);
        d.pass(&mut [(&mut s, chunk)]);
        at += c;
        let got = &d.out[&(0, at)];
        let diff = max_diff(got, &want);
        eprintln!("position {at}: max |logit diff| {diff:.2e}, argmax {} / {}", argmax(got), argmax(&want));
        assert_eq!(argmax(got), argmax(&want), "argmax at {at}");
        worst = worst.max(diff);
    }
    assert_eq!(at, 60);
    assert!(worst < 1e-2, "max |logit diff| {worst}");
}

/// Three sequences alone (one per pass, cut one way) and together (mixed
/// passes, cut another way): every logit row recorded in both is identical.
#[test]
fn rows_independent_of_the_pass() {
    let path = tiny_inkling(2);
    let streams: Vec<Vec<u32>> = (0..3).map(|i| tokens(40, 10 + i)).collect();
    let mut alone = driver(&path);
    for (i, t) in streams.iter().enumerate() {
        let mut s = alone.open(i as u32);
        let mut at = 0;
        for c in [12, 12, 4, 1, 1, 10] {
            alone.pass(&mut [(&mut s, &t[at..at + c])]);
            at += c;
        }
    }
    let mut mixed = driver(&path);
    let mut seqs: Vec<_> = (0..3).map(|i| mixed.open(i)).collect();
    let cuts: [[usize; 3]; 6] = [[5, 12, 1], [12, 12, 11], [7, 4, 12], [4, 1, 12], [11, 1, 3], [1, 10, 1]];
    let mut at = [0usize; 3];
    for row in cuts {
        let [a, b, c] = &mut seqs[..] else { unreachable!() };
        let mut work = Vec::new();
        for (j, s) in [a, b, c].into_iter().enumerate() {
            let n = row[j].min(40 - at[j]);
            if n > 0 {
                work.push((s, &streams[j][at[j]..at[j] + n]));
                at[j] += n;
            }
        }
        mixed.pass(&mut work);
    }
    assert_eq!(at, [40, 40, 40]);
    let common: Vec<_> = mixed.out.keys().filter(|k| alone.out.contains_key(k)).collect();
    eprintln!("{} logit rows recorded in both runs", common.len());
    assert!(common.len() >= 6);
    for k in common {
        assert_eq!(mixed.out[k], alone.out[k], "sequence {} after position {}", k.0, k.1);
    }
}

/// Forks at a page boundary (24) and inside a page (20) continue exactly as
/// the same token streams evaluated from scratch.
#[test]
fn forks_equal_sequences_alone() {
    let path = tiny_inkling(3);
    let prefix = tokens(24, 30);
    let tails: Vec<Vec<u32>> = (0..2).map(|i| tokens(20, 40 + i)).collect();
    for cut in [24usize, 20] {
        let mut d = driver(&path);
        let mut a = d.open(0);
        d.pass(&mut [(&mut a, &prefix[..12])]);
        d.pass(&mut [(&mut a, &prefix[12..cut])]);
        let ck = d.checkpoint(&a);
        let mut b = d.fork(1, &a, ck);
        let mut c = d.fork(2, &a, ck);
        // the source keeps going too: its writes must not reach the forks
        d.pass(&mut [(&mut a, &tails[1][..9]), (&mut b, &tails[0][..9]), (&mut c, &tails[1][..3])]);
        d.pass(&mut [(&mut c, &tails[1][3..12]), (&mut b, &tails[0][9..20])]);

        let mut solo = driver(&path);
        for (id, tail, n) in [(1u32, &tails[0], 20usize), (2, &tails[1], 12)] {
            let mut s = solo.open(id);
            let all: Vec<u32> = prefix[..cut].iter().chain(&tail[..n]).copied().collect();
            for ch in all.chunks(11) {
                solo.pass(&mut [(&mut s, ch)]);
            }
            let end = cut + n;
            assert_eq!(d.out[&(id, end)], solo.out[&(id, end)], "fork at {cut}: sequence {id} after {end}");
        }
    }
}

/// Layer by layer: intermediate activations against the reference's trace
/// (a debugging aid: prints the relative difference of each; `INK_GAIN`
/// scales the weights).
#[test]
fn trace_layers_against_reference() {
    use std::sync::{Arc, Mutex};
    type Items = Vec<(usize, &'static str, Vec<f32>)>;
    let gain: f32 = std::env::var("INK_GAIN").ok().and_then(|g| g.parse().ok()).unwrap_or(0.1);
    let path = common::inkling::tiny_inkling_gain(1, gain);
    let model = InklingModel::load_with(&path, Numerics::F16Cache).unwrap();
    let toks = tokens(3, 1);
    let mut want: Items = Vec::new();
    let mut st = model.new_state();
    let mut cb = |t: bonsai_model::inkling::TraceItem<'_>| want.push((t.slot.unwrap_or(99), t.name, t.data.to_vec()));
    model.eval_traced(&mut st, &toks, Some(&mut cb));
    let got: Arc<Mutex<Items>> = Arc::default();
    let g2 = got.clone();
    let mut d = driver(&path);
    d.b.set_trace(Some(Box::new(move |slot, name, v: &[f32]| g2.lock().unwrap().push((slot, name, v.to_vec())))));
    let mut s = d.open(0);
    d.pass(&mut [(&mut s, &toks[..])]);
    let got = got.lock().unwrap();
    let mut worst = 0.0f32;
    for (gs, name, g) in got.iter() {
        let Some((_, _, w)) = want.iter().find(|(ws, wn, _)| ws == gs && wn == name) else { continue };
        let scale = w.iter().map(|x| x.abs()).fold(0.0, f32::max);
        let rel = max_diff(g, w) / scale;
        eprintln!("slot {gs:2} {name:24}: max |x| {scale:9.3}, max rel diff {rel:.2e}");
        if *name == "l_out" {
            worst = worst.max(rel);
        }
        if *name == "ffn_moe_topk" {
            assert_eq!(g, w, "slot {gs}: expert selection differs");
        }
    }
    assert!(worst < 5e-3, "worst relative difference {worst}");
}
