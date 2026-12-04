//! The multi-sequence `qwen4exp` pass (`qwen4::batch`) against the CPU
//! reference `Qwen4Model`, on a tiny random model with every feature on
//! (`common/qwen4_tiny.rs`): hyper-connections, GDN, attention with an
//! indexer whose budget is exceeded from position 19, the n-gram block
//! (with EOS cuts), MoE with stacked and split gate/up pairs.
//!
//! * the pass equals the reference (f16 K/V and indexer cache, as the
//!   device's) to rounding level: the CPU backend accumulates dots in f64,
//!   the reference in 8-lane f32;
//! * a row's result does not depend on the other rows of its pass nor on
//!   how its sequence was cut into passes: bit for bit;
//! * forked sequences (page-aligned and not) equal the same sequences
//!   evaluated alone: bit for bit.
//!
//! `DECODRS_Q4_BACKEND=nv` runs on the NVIDIA backend (GPU 0), `nv2` on
//! the two-card backend (blocks 0-3 on card 0, 4-7 on card 1), each through
//! `common::mixed::Mixed`: an op the device does not have yet (or one named
//! in `DECODRS_Q4_CPU_OPS`) runs as its CPU definition.

mod common;

use common::mixed::Mixed;
use common::q4_driver::{tiny_options, Driver};
use common::qwen4_tiny::{tiny_qwen4, tiny_qwen4_a3b, EOS, VOCAB};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::Qwen4Batch;
use decodrs_model::qwen4::Qwen4Model;

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // an EOS now and then: the n-gram window is cut there
            if i % 17 == 9 { EOS } else { (x % VOCAB as u64) as u32 }
        })
        .collect()
}

fn backend() -> String {
    std::env::var("DECODRS_Q4_BACKEND").unwrap_or_default()
}

/// Run a generic test body on the selected backend.
macro_rules! on_backend {
    ($body:ident, $model:expr) => {
        match backend().as_str() {
            "nv" => $body(&|| Mixed::new(decodrs_gpu::nv::NvBackend::try_new().expect("NVIDIA backend")), $model),
            "nv2" => $body(&|| Mixed::new(decodrs_gpu::nv2::Nv2Backend::try_new().expect("two-device NVIDIA backend")), $model),
            _ => $body(&CpuBackend::new, $model),
        }
    };
}

fn driver<B: Qwen4Ops>(path: &std::path::Path, be: B) -> Driver<B> {
    let mut o = tiny_options();
    // DECODRS_Q4_ONE_PART=1: every block on one part, 4-position pages (the
    // single-device layout of a model served as a replica per card)
    if std::env::var("DECODRS_Q4_ONE_PART").is_ok_and(|v| v == "1") {
        (o.split, o.page_rows) = (Some(usize::MAX), 4);
    }
    Driver::new(Qwen4Batch::load(path, be, &o).unwrap())
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap()
}

/// Chunks of a sequence of 60 tokens: prompt pieces, then decode steps
/// (sparse attention from position 19 on).
const CUTS: [usize; 12] = [1, 1, 5, 12, 1, 9, 12, 3, 11, 1, 2, 2];

#[test]
fn batch_equals_reference() {
    on_backend!(batch_equals_reference_on, tiny_qwen4)
}

/// The same on the 35B-A3B storage (quantized mixers, fused projections, MTP block).
#[test]
fn a3b_batch_equals_reference() {
    on_backend!(batch_equals_reference_on, tiny_qwen4_a3b)
}

fn batch_equals_reference_on<B: Qwen4Ops>(mk: &dyn Fn() -> B, model: fn(u64) -> std::path::PathBuf) {
    let path = model(1);
    let model = Qwen4Model::load(&path).unwrap();
    let mut d = driver(&path, mk());
    let toks = tokens(60, 1);
    let mut st = model.new_state();
    st.f16_cache = true;
    let mut s = d.open(0);
    let (mut at, mut worst) = (0, 0.0f32);
    let mut prev_want: Option<Vec<f32>> = None;
    for c in CUTS {
        let chunk = &toks[at..at + c];
        let want = model.eval(&mut st, chunk);
        d.pass(&mut [(&mut s, chunk)]);
        at += c;
        let got = &d.out[&(0, at)];
        let diff = max_diff(got, &want);
        let scale = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        if let Some(prev) = &prev_want {
            eprintln!("  logits moved by up to {:.2} since the previous chunk", max_diff(prev, &want));
        }
        prev_want = Some(want.clone());
        eprintln!("position {at}: max |logit diff| {diff:.2e} (logits up to {scale:.2}), argmax {} / {}", argmax(got), argmax(&want));
        worst = worst.max(diff);
    }
    assert_eq!(at, 60);
    // CPU: rounding only (1e-5 measured; the logits move by 0.1-0.8 from one
    // chunk to the next, so a real error shows). Device: int8 activations;
    // reported, judged by the real-file gates.
    if backend().is_empty() {
        assert!(worst < 2e-3, "max |logit diff| {worst}");
    }
}

/// Three sequences alone (one per pass, cut one way) and together (mixed
/// passes, cut another way): every logit row recorded in both is identical.
#[test]
fn rows_independent_of_the_pass() {
    on_backend!(rows_independent_on, tiny_qwen4)
}

#[test]
fn a3b_rows_independent_of_the_pass() {
    on_backend!(rows_independent_on, tiny_qwen4_a3b)
}

fn rows_independent_on<B: Qwen4Ops>(mk: &dyn Fn() -> B, model: fn(u64) -> std::path::PathBuf) {
    let path = model(2);
    let seqs: Vec<Vec<u32>> = (0..3).map(|i| tokens(30, 10 + i)).collect();
    let mut alone = driver(&path, mk());
    for (i, t) in seqs.iter().enumerate() {
        let mut s = alone.open(i as u32);
        for c in t.chunks(7) {
            alone.pass(&mut [(&mut s, c)]);
        }
    }
    let mut mixed = driver(&path, mk());
    let mut ss: Vec<_> = (0..3).map(|i| mixed.open(i as u32)).collect();
    let cuts = [[5, 2, 12, 11], [7, 7, 7, 9], [12, 1, 12, 5]];
    let mut at = [0usize; 3];
    for step in 0..4 {
        let mut work: Vec<(&mut common::q4_driver::Seq, &[u32])> = Vec::new();
        for (i, s) in ss.iter_mut().enumerate() {
            let n = cuts[i][step];
            work.push((s, &seqs[i][at[i]..at[i] + n]));
            at[i] += n;
        }
        mixed.pass(&mut work);
    }
    let mut compared = 0;
    for (k, v) in &mixed.out {
        if let Some(w) = alone.out.get(k) {
            assert!(v.iter().zip(w).all(|(a, b)| a.to_bits() == b.to_bits()), "sequence {} after {}: differs", k.0, k.1);
            compared += 1;
        }
    }
    eprintln!("{compared} logit rows bit-identical");
    assert!(compared >= 3);
}

/// A prefix checkpointed and forked twice (at a page boundary and inside a
/// page), the forks advanced in one pass: equal to each continuation
/// evaluated alone from scratch.
#[test]
fn forks_equal_sequences_alone() {
    on_backend!(forks_on, tiny_qwen4)
}

#[test]
fn a3b_forks_equal_sequences_alone() {
    on_backend!(forks_on, tiny_qwen4_a3b)
}

fn forks_on<B: Qwen4Ops>(mk: &dyn Fn() -> B, model: fn(u64) -> std::path::PathBuf) {
    let path = model(3);
    for prefix_len in [16usize, 23] {
        let prefix = tokens(prefix_len, 20);
        let tails: Vec<Vec<u32>> = (0..2).map(|i| tokens(9, 30 + i)).collect();
        let mut d = driver(&path, mk());
        let mut p = d.open(0);
        for c in prefix.chunks(12) {
            d.pass(&mut [(&mut p, c)]);
        }
        let ck = d.checkpoint(&p);
        let mut f1 = d.fork(1, &p, ck);
        let mut f2 = d.fork(2, &p, ck);
        d.pass(&mut [(&mut f1, &tails[0][..4]), (&mut f2, &tails[1][..4])]);
        d.pass(&mut [(&mut f1, &tails[0][4..]), (&mut f2, &tails[1][4..])]);
        for (i, t) in tails.iter().enumerate() {
            let mut a = driver(&path, mk());
            let mut s = a.open(9);
            for c in prefix.chunks(12) {
                a.pass(&mut [(&mut s, c)]);
            }
            a.pass(&mut [(&mut s, &t[..4])]);
            a.pass(&mut [(&mut s, &t[4..])]);
            let (got, want) = (&d.out[&(i as u32 + 1, prefix_len + 9)], &a.out[&(9, prefix_len + 9)]);
            assert!(got.iter().zip(want).all(|(x, y)| x.to_bits() == y.to_bits()), "fork {i} at prefix {prefix_len} differs: {:.2e}", max_diff(got, want));
        }
    }
}
