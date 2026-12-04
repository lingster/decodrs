//! The multi-sequence `qwen3` pass (`qwen3::batch`) on a tiny random model
//! (`common/qwen3_tiny.rs`), on the CPU backend (or the NVIDIA one with
//! `DECODRS_Q3_BACKEND=nv`; the model is a few MB):
//!
//! * the pass against the CPU reference (`Q3Numerics::F16Cache`): within
//!   rounding. The batch rounds the inputs of its 16-bit products to bf16
//!   (the reference does not) and, on Q8_0, to int8 per 32 (as the device):
//!   max |d| <= 0.05 x the logits' rms on the bf16 file, 0.15 x on Q8_0
//!   (measured: 0.022 and 0.051 relative);
//! * a row's result does not depend on the other rows of its pass nor on
//!   how its sequence was cut into passes: bit for bit;
//! * forks (page-aligned and not) equal the same sequences alone: bit for bit.

mod common;
#[path = "common/q3_driver.rs"]
#[allow(dead_code)]
mod q3_driver;
#[path = "common/qwen3_fx.rs"]
mod qwen3_fx;

use q3_driver::{Driver, Seq};
use common::qwen3_tiny::{tiny_qwen3, VOCAB};
use common::TempModel;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::q3::Qwen3Ops;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Qwen3Batch};
use decodrs_model::qwen3::{Q3Numerics, Qwen3Model};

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

fn options() -> Q3BatchOptions {
    Q3BatchOptions { n_ctx: 256, page_rows: 8, max_rows: 40, max_seqs: 4, budget_bytes: 32 << 20, keep_free: 0 }
}

fn on_nv() -> bool {
    std::env::var("DECODRS_Q3_BACKEND").is_ok_and(|b| b == "nv")
}

macro_rules! on_backend {
    ($body:ident) => {
        if on_nv() {
            $body(&|| decodrs_gpu::nv::NvBackend::new().unwrap())
        } else {
            $body(&CpuBackend::new)
        }
    };
}

fn driver<B: Qwen3Ops>(path: &std::path::Path, be: B) -> Driver<B> {
    Driver::new(Qwen3Batch::load(path, be, &options()).unwrap())
}

fn against_reference<B: Qwen3Ops>(mk: &dyn Fn() -> B) {
    for q8 in [false, true] {
        let path = TempModel(tiny_qwen3(3, q8));
        let m = Qwen3Model::load(&path.0).unwrap().with_numerics(Q3Numerics::F16Cache);
        let mut d = driver(&path.0, mk());
        let toks: Vec<Vec<u32>> = (0..3).map(|i| tokens(30 + 7 * i, i as u64)).collect();
        let mut seqs: Vec<Seq> = (0..3).map(|i| d.open(i)).collect();
        let got = d.prompts(&mut seqs, &toks, 11);
        for (t, g) in toks.iter().zip(&got) {
            let want = m.eval(&mut m.new_state(), t);
            let scale = (want.iter().map(|x| x * x).sum::<f32>() / want.len() as f32).sqrt();
            let diff = g.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let am = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
            eprintln!("q8 {q8}: max |d| {diff:.4} (logit rms {scale:.3}); argmax {} / {}", am(g), am(&want));
            let tol = if q8 { 0.15 } else { 0.05 } * scale;
            assert!(diff <= tol, "q8 {q8}: max |d| {diff} > {tol}");
            // our argmax is a top token of the reference's, up to the tolerance
            assert!(want[am(g)] >= want[am(&want)] - 2.0 * tol, "argmax far from the reference's");
        }
    }
}

#[test]
fn pass_matches_reference() {
    on_backend!(against_reference);
}

fn rows_independent<B: Qwen3Ops>(mk: &dyn Fn() -> B) {
    let path = TempModel(tiny_qwen3(5, false));
    let toks: Vec<Vec<u32>> = (0..4).map(|i| tokens(20 + 9 * i, 10 + i as u64)).collect();
    let mut d = driver(&path.0, mk());
    let mut seqs: Vec<Seq> = (0..4).map(|i| d.open(i)).collect();
    let together = d.prompts(&mut seqs, &toks, 7);
    for (i, t) in toks.iter().enumerate() {
        let mut d1 = driver(&path.0, mk());
        let mut s = vec![d1.open(9)];
        let alone = d1.prompts(&mut s, std::slice::from_ref(t), 40);
        assert!(alone[0] == together[i], "sequence {i}: alone (one chunk) differs from together (chunks of 7)");
    }
}

#[test]
fn rows_do_not_depend_on_the_pass() {
    on_backend!(rows_independent);
}

fn forks<B: Qwen3Ops>(mk: &dyn Fn() -> B) {
    let path = TempModel(tiny_qwen3(7, false));
    let base = tokens(30, 1);
    let tail = tokens(9, 2);
    let mut d = driver(&path.0, mk());
    let mut src = d.open(0);
    d.prompts(std::slice::from_mut(&mut src), &[base.clone()], 13);
    for (k, at) in [(1u32, 24usize), (2, 19), (3, 30)] {
        let mut f = d.fork(k, &src, at);
        let forked = d.prompts(std::slice::from_mut(&mut f), &[tail.clone()], 4);
        let mut fresh = d.open(10 + k);
        let mut all = base[..at].to_vec();
        all.extend(&tail);
        let alone = d.prompts(std::slice::from_mut(&mut fresh), &[all], 40);
        assert!(forked[0] == alone[0], "fork at {at} differs from the sequence alone");
    }
}

#[test]
fn forks_equal_sequences_alone() {
    on_backend!(forks);
}
