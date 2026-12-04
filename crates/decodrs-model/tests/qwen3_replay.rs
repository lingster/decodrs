//! The recorded pass (`DECODRS_PASS_REPLAY=1`, or
//! `NvBackend::set_pass_replay`) under the `qwen3` multi-sequence pass, on
//! the tiny random model (bf16 and Q8_0 files): two sequences' prompts in
//! chunks, then 30 two-row decode passes, give the logits of direct
//! launches bit for bit; graphs are built and replayed, and after the
//! warm-up no pass is split by an allocation (strict mode: debug builds
//! panic on one). NVIDIA only (skipped without a device; `DECODRS_REQUIRE_GPU=1`
//! makes that a failure).

mod common;
#[path = "common/q3_driver.rs"]
#[allow(dead_code)]
mod q3_driver;

use common::qwen3_tiny::{tiny_qwen3, VOCAB};
use common::TempModel;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Qwen3Batch};
use q3_driver::{Driver, Seq};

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

/// Every logit row of the run, and the recorder's counts.
fn run(path: &std::path::Path, replay: bool) -> (Vec<Vec<f32>>, Option<decodrs_gpu::nv::replay::ReplayStats>) {
    let mut nv = NvBackend::new().unwrap();
    nv.set_pass_replay(replay).unwrap();
    let mut d = Driver::new(Qwen3Batch::load(path, nv, &options()).unwrap());
    let toks: Vec<Vec<u32>> = (0..2).map(|i| tokens(23 + 9 * i, 70 + i as u64)).collect();
    let mut seqs: Vec<Seq> = (0..2).map(|i| d.open(i)).collect();
    let mut out = d.prompts(&mut seqs, &toks, 11);
    let gen: Vec<Vec<u32>> = (0..2).map(|i| tokens(30, 80 + i as u64)).collect();
    for k in 0..30 {
        if k == 3 {
            // warmed up: a pass must not allocate from here (debug builds)
            d.b.backend().set_pass_replay_strict(true);
        }
        let [a, b] = &mut seqs[..] else { unreachable!() };
        d.decode(&mut [(a, &gen[0][k..k + 1]), (b, &gen[1][k..k + 1])]);
        out.extend(seqs.iter().map(|s| d.out[&(s.id, s.pos)].clone()));
    }
    let st = d.b.backend().replay_stats();
    (out, st)
}

#[test]
fn replayed_passes_equal_direct_launches() {
    if NvBackend::try_new().is_none() {
        return;
    }
    for q8 in [false, true] {
        let path = TempModel(tiny_qwen3(5, q8));
        let (direct, _) = run(&path.0, false);
        let (replayed, st) = run(&path.0, true);
        let st = st.unwrap();
        eprintln!("q8={q8}: {st:?}");
        assert_eq!(direct.len(), replayed.len());
        for (i, (a, b)) in direct.iter().zip(&replayed).enumerate() {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "q8={q8}: logit row {i} differs");
        }
        assert!(st.replays > 0, "q8={q8}: no graph replayed: {st:?}");
    }
}
