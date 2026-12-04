//! The recorded pass (`DECODRS_PASS_REPLAY=1`, `DECODRS_Q3_REPLAY=1` in the
//! server, or `NvBackend::set_pass_replay`) under the `qwen3`
//! multi-sequence pass gives the logits of direct launches bit for bit:
//!
//! * the tiny random model (bf16 and Q8_0 files): two sequences' prompts in
//!   chunks, then 30 two-row decode passes; graphs are built and replayed,
//!   and after the warm-up no pass is split by an allocation (strict mode:
//!   debug builds panic on one);
//! * the tiny model under a scheduler's changing passes: sequences joining
//!   and leaving, prompt chunks beside decode rows, 1 to 4 rows;
//! * the real file (`DECODRS_QWEN3_MODEL`, skipped without it): three
//!   prompts, then greedy decoding with rows leaving (3, 2, 1 rows) and one
//!   sequence crossing the decode kernel's 512-key chunk edge.
//!
//! NVIDIA only (skipped without a device; `DECODRS_REQUIRE_GPU=1` makes that
//! a failure).

mod common;
#[path = "common/q3_driver.rs"]
#[allow(dead_code)]
mod q3_driver;
#[path = "common/qwen3_fx.rs"]
#[allow(dead_code)]
mod qwen3_fx;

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

fn same_bits(what: &str, a: &[Vec<f32>], b: &[Vec<f32>]) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()), "{what}: logit row {i} differs");
    }
}

/// Passes as a scheduler makes them: per step, which sequences get rows
/// (0 = not in the pass, 1 = one generated token, more = a prompt chunk).
/// The shapes repeat, so graphs are built and replayed, and change in between.
fn run_changing(path: &std::path::Path, replay: bool) -> (Vec<Vec<f32>>, Option<decodrs_gpu::nv::replay::ReplayStats>) {
    let mut nv = NvBackend::new().unwrap();
    nv.set_pass_replay(replay).unwrap();
    let mut d = Driver::new(Qwen3Batch::load(path, nv, &options()).unwrap());
    let toks: Vec<Vec<u32>> = (0..4).map(|i| tokens(200, 90 + i as u64)).collect();
    let mut seqs: Vec<Seq> = (0..4).map(|i| d.open(i)).collect();
    let steps: [[usize; 4]; 8] = [[7, 0, 0, 0], [1, 5, 0, 0], [1, 1, 0, 0], [1, 1, 9, 3], [1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 0], [1, 0, 1, 0]];
    let mut out = Vec::new();
    for _round in 0..6 {
        for st in &steps {
            // decode entries first (the pass wants them leading), then prompt chunks
            let mut order: Vec<usize> = (0..4).filter(|&i| st[i] == 1).collect();
            let n_dec = order.len();
            order.extend((0..4).filter(|&i| st[i] > 1));
            let mut refs: Vec<Option<&mut Seq>> = seqs.iter_mut().map(Some).collect();
            let mut work: Vec<(&mut Seq, &[u32])> = order.iter().map(|&i| {
                let s = refs[i].take().unwrap();
                let t = &toks[i][s.pos..s.pos + st[i]];
                (s, t)
            }).collect();
            d.mixed(&mut work, n_dec);
            out.extend(order.iter().map(|&i| d.out[&(seqs[i].id, seqs[i].pos)].clone()));
        }
    }
    let st = d.b.backend().replay_stats();
    (out, st)
}

#[test]
fn replay_under_changing_row_counts_equals_direct_launches() {
    if NvBackend::try_new().is_none() {
        return;
    }
    let path = TempModel(tiny_qwen3(5, false));
    let (direct, _) = run_changing(&path.0, false);
    let (replayed, st) = run_changing(&path.0, true);
    let st = st.unwrap();
    eprintln!("changing rows: {st:?}");
    same_bits("changing rows", &direct, &replayed);
    assert!(st.replays > 0 && st.builds > 1, "graphs of several shapes built and replayed: {st:?}");
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32
}

/// The real file: prompts of 500, ~100 and ~10 tokens in shared passes, then
/// 40 greedy steps; the short sequences leave after 10 and 25 steps, the
/// long one passes position 512 (two key chunks from there).
fn run_real(path: &str, replay: bool) -> (Vec<Vec<f32>>, Option<decodrs_gpu::nv::replay::ReplayStats>) {
    let mut nv = NvBackend::new().unwrap();
    nv.set_pass_replay(replay).unwrap();
    let o = Q3BatchOptions { n_ctx: 1024, page_rows: 16, max_rows: 256, max_seqs: 4, budget_bytes: 512 << 20, keep_free: 0 };
    let mut d = Driver::new(Qwen3Batch::load(std::path::Path::new(path), nv, &o).unwrap());
    let toks: Vec<Vec<u32>> = vec![qwen3_fx::case("p700_chat").0[..500].to_vec(), qwen3_fx::case("p100_prose").0, qwen3_fx::case("p10_english").0];
    let mut seqs: Vec<Seq> = (0..3).map(|i| d.open(i)).collect();
    let mut out = d.prompts(&mut seqs, &toks, 256);
    let mut next: Vec<u32> = out.iter().map(|l| argmax(l)).collect();
    for k in 0..40 {
        let live = if k < 10 { 3 } else if k < 25 { 2 } else { 1 };
        let feed: Vec<[u32; 1]> = next[..live].iter().map(|&t| [t]).collect();
        let mut work: Vec<(&mut Seq, &[u32])> = seqs[..live].iter_mut().zip(&feed).map(|(s, t)| (s, &t[..])).collect();
        d.decode(&mut work);
        for i in 0..live {
            let l = d.out[&(seqs[i].id, seqs[i].pos)].clone();
            next[i] = argmax(&l);
            out.push(l);
        }
    }
    assert!(seqs[0].pos > 512);
    let st = d.b.backend().replay_stats();
    (out, st)
}

#[test]
fn replay_on_the_real_file_equals_direct_launches() {
    let Some(path) = qwen3_fx::model_path("DECODRS_QWEN3_MODEL") else { return };
    if NvBackend::try_new().is_none() {
        return;
    }
    let (direct, _) = run_real(&path, false);
    let (replayed, st) = run_real(&path, true);
    let st = st.unwrap();
    eprintln!("real file: {st:?}");
    same_bits("real file", &direct, &replayed);
    assert!(st.replays > 0, "no graph replayed: {st:?}");
}
