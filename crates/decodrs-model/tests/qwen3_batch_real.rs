//! Device gates of the `qwen3` pass (`Qwen3Batch` on the NVIDIA backend) on
//! the real file: the fixture prompts evaluated together in shared passes
//! against the reference's top-20, teacher-forced greedy with many decode
//! rows per pass, a row's bits alone vs in company, forks, and fingerprints.
//! Skipped unless `DECODRS_QWEN3_MODEL` (bf16) and/or `DECODRS_QWEN3_Q8`
//! (Q8_0) are set; `--test-threads=1`.
//!
//! ```text
//! DECODRS_QWEN3_MODEL=/data/cache/bonsai/qwen3-06b/qwen3-0.6b-bf16.gguf \
//! DECODRS_QWEN3_Q8=/data/cache/bonsai/qwen3-06b/qwen3-0.6b-q8_0.gguf \
//!     cargo test --release -p decodrs-model --test qwen3_batch_real -- --nocapture --test-threads=1
//! ```
//!
//! Tolerances (`common/qwen3_fx.rs`), each file against its own oracle
//! (the reference server on the same file): scale 1 for bf16, scale 3.5 for
//! Q8_0. The Q8_0 file rounds activations to int8 per 32 columns in front of
//! every matmul (ours as `qmat::arith`, the reference's as q8_1: the same
//! class, not the same bits), which makes the network chaotic at the level
//! of one rounding step. Measured: the reference against itself on this
//! file (llama.cpp's CPU backend vs its GPU backend, `q06-logs/q8_cpu_ref.sh`)
//! differs by up to 0.44 in a head logprob and 0.149 in the mean on the same
//! prompts, against 0.115 / 0.029 for bf16 (3.8x / 5x). Scale 3.5 puts our
//! Q8_0 gates at head 0.875 / mean 0.28 / tie 0.875, about twice the
//! reference's own Q8_0 noise, as the bf16 gates are about twice its bf16 noise.

mod common;
#[path = "common/q3_driver.rs"]
#[allow(dead_code)]
mod q3_driver;
#[path = "common/qwen3_fx.rs"]
mod qwen3_fx;

use q3_driver::{Driver, Seq};
use qwen3_fx::*;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Qwen3Batch};

const NEXT: [&str; 8] = ["p1_one_token", "p10_english", "p100_prose", "p100_code", "p700_prose", "p700_chat", "p1500_prose", "p1500_code"];

fn options() -> Q3BatchOptions {
    Q3BatchOptions { n_ctx: 4096, page_rows: 16, max_rows: 256, max_seqs: 16, budget_bytes: 2 << 30, keep_free: 0 }
}

/// The driver and whether it is the Q8_0 file.
fn driver(var: &str) -> Option<(Driver<NvBackend>, bool)> {
    let path = model_path(var)?;
    let be = NvBackend::try_new()?;
    let b = Qwen3Batch::load(&path, be, &options()).expect("load");
    eprintln!("{}", b.memory_plan());
    Some((Driver::new(b), var == "DECODRS_QWEN3_Q8"))
}

fn scale(q8: bool) -> f64 {
    if q8 {
        3.5
    } else {
        1.0
    }
}

/// FNV-1a over the f32 bits.
fn fingerprint(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| x.to_bits().to_le_bytes().iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)))
}

fn next_tokens(var: &str) {
    let Some((mut d, q8)) = driver(var) else { return };
    let cases: Vec<(Vec<u32>, Vec<(u32, f64)>)> = NEXT.iter().map(|n| case_of(q8, n)).collect();
    let toks: Vec<Vec<u32>> = cases.iter().map(|c| c.0.clone()).collect();
    let mut seqs: Vec<Seq> = (0..NEXT.len() as u32).map(|i| d.open(i)).collect();
    // all eight prompts in shared passes, cut into chunks of 31 rows
    let together = d.prompts(&mut seqs, &toks, 31);
    let mut fp = Vec::new();
    for ((name, (_, top)), l) in NEXT.iter().zip(&cases).zip(&together) {
        check_top(name, l, top, scale(q8));
        fp.push(fingerprint(l));
    }
    // each alone, one chunk of up to 256 rows: the same bits
    for (i, t) in toks.iter().enumerate() {
        let mut s = vec![d.open(100 + i as u32)];
        let alone = d.prompts(&mut s, std::slice::from_ref(t), 256);
        assert!(fingerprint(&alone[0]) == fp[i], "{}: alone (chunks of 256) differs from together (chunks of 31)", NEXT[i]);
    }
    eprintln!("{var}: fingerprints {fp:x?}");
}

#[test]
fn next_token_bf16() {
    next_tokens("DECODRS_QWEN3_MODEL");
}

#[test]
fn next_token_q8() {
    next_tokens("DECODRS_QWEN3_Q8");
}

/// Teacher-forced greedy over all reference tokens of every greedy case,
/// every sequence decoding one row per pass in the same passes.
fn greedy_all(var: &str) {
    let Some((mut d, q8)) = driver(var) else { return };
    let g = &greedy_of(q8)["cases"];
    let names: Vec<String> = g.as_object().unwrap().keys().cloned().collect();
    let prompts: Vec<Vec<u32>> = names.iter().map(|n| ids(&g[n]["prompt_ids"])).collect();
    let gens: Vec<Vec<u32>> = names.iter().map(|n| ids(&g[n]["gen"])).collect();
    let mut seqs: Vec<Seq> = (0..names.len() as u32).map(|i| d.open(i)).collect();
    let mut logits = d.prompts(&mut seqs, &prompts, 256);
    let mut ties = vec![Vec::new(); names.len()];
    let steps = gens.iter().map(|v| v.len()).max().unwrap();
    for i in 0..steps {
        let mut work = Vec::new();
        for (j, s) in seqs.iter_mut().enumerate() {
            if i < gens[j].len() {
                if check_step(&names[j], i, &logits[j], gens[j][i], &g[&names[j]]["top2"][i], scale(q8)) {
                    ties[j].push(i);
                }
                work.push((s, std::slice::from_ref(&gens[j][i])));
            }
        }
        d.decode(&mut work);
        for (j, s) in seqs.iter().enumerate() {
            if let Some(l) = d.out.get(&(s.id, s.pos)) {
                logits[j] = l.clone();
            }
        }
    }
    for (n, t) in names.iter().zip(&ties) {
        eprintln!("{var} {n}: {} near-tie differences, first at {:?}", t.len(), t.first());
        assert!(t.len() <= 15, "{n}: too many differing steps");
    }
}

#[test]
fn greedy_bf16() {
    greedy_all("DECODRS_QWEN3_MODEL");
}

#[test]
fn greedy_q8() {
    greedy_all("DECODRS_QWEN3_Q8");
}

/// Forks at a page boundary and inside a page equal the same sequences
/// evaluated from scratch, bit for bit.
#[test]
fn forks_equal_sequences_alone() {
    let Some((mut d, _)) = driver("DECODRS_QWEN3_MODEL") else { return };
    let (base, _) = case("p100_prose");
    let tail: Vec<u32> = base[10..40].to_vec();
    let mut src = d.open(0);
    d.prompts(std::slice::from_mut(&mut src), &[base[..100].to_vec()], 64);
    for (k, at) in [(1u32, 96usize), (2, 77), (3, 100)] {
        let mut f = d.fork(k, &src, at);
        let forked = d.prompts(std::slice::from_mut(&mut f), &[tail.clone()], 7);
        let mut fresh = d.open(10 + k);
        let mut all = base[..at].to_vec();
        all.extend(&tail);
        let alone = d.prompts(std::slice::from_mut(&mut fresh), &[all], 128);
        assert!(fingerprint(&forked[0]) == fingerprint(&alone[0]), "fork at {at} differs from the sequence alone");
    }
}
