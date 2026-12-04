//! The gates of `qwen4_batch_real.rs`: fingerprints, prefill, next-token
//! top-20 (gate b), teacher-forced greedy alone and together (gate c), and
//! the measured knife edges. Included by that test only (it needs its `q4`
//! module and `on_cpu`).

use common_q4::*;

use crate::common::q4_driver::{Driver, Seq};
use crate::on_cpu;
use crate::q4 as common_q4;
use crate::q4_a3b;
use crate::q4_fingerprints;
use decodrs_gpu::q4::Qwen4Ops;

/// A fingerprint of a logit row (bit-reproducibility across runs and passes).
pub(crate) fn fingerprint(l: &[f32]) -> u64 {
    l.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

/// Prefill `toks` into a new sequence in chunks; the last logits.
pub(crate) fn prefill<B: Qwen4Ops>(d: &mut Driver<B>, id: u32, toks: &[u32]) -> (Seq, Vec<f32>) {
    let step = d.b.layout().max_seq_rows;
    let mut s = d.open(id);
    for c in toks.chunks(step) {
        d.pass(&mut [(&mut s, c)]);
    }
    let l = d.out[&(id, toks.len())].clone();
    (s, l)
}

/// Gate (b): the next-token distribution after the prompt.
pub(crate) fn gate_b<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, name: &str) {
    let c = case(kind, name);
    let toks = ids(&c["prompt_ids"]);
    if on_cpu() && toks.len() > 16 {
        eprintln!("{name}: {} tokens, skipped on the CPU backend", toks.len());
        return;
    }
    let t0 = std::time::Instant::now();
    let (s, logits) = prefill(d, 1, &toks);
    eprintln!("{name}: {} prompt tokens in {:.2} s, fingerprint {:016x}", toks.len(), t0.elapsed().as_secs_f64(), fingerprint(&logits));
    q4_fingerprints::check(kind, name, &crate::backend(), fingerprint(&logits));
    d.close(s);
    let cpu_kind = kind.replace("next_token_top20", "ggml_cpu_next_token_top20");
    let cpu = (!kind.starts_with("coder_")).then(|| case_opt(&cpu_kind, name)).flatten().map(|c| top_of(&c["top20"]));
    let top = top_of(&c["top20"]);
    // Qwen4-35B-A3B: the fixed limits or the reference's own spread on this prompt (q4_a3b, rule 1)
    let tol = if kind.starts_with("a3b_") {
        let (head, mean) = distance(&log_softmax(&logits), &top);
        q4_a3b::limits(name, head, mean)
    } else {
        tolerances(kind)
    };
    check_top(name, &logits, &top, cpu, tol);
}

/// Greedy steps that differ from the oracle outside a near-tie and are
/// accepted, each with its evidence: `(fixture kind, fixture, step)`.
///
/// * `greedy_300 / p3000_chat / 31` (decode past 2,050 keys, sparse
///   attention): the oracle prefers 1328 by 0.894, the all-device pass
///   31084 by 0.321, deterministically (four runs, one with a device sync
///   after every attention call). q4_attention matches its CPU definition
///   to 1.6e-5 on identical inputs at every call. Forcing ONE op onto its
///   CPU definition (each within 1e-6..1e-5 of the device) moves the
///   outcome: attention, ple (block 1 only), router -> agrees with the
///   oracle; select, attn_prep -> differs as above. A 1e-6 change in block
///   1 flips it: the path crosses a discrete near-tie of the model's own
///   (an indexer pool at the budget edge or an expert at a routing tie)
///   whose branches are 1.2 apart in logprob here. `knife_edge_p3000_chat`
///   re-measures this. llama.cpp's own CPU backend against its GPU oracle
///   at this step: see LLAMA_CPU_P3000_CHAT_31.
pub(crate) const KNIFE_EDGES: &[(&str, &str, usize)] = &[("greedy_300", "p3000_chat", 31)];

/// llama.cpp's CPU backend (`-ngl 0 --device none`, LLAMA_ARG_* unset) at
/// p3000_chat, teacher-forced on the oracle's tokens (2026-12-04,
/// /data/cache/bonsai/q-dev-logs/llcpu/): step 31 picks the oracle's 1328
/// but by 0.131 over 31084 (-1.701 / -1.832), where its GPU oracle has 0.894:
/// the reference's own two backends are 0.76 apart in this gap. At step 30
/// (an oracle near-tie, 0.095) it picks 5020 by 0.100, as we do. Our
/// all-device pass: 31084 by 0.321, 0.45 from llama.cpp's CPU backend.
#[allow(dead_code)]
pub(crate) const LLAMA_CPU_P3000_CHAT_31: (u32, f64, f64) = (1328, -1.7009, -1.8322);

pub(crate) fn knife_edge(kind: &str, name: &str, step: usize) -> bool {
    KNIFE_EDGES.contains(&(kind, name, step))
}

/// Our argmax at each of the first `steps` greedy steps of a fixture,
/// teacher-forced on the oracle's tokens (prompt prefilled in chunks, then
/// one row per pass).
pub(crate) fn teacher_forced<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, name: &str, steps: usize) -> Vec<u32> {
    let c = case(kind, name);
    let want = ids(&c["gen"]);
    let (mut s, mut l) = prefill(d, 30, &ids(&c["prompt_ids"]));
    let mut got = Vec::new();
    for &w in want.iter().take(steps) {
        got.push(argmax(&l));
        d.pass(&mut [(&mut s, &[w][..])]);
        l = d.out[&(30, s.pos)].clone();
    }
    d.close(s);
    got
}


/// Gate (c) for several fixtures at once, teacher-forced on each oracle
/// continuation, every step one row per sequence in one pass. Returns the
/// fingerprints of every step's logits per sequence.
pub(crate) fn gate_c<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, names: &[&str]) -> Vec<Vec<u64>> {
    if on_cpu() {
        eprintln!("greedy gates are not run on the CPU backend");
        return Vec::new();
    }
    let t0 = std::time::Instant::now();
    let cases: Vec<_> = names.iter().map(|n| case(kind, n)).collect();
    let mut seqs = Vec::new();
    let mut logits = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let (s, l) = prefill(d, 10 + i as u32, &ids(&c["prompt_ids"]));
        seqs.push(s);
        logits.push(l);
    }
    let want: Vec<Vec<u32>> = cases.iter().map(|c| ids(&c["gen"])).collect();
    // DECODRS_Q4_GREEDY_STEPS=n: stop after n steps (debugging)
    let cap = std::env::var("DECODRS_Q4_GREEDY_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let n_steps = want.iter().map(Vec::len).max().unwrap_or(0).min(cap);
    let mut ties = vec![Vec::new(); names.len()];
    let mut fps = vec![Vec::new(); names.len()];
    let mut a3b: Vec<Vec<q4_a3b::Diff>> = names.iter().map(|_| Vec::new()).collect();
    for step in 0..n_steps {
        for (i, c) in cases.iter().enumerate() {
            let Some(&w) = want[i].get(step) else { continue };
            fps[i].push(fingerprint(&logits[i]));
            let got = argmax(&logits[i]);
            if got != w {
                let lp = log_softmax(&logits[i]);
                let r: Vec<f64> = c["top2"][step].as_array().unwrap().iter().map(|p| p[1].as_f64().unwrap()).collect();
                let (ref_gap, our_gap) = (r[0] - r[1], lp[got as usize] - lp[w as usize]);
                eprintln!("{}: step {step}: mine {got}, ref {w}; reference top-2 gap {ref_gap:.4}, our gap {our_gap:.4}", names[i]);
                if knife_edge(kind, names[i], step) {
                    eprintln!("{}: step {step} is a measured knife edge (KNIFE_EDGES)", names[i]);
                    continue;
                }
                let near_tie = ref_gap < tie(kind) && our_gap < tolerances(kind).0;
                if kind.starts_with("a3b_") {
                    // Qwen4-35B-A3B: every differing step is collected and judged by q4_a3b's rule 2
                    a3b[i].push(q4_a3b::Diff { step, got, want: w, ref_gap, our_gap, near_tie });
                    if !near_tie {
                        continue;
                    }
                }
                assert!(near_tie, "{}: step {step} differs without a near-tie", names[i]);
                ties[i].push(step);
            }
        }
        let toks: Vec<[u32; 1]> = (0..names.len()).map(|i| [want[i].get(step + 1).map_or(0, |_| want[i][step])]).collect();
        let mut work: Vec<(&mut Seq, &[u32])> = seqs.iter_mut().zip(&toks).enumerate().filter(|(i, _)| step + 1 < want[*i].len()).map(|(_, (s, t))| (s, &t[..])).collect();
        if work.is_empty() {
            break;
        }
        let ids_now: Vec<(u32, usize)> = work.iter().map(|(s, _)| (s.id, s.pos + 1)).collect();
        d.pass(&mut work);
        for (id, pos) in ids_now {
            logits[(id - 10) as usize] = d.out[&(id, pos)].clone();
        }
    }
    for (i, c) in cases.iter().enumerate() {
        let gap = |s: &serde_json::Value| s[0][1].as_f64().unwrap() - s[1][1].as_f64().unwrap();
        let n_near = c["top2"].as_array().unwrap().iter().take(want[i].len()).filter(|s| gap(s) < tie(kind)).count();
        eprintln!("{}: {} greedy steps, {} differ (of {n_near} oracle near-ties)", names[i], want[i].len(), ties[i].len());
        if kind.starts_with("a3b_") {
            q4_a3b::report(names[i], want[i].len().min(n_steps), &a3b[i]);
        }
        assert!(ties[i].len() as f64 <= (MAX_TIE_SHARE * n_near as f64).max(1.0), "{}: {} steps differ ({n_near} near-ties)", names[i], ties[i].len());
    }
    eprintln!("{names:?}: {:.0} s", t0.elapsed().as_secs_f64());
    for s in seqs {
        d.close(s);
    }
    fps
}

/// Each greedy fixture alone, then all of them together: the logits of
/// every step are bit-identical (rows independent of the pass), and a
/// repeated run reproduces them (bit-reproducible).
pub(crate) fn greedy_all<B: Qwen4Ops>(d: &mut Driver<B>, kind: &str, names: &[&str]) {
    // DECODRS_Q4_GREEDY=a,b: only these fixtures (debugging)
    let only: Option<Vec<String>> = std::env::var("DECODRS_Q4_GREEDY").ok().map(|v| v.split(',').map(str::to_string).collect());
    let names: Vec<&str> = names.iter().copied().filter(|n| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n))).collect();
    let names = &names[..];
    let alone: Vec<Vec<u64>> = names.iter().flat_map(|n| gate_c(d, kind, &[n])).collect();
    let together = gate_c(d, kind, names);
    if !alone.is_empty() {
        assert_eq!(alone, together, "a sequence's logits depend on the other sequences of its passes");
        eprintln!("{} sequences: alone and together bit-identical over every step", names.len());
    }
    let bad = q4_a3b::UNACCEPTED.lock().unwrap();
    assert!(bad.is_empty(), "{} greedy step(s) differ and no rule accepts them:\n{}", bad.len(), bad.join("\n"));
}

