//! Draft-and-verify decoding on the real model and the NVIDIA backend.
//! Skipped (passing trivially) unless `DECODRS_MODEL` points at
//! `Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf` and an NVIDIA device is present:
//!
//! ```text
//! DECODRS_MODEL=/path/to/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
//!     cargo test --release -p decodrs-model --test gpu_draft_reference -- --nocapture
//! ```
//!
//! * Drafted greedy decoding gives, at every position of several hundred
//!   tokens, logits **bit-identical** to plain one-token decoding (so the
//!   tokens are the same under any sampler).
//! * The device draft head agrees with the CPU reference head (`CpuMtp`),
//!   which reproduces the original server's acceptance exactly (see the
//!   `mtp_accept` example).

mod common;

use std::sync::{Mutex, MutexGuard, OnceLock};

use decodrs_api::Forward;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::{mtp::argmax, CpuModel, CpuMtp, GpuModel, GpuOptions, MtpState};
use common::fixtures::*;
use common::*;

/// The model on the GPU, loaded once for the whole test binary (two copies
/// do not fit on the card; the tests take turns).
fn model() -> Option<(std::ffi::OsString, MutexGuard<'static, GpuModel<NvBackend>>)> {
    static GPU: OnceLock<Option<(std::ffi::OsString, Mutex<GpuModel<NvBackend>>)>> = OnceLock::new();
    let (path, gpu) = GPU
        .get_or_init(|| {
            let Some(path) = std::env::var_os("DECODRS_MODEL") else {
                eprintln!("DECODRS_MODEL not set; skipping real-model draft tests");
                return None;
            };
            let nv = NvBackend::try_new()?;
            let gpu = GpuModel::load_with(&path, nv, GpuOptions::new(1024)).expect("load DECODRS_MODEL onto the GPU");
            assert!(gpu.has_draft_head(), "the model's MTP block was not loaded");
            Some((path, Mutex::new(gpu)))
        })
        .as_ref()?;
    let mut g = gpu.lock().unwrap_or_else(|e| e.into_inner());
    g.reset();
    Some((path.clone(), g))
}

/// 64-bit hash of the exact bits of a logits row.
fn bits_hash(l: &[f32]) -> u64 {
    let mut x: u64 = 0xcbf29ce484222325;
    for v in l {
        x ^= v.to_bits() as u64;
        x = x.wrapping_mul(0x100000001b3);
    }
    x
}

#[test]
fn drafted_greedy_decode_is_bit_identical_to_plain_decode() {
    let Some((_, mut gpu)) = model() else { return };
    const N: usize = 320;
    for fx in [&CHAT_LONG, &PLAIN_TEXT, &CHAT_SHORT] {
        // plain: one token per pass
        gpu.reset();
        let mut logits = gpu.eval(fx.tokens).unwrap();
        let mut plain = Vec::with_capacity(N);
        for _ in 0..N {
            let t = argmax(&logits);
            logits = gpu.eval(&[t]).unwrap();
            plain.push((t, bits_hash(&logits)));
        }
        // drafted
        gpu.reset();
        let mut logits = gpu.eval(fx.tokens).unwrap();
        let (mut i, mut made, mut accepted) = (0usize, 0usize, 0usize);
        let mut tok = argmax(&logits);
        while i < N {
            assert_eq!(tok, plain[i].0, "{}: token {i}", fx.name);
            match if i + 1 < N { gpu.draft(tok).unwrap() } else { None } {
                None => {
                    logits = gpu.eval(&[tok]).unwrap();
                    assert_eq!(bits_hash(&logits), plain[i].1, "{}: logits after token {i} (plain pass)", fx.name);
                    i += 1;
                }
                Some(d) => {
                    made += 1;
                    logits = gpu.eval_draft(tok, d).unwrap();
                    assert_eq!(bits_hash(&logits), plain[i].1, "{}: logits after token {i} (first of a draft pass)", fx.name);
                    i += 1;
                    if argmax(&logits) == d {
                        accepted += 1;
                        logits = gpu.accept_draft().unwrap();
                        assert_eq!(bits_hash(&logits), plain[i].1, "{}: logits after token {i} (accepted draft)", fx.name);
                        i += 1;
                    } else {
                        gpu.reject_draft();
                    }
                }
            }
            tok = argmax(&logits);
        }
        eprintln!("{}: {N} tokens bit-identical; draft acceptance = {:.5} ({accepted} accepted / {made} generated)", fx.name, accepted as f64 / made as f64);
        // the drafts are worth making
        assert!(accepted * 2 > made, "{}: only {accepted} of {made} drafts accepted", fx.name);
        // and the state at the end is the plain one: the next logits agree
        let after_drafted = bits_hash(&gpu.eval(&[tok]).unwrap());
        gpu.reset();
        gpu.eval(fx.tokens).unwrap();
        let mut last = Vec::new();
        for (t, _) in &plain {
            last = gpu.eval(&[*t]).unwrap();
        }
        assert_eq!(tok, argmax(&last));
        assert_eq!(bits_hash(&gpu.eval(&[tok]).unwrap()), after_drafted, "{}: state after the drafted run", fx.name);
    }
}

/// The device head against the CPU reference head on a teacher-forced
/// sequence: same drafts, logits within the trunk's own GPU-vs-CPU noise.
#[test]
fn draft_head_matches_cpu_reference() {
    let Some((path, mut gpu)) = model() else { return };
    let cpu = CpuModel::load(&path).expect("load DECODRS_MODEL (CPU reference)");
    let head = CpuMtp::load(&cpu).expect("load the draft head").expect("the model has a draft head");
    let e = cpu.hparams().n_embd;
    // a chat prompt and the model's own greedy continuation of it
    let prompt = CHAT_SHORT.tokens;
    const N: usize = 16;
    gpu.reset();
    let mut logits = gpu.eval(prompt).unwrap();
    let mut gen = Vec::new();
    for _ in 0..N {
        let t = argmax(&logits);
        gen.push(t);
        logits = gpu.eval(&[t]).unwrap();
    }
    let all: Vec<u32> = prompt.iter().chain(&gen).copied().collect();
    // reference: trunk hidden states, the head over the prompt, then drafts
    let h = cpu.eval_hidden(&mut cpu.new_state(), &all);
    let h_prev = |p: usize| if p == 0 { vec![0.0; e] } else { h[(p - 1) * e..p * e].to_vec() };
    let np = prompt.len();
    let mut st = MtpState::default();
    let rows: Vec<f32> = (0..np).flat_map(h_prev).collect();
    head.eval(&cpu, &mut st, prompt, &rows, false);
    let want: Vec<Vec<f32>> = (0..N).map(|i| head.eval(&cpu, &mut st, &[gen[i]], &h_prev(np + i), true).unwrap()).collect();

    gpu.reset();
    gpu.eval(prompt).unwrap();
    let mut same = 0;
    let mut i = 0;
    let mut step = 0;
    while i < N {
        let (d, l) = gpu.draft_with_logits(gen[i]).unwrap().expect("draft");
        let diff = logit_diff(&l, &want[i], 20);
        eprintln!("draft at position {}: {} (reference {}) {diff}", np + i, d, argmax(&want[i]));
        // the bounds of the trunk's own GPU-vs-CPU comparison in
        // gpu_reference.rs (the head is one more block on the trunk's hidden
        // state; measured: top-1 <= 2.1e-4, max <= 3.1e-3)
        assert!(diff.overlap >= 18 && diff.top1 < 5e-3 && diff.max < 3e-2, "position {}: {diff}", np + i);
        same += (d == argmax(&want[i])) as usize;
        // advance teacher-forced through all three kinds of pass
        if step % 3 == 0 && i + 1 < N {
            gpu.eval_draft(gen[i], gen[i + 1]).unwrap();
            gpu.accept_draft().unwrap();
            i += 2;
        } else if step % 3 == 1 && i + 1 < N {
            gpu.eval_draft(gen[i], gen[i + 1] ^ 1).unwrap();
            gpu.reject_draft();
            i += 1;
        } else {
            gpu.eval(&[gen[i]]).unwrap();
            i += 1;
        }
        step += 1;
    }
    eprintln!("{same} of {step} drafts equal the reference's");
    assert!(same + 1 >= step, "only {same} of {step} drafts equal the CPU reference's");
}
