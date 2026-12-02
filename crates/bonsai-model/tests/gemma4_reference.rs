//! Gemma 4 12B (`gemma-4-12B-it-Q4_K_M.gguf`) against the reference
//! llama.cpp (checkout 285542d). Skipped unless both are set:
//!
//! ```text
//! GEMMA_MODEL=/path/to/gemma-4-12B-it-Q4_K_M.gguf \
//! GEMMA_FIXTURES=/path/to/gemma-fixtures \
//!     cargo test --release -p bonsai-model --test gemma4_reference -- --nocapture --test-threads 1
//! ```
//!
//! (`--ignored` adds the 3001-token greedy fixture, ~6 minutes.)
//!
//! # What is checked, and why the tolerances are what they are
//!
//! The oracle fixtures (`logprobs.json`, `greedy.json`) come from the
//! reference server on the GPU (`-ngl 99 -fa on`, f16 cache). Both of the
//! reference's backends quantise every mat-mul input to 8 bits (q8_1 on
//! CUDA, Q8_K on the CPU), and **this model is chaotic under that
//! rounding**: an 8-bit rounding of the activations moves layer 0's
//! outputs by ~1 % and the error grows to ~30 % of the hidden state by
//! layer 23. Measured on the fixtures (top-20 of the GPU oracle):
//!
//! | prompt | CPU reference vs GPU reference | this pass vs GPU reference |
//! |---|---|---|
//! | hello | top-1 dlogp +0.20, max dp 0.05 | +0.20, 0.05 |
//! | chat | +0.004, 0.004 (tail dlogp 3.4) | +0.004, 0.004 (tail 2.7) |
//! | t16 | -0.76, 0.30 | -0.45, 0.21 |
//! | t200 | 0.000, 0.000 (tail 4.6) | 0.000, 0.000 (tail 1.7) |
//! | t1500 | -5.8, 0.88, **arg-max differs** | -1.84, 0.46, arg-max differs |
//!
//! So the reference agrees with itself only to this band, and the
//! top-20 comparison can only be a band check: the arg-max (where the
//! reference's own two backends agree on it), and the probability
//! difference of each oracle top-20 token (`max dp`, 0.35, just above the
//! reference's own 0.30 on t16; 0.6 on t1500, where the reference's two
//! backends disagree by 0.88). Greedy fixtures are teacher-forced and
//! checked by arg-max agreement rate (see [`greedy_teacher_forced`]).
//!
//! The sharp check is [`layer_matches_reference_cpu_backend`]: one layer
//! at a time, from the CPU reference's own input to that layer, with this
//! pass's activation rounding switched to the reference CPU backend's
//! (8 bits per 256 values, [`Gemma4Model::set_act_q8`]). There the
//! attention path (q/k/v projections, norms, both RoPE kinds, the
//! sliding-window mask past 1024 tokens, softmax, V) agrees to ~1e-6
//! relative on 22 tokens and ~5e-5 on 1501 tokens. Those dumps live in
//! `GEMMA_FIXTURES/cpu-layers` (see its README).

use std::sync::OnceLock;
use std::time::Instant;

use bonsai_model::gemma4::Gemma4Model;
use serde_json::Value;

fn model() -> Option<&'static Gemma4Model> {
    static MODEL: OnceLock<Option<Gemma4Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let (Some(path), Some(_)) = (std::env::var_os("GEMMA_MODEL"), std::env::var_os("GEMMA_FIXTURES")) else {
                eprintln!("GEMMA_MODEL / GEMMA_FIXTURES not set; skipping Gemma 4 reference tests");
                return None;
            };
            Some(Gemma4Model::load(path).expect("load GEMMA_MODEL"))
        })
        .as_ref()
}

fn fixtures_dir() -> std::path::PathBuf {
    std::env::var_os("GEMMA_FIXTURES").unwrap().into()
}

fn read_json(name: &str) -> Value {
    let p = fixtures_dir().join(name);
    serde_json::from_slice(&std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

struct LogprobFixture {
    name: String,
    prompt: Vec<u32>,
    top: Vec<(u32, f64)>,
}

fn logprob_fixture(name: &str) -> LogprobFixture {
    let all = read_json("logprobs.json");
    let fx = all
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == name)
        .unwrap_or_else(|| panic!("no fixture {name}"));
    let prompt = ids(&fx["prompt"]);
    assert_eq!(fx["tokens_evaluated"].as_u64().unwrap() as usize, prompt.len());
    let top = fx["top"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
        .collect();
    LogprobFixture {
        name: name.into(),
        prompt,
        top,
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

/// Ids by descending logit; ties to the lower id (the sampler's order).
fn ranking(logits: &[f32], n: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    idx.truncate(n);
    idx
}

struct Agreement {
    argmax_ok: bool,
    oracle_top_rank: usize,
    top1_dlogp: f64,
    max_dlogp: f64,
    max_dp: f64,
    overlap: usize,
}

fn compare(fx: &LogprobFixture, logits: &[f32], secs: f64) -> Agreement {
    let lp = log_softmax(logits);
    let mine = ranking(logits, 20);
    let d: Vec<f64> = fx.top.iter().map(|&(id, r)| lp[id as usize] - r).collect();
    let a = Agreement {
        argmax_ok: mine[0] == fx.top[0].0,
        oracle_top_rank: ranking(logits, 1000).iter().position(|&i| i == fx.top[0].0).unwrap_or(999),
        top1_dlogp: d[0],
        max_dlogp: d.iter().map(|x| x.abs()).fold(0.0, f64::max),
        max_dp: fx
            .top
            .iter()
            .map(|&(id, r)| (lp[id as usize].exp() - r.exp()).abs())
            .fold(0.0, f64::max),
        overlap: fx.top.iter().filter(|(id, _)| mine.contains(id)).count(),
    };
    eprintln!(
        "{:<6} {:>5} tokens in {:>6.1}s: argmax {} (mine {}, oracle {} at my rank {}), top-1 dlogp {:+.3}, \
         max|dlogp| {:.3}, max|dp| {:.3}, top-20 overlap {}/20",
        fx.name,
        fx.prompt.len(),
        secs,
        if a.argmax_ok { "ok" } else { "DIFFERS" },
        mine[0],
        fx.top[0].0,
        a.oracle_top_rank,
        a.top1_dlogp,
        a.max_dlogp,
        a.max_dp,
        a.overlap
    );
    a
}

#[test]
fn hparams_of_the_real_model() {
    let Some(model) = model() else { return };
    let hp = model.hparams();
    assert_eq!(hp.arch, "gemma4");
    assert_eq!((hp.n_vocab, hp.n_embd, hp.n_layer), (262144, 3840, 48));
    assert_eq!(hp.n_ff, vec![15360; 48]);
    assert_eq!(hp.n_head, vec![16; 48]);
    for il in 0..48 {
        let full = il % 6 == 5;
        assert_eq!(hp.is_swa(il), !full, "layer {il}");
        if full {
            assert_eq!((hp.n_head_kv[il], hp.head_dim(il), hp.n_rot(il), hp.rope_base(il)), (1, 512, 512, 1e6));
            assert_eq!((hp.n_embd_q(il), hp.n_embd_kv(il)), (8192, 512));
            let ff = model.rope_freq_factors(il).expect("rope_freqs on a full layer");
            assert_eq!(ff.len(), 256);
            assert!(ff[..64].iter().all(|&f| f == 1.0) && ff[64..].iter().all(|&f| f > 1e29));
        } else {
            assert_eq!((hp.n_head_kv[il], hp.head_dim(il), hp.n_rot(il), hp.rope_base(il)), (8, 256, 256, 1e4));
            assert_eq!((hp.n_embd_q(il), hp.n_embd_kv(il)), (4096, 2048));
            assert!(model.rope_freq_factors(il).is_none());
        }
        let s = model.layer_output_scale(il);
        assert!(s > 0.0 && s < 2.0, "layer {il}: layer_output_scale {s}");
    }
    assert_eq!(hp.n_swa, 1024);
    assert_eq!(hp.f_norm_rms_eps, 1e-6);
    assert_eq!(hp.f_attention_scale, 1.0);
    assert_eq!(hp.final_logit_softcapping, Some(30.0));
    assert_eq!((hp.bos_token_id, hp.eos_token_id, hp.add_bos_token), (Some(2), Some(1), true));
    assert!(model.gguf().tensor("output.weight").is_none(), "head should be tied");
}

/// Prompts of 2, 22, 17 and 201 tokens, each one batch.
#[test]
fn logprobs_match_oracle_band() {
    let Some(model) = model() else { return };
    for name in ["hello", "chat", "t16", "t200"] {
        let fx = logprob_fixture(name);
        let t0 = Instant::now();
        let logits = model.eval(&mut model.new_state(), &fx.prompt);
        let a = compare(&fx, &logits, t0.elapsed().as_secs_f64());
        assert!(a.argmax_ok, "{name}: argmax differs");
        assert!(a.max_dp < 0.35, "{name}: max |dp| {} outside the reference's own band", a.max_dp);
        assert!(a.overlap >= 10, "{name}: top-20 overlap {}", a.overlap);
    }
}

/// 1501 tokens: crosses the 1024-token window and runs both RoPE kinds
/// at depth. The reference's own backends disagree on the arg-max here
/// (its CPU build puts the GPU oracle's top token at log-probability -6.4,
/// far outside its top 3), so this is a band check: the oracle's top
/// token within this pass's top 3. The window itself is pinned by
/// `layer_matches_reference_cpu_backend`. ~100 s.
#[test]
fn logprobs_t1500_within_band() {
    let Some(model) = model() else { return };
    let fx = logprob_fixture("t1500");
    let t0 = Instant::now();
    let logits = model.eval(&mut model.new_state(), &fx.prompt);
    let a = compare(&fx, &logits, t0.elapsed().as_secs_f64());
    assert!(a.oracle_top_rank < 3, "oracle's top token is at my rank {}", a.oracle_top_rank);
    assert!(a.max_dp < 0.6, "max |dp| {}", a.max_dp);
    assert!(a.overlap >= 10, "top-20 overlap {}", a.overlap);
}

/// Read a dump written by `cpu-layers/dump.cpp` (or `gemma_eval --dump`).
fn read_dump(path: &std::path::Path) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw[32..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn rel_err(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

/// One layer at a time from the CPU reference's own input, with the
/// reference CPU backend's activation rounding (8 bits per 256 values):
/// layers 5 and 47 (full: V = K projection, proportional RoPE base 1e6)
/// and 6 (sliding window), on 22 tokens and on 1501 tokens (past the
/// window). Observed: q/k/v/attention 4e-7..8e-7 (chat) and 2e-5..6e-5
/// (t1500); `attn_out` (after `attn_output`, whose input rounding flips
/// amplify ~100x) <= 6e-4. Tolerances: 2e-4 and 3e-3. Without the
/// rounding emulation the same comparison is ~1e-2 (the reference's
/// noise, not an error), which is why it is switched on here.
#[test]
fn layer_matches_reference_cpu_backend() {
    let Some(path) = std::env::var_os("GEMMA_MODEL") else { return };
    if std::env::var_os("GEMMA_FIXTURES").is_none() {
        return;
    }
    let dir = fixtures_dir().join("cpu-layers");
    if !dir.exists() {
        eprintln!("{} missing; skipping", dir.display());
        return;
    }
    let mut model = Gemma4Model::load(path).unwrap();
    model.set_act_q8(Some(256));
    let n_embd = model.hparams().n_embd;
    for prompt in ["chat", "t1500"] {
        for il in [5usize, 6, 47] {
            let d = dir.join(prompt);
            let mut x = read_dump(&d.join(format!("l_out-{}.bin", il - 1)));
            let n_tok = x.len() / n_embd;
            let mut state = model.new_state();
            let mut got: Vec<(&'static str, Vec<f32>)> = Vec::new();
            let t0 = Instant::now();
            model.eval_layer(il, &mut x, n_tok, 0, &mut state.layers[il], &mut |it| {
                if matches!(it.name, "Qcur_pos" | "Kcur_pos" | "Vcur_normed" | "kqv_out" | "attn_out") {
                    got.push((it.name, it.data.to_vec()));
                }
            });
            let mut line = format!("{prompt:<6} layer {il:>2} ({n_tok} tokens, {:.1}s):", t0.elapsed().as_secs_f64());
            for (name, data) in &got {
                let want = read_dump(&d.join(format!("{name}-{il}.bin")));
                let e = rel_err(data, &want);
                line += &format!(" {name} {e:.1e}");
                let tol = if *name == "attn_out" { 3e-3 } else { 2e-4 };
                assert!(e < tol, "{prompt} layer {il} {name}: relative error {e:.2e} > {tol:.0e}");
            }
            eprintln!("{line}");
        }
    }
}

struct Greedy {
    agree: usize,
    steps: usize,
    /// `(step, oracle top id, my id, oracle top-2 margin)` where the arg-max differs.
    diffs: Vec<(usize, u32, u32, f64)>,
}

/// Teacher-force a greedy fixture: one batch over prompt + generated
/// tokens, logits at every generated position, arg-max vs the oracle's
/// top token (pre-sampling: the oracle's sampler suppresses ids 258882 /
/// 258883 when it picks, so `gen` may differ from `steps[i][0]`).
fn teacher_force(model: &Gemma4Model, name: &str) -> Greedy {
    let all = read_json("greedy.json");
    let fx = all.as_array().unwrap().iter().find(|f| f["name"] == name).unwrap();
    let prompt = ids(&fx["prompt"]);
    let gen = ids(&fx["gen"]);
    let steps: Vec<(u32, f64, f64)> = fx["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| (s[0].as_u64().unwrap() as u32, s[1].as_f64().unwrap(), s[2].as_f64().unwrap()))
        .collect();
    assert_eq!(steps.len(), gen.len());
    let mut seq = prompt.clone();
    seq.extend_from_slice(&gen[..gen.len() - 1]);
    let t0 = Instant::now();
    let hidden = model.eval_hidden(&mut model.new_state(), &seq);
    let n_embd = model.hparams().n_embd;
    let from = prompt.len() - 1;
    let logits = model.logits(&hidden[from * n_embd..]);
    let nv = model.hparams().n_vocab;
    let mut g = Greedy {
        agree: 0,
        steps: steps.len(),
        diffs: Vec::new(),
    };
    for (i, &(top, lp1, lp2)) in steps.iter().enumerate() {
        let mine = ranking(&logits[i * nv..(i + 1) * nv], 1)[0];
        if mine == top {
            g.agree += 1;
        } else {
            g.diffs.push((i, top, mine, lp1 - lp2));
        }
    }
    eprintln!(
        "greedy {name:<6} {} + {} tokens in {:.1}s: arg-max agrees at {}/{} steps; differs at {:?} \
         (step, oracle id, my id, oracle top-2 margin)",
        prompt.len(),
        gen.len(),
        t0.elapsed().as_secs_f64(),
        g.agree,
        g.steps,
        g.diffs
    );
    g
}

/// Teacher-forced arg-max agreement with the GPU oracle, per fixture.
///
/// A per-step margin rule is not supportable: at chat step 1 the oracle
/// picks 45518 over 236761 by a 2.04-nat margin, and the reference's own
/// CPU backend (and this pass) pick 236761 there. So the test asserts the
/// agreement rate (observed: hello 165/167, chat 11/13, t200 see the
/// report) and prints every disagreement with the oracle's top-2 margin.
const MIN_AGREEMENT: f64 = 0.8;

fn check_greedy(model: &Gemma4Model, names: &[&str]) {
    let mut bad = Vec::new();
    for name in names {
        let g = teacher_force(model, name);
        let rate = g.agree as f64 / g.steps as f64;
        if rate < MIN_AGREEMENT {
            bad.push(format!("{name}: {}/{}", g.agree, g.steps));
        }
    }
    assert!(bad.is_empty(), "arg-max agreement below {MIN_AGREEMENT}: {bad:?}");
}

#[test]
fn greedy_teacher_forced() {
    let Some(model) = model() else { return };
    check_greedy(model, &["hello", "chat", "t200"]);
}

/// 3001 + 200 tokens; ~6 minutes. `--ignored` to run.
#[test]
#[ignore]
fn greedy_teacher_forced_t3000() {
    let Some(model) = model() else { return };
    check_greedy(model, &["t3000"]);
}
