//! Multi-sequence decode pass experiment (docs/agentic-serving.md section 4).
//!
//! ```text
//! cargo run --release -p decodrs-model --example multi_seq -- MODEL.gguf [--rs 1,2,4,8,16] [--steps 24] [--no-draft] [--fixed]
//! ```
//!
//! R independent sequences (different prompts, different lengths, so
//! different positions), one row each per pass, each with its own recurrent
//! state and key/value cache. Checks that every sequence's logits equal what
//! the same sequence produces alone through `GpuModel`'s single-sequence
//! path (bit for bit), then measures tokens per second summed over the
//! sequences, without and with a speculative draft row per sequence.
//!
//! `--fixed` runs everything, the single-sequence reference included, in the
//! fixed-point regime (`Backend::set_fixed_point`): the ternary linears
//! round their input to 16-bit fixed point at every row count, so a row is
//! still bit-identical to the same sequence alone IN THAT REGIME.

use std::time::Instant;

use decodrs_api::{Forward, Logits};
use decodrs_gpu::nv::NvBackend;
use decodrs_model::{GpuModel, GpuOptions};

const CHECK_STEPS: usize = 6;

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for (i, f) in v.iter().enumerate() {
        if *f > v[b] {
            b = i;
        }
    }
    b as u32
}

fn best(l: &Logits) -> u32 {
    match l {
        Logits::Dense(v) => argmax(v),
        Logits::Sparse(c) => {
            let mut b = c[0];
            for x in c.iter() {
                if x.1 > b.1 || (x.1 == b.1 && x.0 < b.0) {
                    b = *x;
                }
            }
            b.0
        }
    }
}

/// (rows compared, rows bit-identical, rows with the same arg-max, largest |difference|)
#[derive(Default)]
struct Cmp {
    rows: usize,
    same_bits: usize,
    same_top: usize,
    max_diff: f32,
}

impl Cmp {
    fn add(&mut self, got: &[f32], want: &[f32]) {
        self.rows += 1;
        if got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()) {
            self.same_bits += 1;
        }
        if argmax(got) == argmax(want) {
            self.same_top += 1;
        }
        for (a, b) in got.iter().zip(want) {
            self.max_diff = self.max_diff.max((a - b).abs());
        }
    }
    fn line(&self) -> String {
        format!("{}/{} rows bit-identical, {}/{} same arg-max, max |diff| {:.3e}", self.same_bits, self.rows, self.same_top, self.rows, self.max_diff)
    }
}

fn load_avg() -> String {
    std::fs::read_to_string("/proc/loadavg").map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" ")).unwrap_or_default()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let Some(path) = args.first().filter(|a| !a.starts_with("--")).cloned() else {
        eprintln!("usage: multi_seq MODEL.gguf [--rs 1,2,4,8,16] [--steps 24] [--no-draft] [--fixed]");
        std::process::exit(2);
    };
    let rs: Vec<usize> = val("--rs").unwrap_or_else(|| "1,2,4,8,16".into()).split(',').map(|s| s.parse().expect("row count")).collect();
    let steps: usize = val("--steps").and_then(|s| s.parse().ok()).unwrap_or(24);
    let with_draft = !args.iter().any(|a| a == "--no-draft");
    let fixed = args.iter().any(|a| a == "--fixed");
    let profile = args.iter().any(|a| a == "--profile");
    let r_max = *rs.iter().max().unwrap();
    let n_ctx = 16 + r_max + 2 * CHECK_STEPS + 2 * steps + 8;

    let nv = NvBackend::new().expect("NVIDIA backend");
    let mut opts = GpuOptions::new(n_ctx.max(64));
    opts.chunk = 16;
    opts.mtp = false;
    let mut model = GpuModel::load_with(&path, nv, opts).expect("load model");
    let n_vocab = model.hparams().n_vocab;
    {
        use decodrs_gpu::Backend;
        model.backend_mut().set_fixed_point(fixed);
    }
    println!("model loaded; regime: {}; host load average {}", if fixed { "FIXED POINT (16-bit activations in every ternary linear, at every row count)" } else { "exact" }, load_avg());

    // ---- prompts: sequence i has 8 + i pseudo-random ordinary tokens
    let prompts: Vec<Vec<u32>> = (0..r_max)
        .map(|i| {
            let mut x = 0x9e3779b97f4a7c15u64.wrapping_mul(i as u64 + 1);
            (0..8 + i)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    1000 + (x % 60000) as u32
                })
                .collect()
        })
        .collect();

    // ---- reference: every sequence alone, one token per pass, greedy
    // gen[i][t] = token t generated after the prompt; ref_logits[i][t] = the
    // logits that produced it (t = 0: after the last prompt token)
    let n_ref = CHECK_STEPS + 2;
    let mut gen: Vec<Vec<u32>> = Vec::new();
    let mut ref_logits: Vec<Vec<Vec<f32>>> = Vec::new();
    for p in &prompts {
        model.reset();
        let mut l = Vec::new();
        for t in p {
            l = model.eval(&[*t]).expect("reference eval");
        }
        let (mut g, mut ls) = (Vec::new(), Vec::new());
        for _ in 0..n_ref {
            let tok = argmax(&l);
            g.push(tok);
            ls.push(l);
            l = model.eval(&[tok]).expect("reference eval");
        }
        gen.push(g);
        ref_logits.push(ls);
    }
    // single-sequence speed through GpuModel (no draft head), top-20 read-back as the server does
    model.reset();
    for t in &prompts[0] {
        model.eval(&[*t]).unwrap();
    }
    let mut tok = gen[0][0];
    for _ in 0..4 {
        tok = best(&model.eval_k(&[tok], 20).unwrap());
    }
    let t0 = Instant::now();
    for _ in 0..steps {
        tok = best(&model.eval_k(&[tok], 20).unwrap());
    }
    let single = steps as f64 / t0.elapsed().as_secs_f64();
    println!("single sequence through GpuModel (no drafting): {:.1} tok/s  ({:.2} ms per pass)\n", single, 1e3 / single);
    model.reset();

    println!("{:>3} {:>6} {:>10} {:>12} {:>8}   correctness against the sequence alone", "R", "draft", "ms/pass", "sum tok/s", "x single");
    for &r in &rs {
        for draft in [false, true] {
            if draft && !with_draft {
                continue;
            }
            let mut m = model.multi_new(r, n_ctx, draft).expect("multi_new");
            let all: Vec<usize> = (0..r).collect();
            // ---- prefill: one row per sequence that still has prompt tokens
            let longest = prompts[..r].iter().map(|p| p.len()).max().unwrap();
            for j in 0..longest {
                let seqs: Vec<usize> = (0..r).filter(|i| j < prompts[*i].len()).collect();
                let toks: Vec<u32> = seqs.iter().map(|i| prompts[*i][j]).collect();
                model.multi_eval(&mut m, &seqs, &toks, None).expect("prefill pass");
            }
            // ---- check: logits against the reference
            let mut cmp = Cmp::default();
            let mut cmp_draft = Cmp::default();
            {
                // the last prefill pass: rows are the sequences of full length
                let seqs: Vec<usize> = (0..r).filter(|i| prompts[*i].len() == longest).collect();
                let l = model.multi_logits(&m, seqs.len()).unwrap();
                for (row, i) in seqs.iter().enumerate() {
                    cmp.add(&l[row * n_vocab..(row + 1) * n_vocab], &ref_logits[*i][0]);
                }
            }
            for t in 0..CHECK_STEPS {
                let toks: Vec<u32> = (0..r).map(|i| gen[i][t]).collect();
                if draft {
                    // the draft is the token the sequence really produces next:
                    // its row must equal the reference's next step
                    let drafts: Vec<u32> = (0..r).map(|i| gen[i][t + 1]).collect();
                    model.multi_eval(&mut m, &all, &toks, Some(&drafts)).expect("pass");
                    let l = model.multi_logits(&m, 2 * r).unwrap();
                    for i in 0..r {
                        cmp.add(&l[2 * i * n_vocab..(2 * i + 1) * n_vocab], &ref_logits[i][t + 1]);
                        if t + 2 < n_ref {
                            cmp_draft.add(&l[(2 * i + 1) * n_vocab..(2 * i + 2) * n_vocab], &ref_logits[i][t + 2]);
                        }
                    }
                } else {
                    model.multi_eval(&mut m, &all, &toks, None).expect("pass");
                    let l = model.multi_logits(&m, r).unwrap();
                    for i in 0..r {
                        cmp.add(&l[i * n_vocab..(i + 1) * n_vocab], &ref_logits[i][t + 1]);
                    }
                }
            }
            // ---- speed: greedy, arg-max on the device, one read-back per pass
            let mut toks: Vec<u32> = (0..r).map(|i| gen[i][CHECK_STEPS]).collect();
            let run = |model: &mut GpuModel<NvBackend>, m: &mut decodrs_model::gpu::multi::MultiSeq, toks: &mut Vec<u32>, n: usize| {
                for _ in 0..n {
                    if draft {
                        // every draft is rejected: one token per sequence per pass
                        let d = toks.clone();
                        model.multi_eval(m, &all, toks, Some(&d)).expect("pass");
                        let am = model.multi_argmax(m, 2 * r).unwrap();
                        *toks = (0..r).map(|i| am[2 * i]).collect();
                    } else {
                        model.multi_eval(m, &all, toks, None).expect("pass");
                        *toks = model.multi_argmax(m, r).unwrap();
                    }
                }
            };
            run(&mut model, &mut m, &mut toks, 3);
            let t0 = Instant::now();
            run(&mut model, &mut m, &mut toks, steps);
            let pass = t0.elapsed().as_secs_f64() / steps as f64;
            let tps = r as f64 / pass;
            let note = if draft {
                format!("{}; draft rows: {}  [tok/s if every draft is rejected; x(1 + acceptance) otherwise]", cmp.line(), cmp_draft.line())
            } else {
                cmp.line()
            };
            println!("{:>3} {:>6} {:>10.2} {:>12.1} {:>8.2}   {}", r, if draft { "yes" } else { "no" }, pass * 1e3, tps, tps / single, note);
            if profile && !draft {
                // where a pass spends its time (a sync after every op)
                m.set_profiling(true);
                run(&mut model, &mut m, &mut toks, 4);
                let mut p = m.profile();
                m.set_profiling(false);
                p.sort_by(|a, b| b.1.total_cmp(&a.1));
                let total: f64 = p.iter().map(|x| x.1).sum();
                let line: Vec<String> = p.iter().map(|(k, v)| format!("{} {:.2}", k, v / 4.0 * 1e3)).collect();
                println!("      per pass with a sync after every op, ms (total {:.2}): {}", total / 4.0 * 1e3, line.join(", "));
            }
            model.multi_free(m);
        }
    }
    println!("\nhost load average at the end: {}", load_avg());
}
