//! Does fixed-point decode change what the model generates?
//! (multi-sequence serving, docs/agentic-serving.md open question 2)
//!
//! ```text
//! fx_quality MODEL.gguf [--prompts 0,1,2] [--gen 320] [--json out.jsonl]   # exact vs fixed-point decode
//! fx_quality MODEL.gguf --fixtures                                         # both against the original server's recorded top-20
//! fx_quality MODEL.gguf --run RUN.json [--json out.jsonl]                  # both teacher-forced on a recorded generation
//! ```
//!
//! The two regimes differ only in the ternary linears of passes of fewer
//! than four rows (decode): exact f32, or activations rounded to 16-bit
//! fixed point per 128-column block (`Backend::set_fixed_point`). Prompts
//! are prefilled in 256-token chunks, which are fixed point in both.
//!
//! Per prompt: greedy decode in the exact regime; the fixed-point regime
//! teacher-forced on those tokens (per step: same arg-max?, log-probability
//! difference of the exact pass's top token, largest probability difference
//! over the vocabulary); the fixed-point regime decoding freely (first
//! divergence, and the exact pass's top-2 margin there); and drafted
//! decoding in each regime (acceptance, speed, tokens equal to plain decode).

use std::io::Write;
use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gguf::GgufFile;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;
use decodrs_model::{GpuModel, GpuOptions};
use decodrs_tok::{Tokenizer, VocabData};

#[path = "../tests/common/fixtures.rs"]
#[allow(dead_code)]
mod fixtures;

const DOCUMENT: &str = include_str!("../src/lib.rs");

fn vocab(g: &GgufFile) -> VocabData {
    let strs = |k: &str| g.meta_str_array(k).map(|v| v.to_vec()).unwrap_or_default();
    VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or_default().to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or_default().to_string(),
        tokens: strs("tokenizer.ggml.tokens").into_iter().map(String::into_bytes).collect(),
        token_types: g.meta_i64_array("tokenizer.ggml.token_type").unwrap_or_default().into_iter().map(|t| t as i32).collect(),
        merges: strs("tokenizer.ggml.merges"),
        bos_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
        eos_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
        eot_id: g.meta_u32("tokenizer.ggml.eot_token_id"),
        eom_id: g.meta_u32("tokenizer.ggml.eom_token_id"),
        pad_id: g.meta_u32("tokenizer.ggml.padding_token_id"),
        fim_pad_id: g.meta_u32("tokenizer.ggml.fim_pad_token_id"),
        fim_rep_id: g.meta_u32("tokenizer.ggml.fim_rep_token_id"),
        fim_sep_id: g.meta_u32("tokenizer.ggml.fim_sep_token_id"),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}

/// (name, text with special tokens). `{DOC}` is replaced by ~1,800 tokens of
/// this crate's documentation.
const PROMPTS: &[(&str, &str)] = &[
    ("code_rust", "<|im_start|>user\nWrite a Rust function that parses a semantic version string such as \"1.4.2-beta.1+build.5\" into a struct, with error handling and unit tests. Explain each part of the code after it.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("explain_db", "<|im_start|>user\nExplain in detail how a B-tree differs from an LSM tree, for an engineer who has to choose a storage engine for a write-heavy workload. Cover write amplification, read paths, compaction and crash recovery.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("agent_plan", "<|im_start|>system\nYou are a coding agent working in a git repository. You can call tools by writing a JSON object {\"tool\": name, \"args\": {...}} on its own line. Tools: read_file(path), write_file(path, content), run(cmd), grep(pattern, path). Think step by step and state your plan before each call.<|im_end|>\n<|im_start|>user\nThe test suite fails with `KeyError: 'user_id'` in billing/invoice.py after yesterday's refactor of the session module. Find the cause and fix it. Start by describing your full plan in numbered steps, then make the first three tool calls.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("story_plain", "The lighthouse keeper had not spoken to another person in eleven months when the boat appeared. It came out of the fog at dawn, low in the water, its single sail patched in three colours, and"),
    ("summarise_doc", "<|im_start|>user\nHere is the documentation of a Rust crate:\n\n{DOC}\n\nSummarise the document above for a new contributor: what the model is made of, how one layer is evaluated, and what the numerics section warns about. Be thorough.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("think_math", "<|im_start|>user\nA train leaves city A at 08:15 travelling at 84 km/h towards city B, 462 km away. A second train leaves city B at 09:00 travelling towards A at 96 km/h. At what time do they meet, and how far from A? Then generalise the answer to speeds u and v and a head start of t hours.<|im_end|>\n<|im_start|>assistant\n<think>\n"),
    ("json_records", "<|im_start|>user\nProduce a JSON array of 12 fictional employees. Each has: id (integer), name, department, start_date (ISO 8601), salary (integer), skills (array of 3 strings) and manager_id (null for the first). Output only the JSON.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    ("translate", "<|im_start|>user\nTranslate the following paragraph into French, then German, then Spanish, and after the three translations list the idioms that were hardest to translate and why.\n\n\"When the rain finally let up, the whole village poured into the square as if someone had pulled a plug. Old grudges were put on the back burner, the baker gave bread away for a song, and for one evening nobody was in a hurry to get anywhere.\"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
];

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// (arg-max, runner-up, their logit gap)
fn top2(l: &[f32]) -> (u32, u32, f32) {
    let a = argmax(l) as usize;
    let mut b = if a == 0 { 1 } else { 0 };
    for (i, &v) in l.iter().enumerate() {
        if i != a && v > l[b] {
            b = i;
        }
    }
    (a as u32, b as u32, l[a] - l[b])
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + l.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
    l.iter().map(|&v| v as f64 - lse).collect()
}

fn load_avg() -> String {
    std::fs::read_to_string("/proc/loadavg").map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" ")).unwrap_or_default()
}

type Model = GpuModel<NvBackend>;

fn set_regime(m: &mut Model, fixed: bool) {
    m.backend_mut().set_fixed_point(fixed);
}

/// Greedy decode of up to `n` tokens: (ids, the logits that chose each, seconds).
fn generate(m: &mut Model, tok: &Tokenizer, mut logits: Vec<f32>, n: usize, keep: bool) -> (Vec<u32>, Vec<Vec<f32>>, f64) {
    let (mut out, mut ls) = (Vec::new(), Vec::new());
    let mut dt = 0.0;
    for _ in 0..n {
        let id = argmax(&logits);
        if tok.is_eog(id) {
            break;
        }
        out.push(id);
        let t0 = Instant::now();
        let next = m.eval(&[id]).expect("eval");
        dt += t0.elapsed().as_secs_f64();
        ls.push(if keep { logits } else { Vec::new() });
        logits = next;
    }
    (out, ls, dt)
}

/// As `gpu_eval`'s drafted decode: (ids, seconds, drafts made, accepted).
fn generate_draft(m: &mut Model, tok: &Tokenizer, mut logits: Vec<f32>, n: usize) -> (Vec<u32>, f64, usize, usize) {
    let mut out = Vec::new();
    let (mut made, mut accepted) = (0usize, 0usize);
    let t0 = Instant::now();
    let mut id = argmax(&logits);
    while out.len() < n {
        if tok.is_eog(id) {
            break;
        }
        out.push(id);
        match if out.len() < n { m.draft(id).expect("draft") } else { None } {
            None => {
                logits = m.eval(&[id]).expect("eval");
                id = argmax(&logits);
            }
            Some(d) => {
                made += 1;
                logits = m.eval_draft(id, d).expect("eval_draft");
                let next = argmax(&logits);
                if next == d && !tok.is_eog(d) {
                    accepted += 1;
                    out.push(d);
                    logits = m.accept_draft().expect("accept_draft");
                    id = argmax(&logits);
                } else {
                    m.reject_draft();
                    id = next;
                }
            }
        }
    }
    out.truncate(n);
    (out, t0.elapsed().as_secs_f64(), made, accepted)
}

fn show(tok: &Tokenizer, ids: &[u32]) -> String {
    format!("{:?}", String::from_utf8_lossy(&tok.decode(ids)))
}

fn quality(m: &mut Model, tok: &Tokenizer, which: &[usize], n: usize, json: Option<&str>) {
    let doc_ids = tok.encode(DOCUMENT, false);
    let doc = String::from_utf8_lossy(&tok.decode(&doc_ids[..doc_ids.len().min(1800)])).into_owned();
    for &pi in which {
        let (name, text) = PROMPTS[pi];
        let prompt = tok.encode(&text.replace("{DOC}", &doc), true);
        println!("\n=== prompt {pi} `{name}`: {} tokens; host load {} ===", prompt.len(), load_avg());

        // ---- exact, greedy
        set_regime(m, false);
        m.reset();
        let l0 = m.eval(&prompt).expect("eval");
        let (ex, ex_l, ex_dt) = generate(m, tok, l0, n, true);
        let ne = ex.len();
        println!("exact:  {ne} tokens, {:.1} tok/s plain", ne as f64 / ex_dt);

        // ---- fixed point, teacher-forced on the exact pass's tokens
        set_regime(m, true);
        m.reset();
        let mut l = m.eval(&prompt).expect("eval");
        let (mut same_top, mut sum_dlp, mut max_dlp, mut sum_maxdp, mut max_maxdp) = (0usize, 0f64, 0f64, 0f64, 0f64);
        let mut flips = Vec::new();
        for i in 0..ne {
            let (a, b) = (log_softmax(&ex_l[i]), log_softmax(&l));
            let (ta, _, gap) = top2(&ex_l[i]);
            let tb = argmax(&l);
            if ta == tb {
                same_top += 1;
            } else {
                flips.push((i, gap));
            }
            let dlp = (b[ta as usize] - a[ta as usize]).abs();
            sum_dlp += dlp;
            max_dlp = max_dlp.max(dlp);
            let mdp = a.iter().zip(&b).map(|(x, y)| (x.exp() - y.exp()).abs()).fold(0.0, f64::max);
            sum_maxdp += mdp;
            max_maxdp = max_maxdp.max(mdp);
            l = m.eval(&[ex[i]]).expect("eval");
        }
        println!(
            "fixed, teacher-forced: same arg-max {same_top}/{ne}; |d logprob(top-1)| mean {:.2e} max {:.2e}; max |d prob| mean {:.2e} max {:.2e}",
            sum_dlp / ne as f64,
            max_dlp,
            sum_maxdp / ne as f64,
            max_maxdp
        );
        for (i, gap) in &flips {
            println!("  arg-max flip at step {i}: exact top-2 logit margin {gap:.4}");
        }

        // ---- fixed point, greedy
        m.reset();
        let l0 = m.eval(&prompt).expect("eval");
        let (fx, _, fx_dt) = generate(m, tok, l0, n, false);
        let div = ex.iter().zip(&fx).position(|(a, b)| a != b);
        let agree = ex.iter().zip(&fx).filter(|(a, b)| a == b).count();
        println!("fixed:  {} tokens, {:.1} tok/s plain", fx.len(), fx.len() as f64 / fx_dt);
        let (mut div_gap, mut div_p1, mut div_p2) = (f32::NAN, f64::NAN, f64::NAN);
        match div {
            None => println!("greedy: identical over {} tokens", ne.min(fx.len())),
            Some(d) => {
                let (t1, t2, gap) = top2(&ex_l[d]);
                let lp = log_softmax(&ex_l[d]);
                div_gap = gap;
                div_p1 = lp[t1 as usize].exp();
                div_p2 = lp[t2 as usize].exp();
                println!(
                    "greedy: first divergence at step {d} of {ne} ({agree} positions equal in all); exact top-2 there: {:?} p={:.4} vs {:?} p={:.4} (logit margin {gap:.4}); fixed chose {:?}",
                    String::from_utf8_lossy(tok.token_bytes(t1)),
                    div_p1,
                    String::from_utf8_lossy(tok.token_bytes(t2)),
                    div_p2,
                    String::from_utf8_lossy(tok.token_bytes(fx[d]))
                );
                let lo = d.saturating_sub(12);
                println!("  context: {}", show(tok, &ex[lo..d]));
                println!("  exact:   {}", show(tok, &ex[d..(d + 16).min(ne)]));
                println!("  fixed:   {}", show(tok, &fx[d..(d + 16).min(fx.len())]));
            }
        }

        // ---- drafted decode in each regime
        let mut dr = [(0f64, 0usize, 0usize, false); 2];
        if m.has_draft_head() {
            for (ri, fixed) in [false, true].into_iter().enumerate() {
                set_regime(m, fixed);
                m.reset();
                let l0 = m.eval(&prompt).expect("eval");
                let (ids, dt, made, acc) = generate_draft(m, tok, l0, n);
                let want = if fixed { &fx } else { &ex };
                dr[ri] = (ids.len() as f64 / dt, made, acc, ids == *want);
                println!(
                    "{} drafted: {:.1} tok/s, acceptance {:.4} ({acc}/{made}), tokens {} plain decode",
                    if fixed { "fixed" } else { "exact" },
                    dr[ri].0,
                    acc as f64 / made.max(1) as f64,
                    if dr[ri].3 { "identical to" } else { "DIFFER from" }
                );
            }
        }
        set_regime(m, false);
        if let Some(path) = json {
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("open json");
            writeln!(
                f,
                "{{\"prompt\": \"{name}\", \"n_prompt\": {}, \"n_exact\": {ne}, \"n_fixed\": {}, \"first_div\": {}, \"agree\": {agree}, \"div_margin\": {}, \"div_p1\": {}, \"div_p2\": {}, \"tf_same_top\": {same_top}, \"tf_flips\": {:?}, \"tf_mean_dlp\": {:e}, \"tf_max_dlp\": {:e}, \"tf_mean_maxdp\": {:e}, \"tf_max_maxdp\": {:e}, \"exact_tps\": {:.2}, \"fixed_tps\": {:.2}, \"exact_draft_tps\": {:.2}, \"exact_made\": {}, \"exact_acc\": {}, \"exact_draft_same\": {}, \"fixed_draft_tps\": {:.2}, \"fixed_made\": {}, \"fixed_acc\": {}, \"fixed_draft_same\": {}, \"load\": \"{}\"}}",
                prompt.len(),
                fx.len(),
                div.map(|d| d as i64).unwrap_or(-1),
                if div_gap.is_nan() { "null".to_string() } else { format!("{div_gap}") },
                if div_p1.is_nan() { "null".to_string() } else { format!("{div_p1:.5}") },
                if div_p2.is_nan() { "null".to_string() } else { format!("{div_p2:.5}") },
                flips.iter().map(|f| f.1).collect::<Vec<_>>(),
                sum_dlp / ne as f64,
                max_dlp,
                sum_maxdp / ne as f64,
                max_maxdp,
                ne as f64 / ex_dt,
                fx.len() as f64 / fx_dt,
                dr[0].0,
                dr[0].1,
                dr[0].2,
                dr[0].3,
                dr[1].0,
                dr[1].1,
                dr[1].2,
                dr[1].3,
                load_avg()
            )
            .unwrap();
        }
    }
}

/// Both regimes against the original server's recorded top-20 log-probs.
fn fixtures_mode(m: &mut Model) {
    use fixtures::*;
    println!("{:<11} {:>4}  {:<22} {:>7} {:>8} {:>12} {:>9} {:>9}", "fixture", "ntok", "evaluation", "argmax", "overlap", "top1 dlogp", "mean|d|", "max|d|");
    let mut sums = [(0f64, 0f64, 0f64); 3];
    let fxs = [&ONE_TOKEN, &CHAT_SHORT, &PLAIN_TEXT, &CHAT_LONG];
    for fx in fxs {
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for (ri, (label, fixed, stepwise)) in [("exact, token by token", false, true), ("fixed, token by token", true, true), ("one batch (prefill)", false, false)].into_iter().enumerate() {
            set_regime(m, fixed);
            m.reset();
            let logits = if stepwise {
                let mut l = Vec::new();
                for t in fx.tokens {
                    l = m.eval(&[*t]).expect("eval");
                }
                l
            } else {
                m.eval(fx.tokens).expect("eval")
            };
            let lp = log_softmax(&logits);
            let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
            idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
            idx.truncate(fx.top.len());
            let deltas: Vec<f64> = fx.top.iter().map(|&(id, r)| lp[id as usize] - r as f64).collect();
            let mean = deltas.iter().map(|d| d.abs()).sum::<f64>() / deltas.len() as f64;
            let max = deltas.iter().map(|d| d.abs()).fold(0.0, f64::max);
            let overlap = fx.top.iter().filter(|(id, _)| idx.contains(id)).count();
            println!(
                "{:<11} {:>4}  {:<22} {:>7} {:>5}/{} {:>+12.5} {:>9.5} {:>9.5}",
                fx.name,
                fx.tokens.len(),
                label,
                if idx[0] == fx.top[0].0 { "same" } else { "DIFFERS" },
                overlap,
                fx.top.len(),
                deltas[0],
                mean,
                max
            );
            sums[ri].0 += deltas[0].abs();
            sums[ri].1 += mean;
            sums[ri].2 += max;
            rows.push(fx.top.iter().map(|&(id, _)| lp[id as usize] as f32).collect());
        }
        let d: f32 = rows[0].iter().zip(&rows[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        println!("{:<11}       exact vs fixed, token by token: max |d logprob| over the reference's top-20 = {:.5}", fx.name, d);
    }
    for (ri, label) in ["exact, token by token", "fixed, token by token", "one batch (prefill)"].iter().enumerate() {
        let n = fxs.len() as f64;
        println!("mean over fixtures  {:<22} |top1 dlogp| {:.5}  mean|d| {:.5}  max|d| {:.5}", label, sums[ri].0 / n, sums[ri].1 / n, sums[ri].2 / n);
    }
    set_regime(m, false);
}

/// Both regimes teacher-forced on a recorded generation (`{"prompt": [ids],
/// "gen": [ids]}`, e.g. from the original server): how often each regime's
/// arg-max is the recorded token and what log-probability it gives it.
fn run_mode(m: &mut Model, run: &str, json: Option<&str>) {
    let text = std::fs::read_to_string(run).expect("read run file");
    let ids = |key: &str| -> Vec<u32> {
        let at = text.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("no key {key}"));
        let open = text[at..].find('[').unwrap() + at;
        let close = text[open..].find(']').unwrap() + open;
        text[open + 1..close].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("token id")).collect()
    };
    let (prompt, gen) = (ids("prompt"), ids("gen"));
    let mut res = Vec::new();
    let mut lps: Vec<Vec<f64>> = Vec::new();
    for fixed in [false, true] {
        set_regime(m, fixed);
        m.reset();
        let mut l = m.eval(&prompt).expect("eval");
        let (mut hits, mut nll, mut first) = (0usize, 0f64, None);
        let mut misses = Vec::new();
        let mut lp_gen = Vec::new();
        for (i, g) in gen.iter().enumerate() {
            let lp = log_softmax(&l);
            if argmax(&l) == *g {
                hits += 1;
            } else {
                first = first.or(Some(i));
                misses.push(i);
            }
            nll -= lp[*g as usize];
            lp_gen.push(lp[*g as usize]);
            l = m.eval(&[*g]).expect("eval");
        }
        println!(
            "{:<6} {}: arg-max equals the recorded token at {hits}/{} positions, first miss at {:?}, mean -logprob of the recorded tokens {:.5}",
            if fixed { "fixed" } else { "exact" },
            run,
            gen.len(),
            first,
            nll / gen.len() as f64
        );
        res.push((hits, first, nll / gen.len() as f64, misses));
        lps.push(lp_gen);
    }
    let both: usize = res[0].3.iter().filter(|i| res[1].3.contains(i)).count();
    let d = lps[0].iter().zip(&lps[1]).map(|(a, b)| (a - b).abs()).sum::<f64>() / gen.len().max(1) as f64;
    println!("       misses shared by both regimes: {both}; exact only {}, fixed only {}; mean |logprob_exact - logprob_fixed| of the recorded tokens {:.2e}", res[0].3.len() - both, res[1].3.len() - both, d);
    if let Some(path) = json {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).expect("open json");
        writeln!(
            f,
            "{{\"run\": \"{run}\", \"n\": {}, \"exact_hits\": {}, \"fixed_hits\": {}, \"exact_first_miss\": {}, \"fixed_first_miss\": {}, \"exact_nll\": {:.6}, \"fixed_nll\": {:.6}, \"shared_misses\": {both}, \"mean_abs_dlp\": {:e}}}",
            gen.len(),
            res[0].0,
            res[1].0,
            res[0].1.map(|v| v as i64).unwrap_or(-1),
            res[1].1.map(|v| v as i64).unwrap_or(-1),
            res[0].2,
            res[1].2,
            d
        )
        .unwrap();
    }
    set_regime(m, false);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let has = |f: &str| args.iter().any(|a| a == f);
    let Some(path) = args.first().filter(|a| !a.starts_with("--")).cloned() else {
        eprintln!("usage: fx_quality MODEL.gguf [--prompts 0,1,..] [--gen N] [--json out.jsonl] | --fixtures | --run RUN.json | --dump-prompts DIR");
        std::process::exit(2);
    };
    let g = GgufFile::open(std::path::Path::new(&path)).expect("open GGUF");
    let tok = Tokenizer::new(vocab(&g)).expect("tokenizer");
    drop(g);
    if let Some(dir) = val("--dump-prompts") {
        // token ids of every prompt, for recording the original server on the same input
        let doc_ids = tok.encode(DOCUMENT, false);
        let doc = String::from_utf8_lossy(&tok.decode(&doc_ids[..doc_ids.len().min(1800)])).into_owned();
        for (name, text) in PROMPTS {
            let ids = tok.encode(&text.replace("{DOC}", &doc), true);
            std::fs::write(format!("{dir}/{name}.json"), format!("{{\"prompt\": {:?}}}\n", ids)).expect("write prompt");
        }
        return;
    }
    let n_gen: usize = val("--gen").and_then(|s| s.parse().ok()).unwrap_or(320);
    let which: Vec<usize> = match val("--prompts") {
        Some(s) => s.split(',').map(|p| p.parse().expect("prompt index")).collect(),
        None => (0..PROMPTS.len()).collect(),
    };
    let nv = NvBackend::new().expect("NVIDIA backend");
    let mut opts = GpuOptions::new(4096);
    opts.mtp = !has("--no-mtp");
    let mut m = GpuModel::load_with(&path, nv, opts).expect("load model");
    println!("model loaded; host load average {}", load_avg());
    if has("--fixtures") {
        fixtures_mode(&mut m);
    } else if let Some(run) = val("--run") {
        for r in run.split(',') {
            run_mode(&mut m, r, val("--json").as_deref());
        }
    } else {
        quality(&mut m, &tok, &which, n_gen, val("--json").as_deref());
    }
    println!("host load average at the end: {}", load_avg());
}
