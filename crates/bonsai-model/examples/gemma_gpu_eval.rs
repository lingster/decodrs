//! Load Gemma 4 onto the GPU and measure it, or evaluate given token ids.
//!
//! ```text
//! # benchmark: load time, VRAM, prefill and decode speed at 92 / 2076 / 8220-token prompts
//! cargo run --release -p bonsai-model --example gemma_gpu_eval -- MODEL.gguf [--profile]
//!
//! # evaluate token ids, print the top log-probabilities (and continue greedily)
//! cargo run --release -p bonsai-model --example gemma_gpu_eval -- MODEL.gguf \
//!     --tokens 2,9259 [--top 20] [--gen 16] [--stepwise]
//! ```
//!
//! Options: `--n-ctx N` (default 8704), `--chunk N` tokens per prefill pass
//! (default 256), `--exact` (never use the f16 tensor-core kernels),
//! `--unfused` (primitive ops instead of the fused glue ops), `--no-stack`
//! (`ffn_gate` and `ffn_up` as two matrices), `--act-q8 BLOCK` (the
//! reference's 8-bit activation rounding: block 32, the default, or 256;
//! `--act-q8 0` or `--no-act-q8` is the exact f32 pass), `--gen N`
//! tokens generated per benchmark section (default 200), `--sizes A,B,C`
//! prompt lengths (default 92,2076,8220), `--prompt FILE` (a JSON array of
//! token ids to cut the prompts from; default: `$GEMMA_FIXTURES/logprobs.json`'s
//! `t3000` prompt, repeated), `--plan` (print the memory plan and stop),
//! `--json PATH` (write `{"kernels": [{"name", "n_tok", "us"}]}` with the
//! microseconds per token of every section, the format `kloop.py` reads).
//! `--profile` adds the time per op kind (every op followed by a sync) and
//! the kernel launches per token.
//!
//! Decoding is greedy through `eval_k(.., 1)`: the arg-max is picked on the
//! device and only the candidates come back.

use std::time::Instant;

use bonsai_api::{Forward, Logits};
use bonsai_gguf::GgufFile;
use bonsai_gpu::nv::{NvBackend, NvOptions};
use bonsai_gpu::Backend;
use bonsai_model::gemma4::{gemma4_mem_plan, Gemma4Gpu, Gemma4GpuOptions, Gemma4Hparams};

const MIB: f64 = 1048576.0;

struct Args {
    path: String,
    n_ctx: usize,
    chunk: usize,
    exact: bool,
    unfused: bool,
    no_stack: bool,
    act_q8: Option<usize>,
    profile: bool,
    plan: bool,
    tokens: Vec<u32>,
    top: usize,
    gen: usize,
    stepwise: bool,
    sizes: Vec<usize>,
    prompt: Option<String>,
    json: Option<String>,
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        path: String::new(),
        n_ctx: 8704,
        chunk: 256,
        exact: false,
        unfused: false,
        no_stack: false,
        act_q8: Gemma4GpuOptions::new(1).act_q8,
        profile: false,
        plan: false,
        tokens: Vec::new(),
        top: 20,
        gen: 200,
        stepwise: false,
        sizes: vec![92, 2076, 8220],
        prompt: None,
        json: None,
    };
    let num = |v: Option<String>, what: &str| -> usize { v.and_then(|s| s.parse().ok()).unwrap_or_else(|| panic!("{what} needs a number")) };
    let list = |v: Option<String>, what: &str| -> Vec<usize> { v.unwrap_or_else(|| panic!("{what} needs a list")).split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse().unwrap_or_else(|_| panic!("{what}: bad number {s}"))).collect() };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--n-ctx" => a.n_ctx = num(it.next(), "--n-ctx"),
            "--chunk" => a.chunk = num(it.next(), "--chunk"),
            "--top" => a.top = num(it.next(), "--top"),
            "--gen" => a.gen = num(it.next(), "--gen"),
            "--exact" => a.exact = true,
            "--unfused" => a.unfused = true,
            "--no-stack" => a.no_stack = true,
            "--act-q8" => a.act_q8 = Gemma4GpuOptions::parse_act_q8(&it.next().unwrap_or_default()).unwrap_or_else(|e| panic!("{e}")),
            "--no-act-q8" => a.act_q8 = None,
            "--profile" => a.profile = true,
            "--plan" => a.plan = true,
            "--stepwise" => a.stepwise = true,
            "--sizes" => a.sizes = list(it.next(), "--sizes"),
            "--tokens" => a.tokens = list(it.next(), "--tokens").into_iter().map(|t| t as u32).collect(),
            "--prompt" => a.prompt = it.next(),
            "--json" => a.json = it.next(),
            s if a.path.is_empty() && !s.starts_with("--") => a.path = s.to_string(),
            other => panic!("unknown argument {other}"),
        }
    }
    if a.path.is_empty() {
        eprintln!("usage: gemma_gpu_eval MODEL.gguf [--n-ctx N] [--chunk N] [--exact] [--unfused] [--no-stack] [--act-q8 BLOCK | --no-act-q8] [--profile] [--plan] [--gen N] [--sizes A,B,C] [--prompt FILE] [--json PATH] [--tokens IDS [--top N] [--stepwise]]");
        std::process::exit(2);
    }
    a
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg").map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" ")).unwrap_or_else(|_| "?".into())
}

/// All integers of a JSON-ish text, in order (enough for an array of ids).
fn ints(text: &str) -> Vec<u32> {
    text.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect()
}

/// Token ids to cut benchmark prompts from: real text, BOS first.
fn prompt_source(args: &Args) -> Vec<u32> {
    if let Some(p) = &args.prompt {
        return ints(&std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{p}: {e}")));
    }
    if let Some(dir) = std::env::var_os("GEMMA_FIXTURES") {
        let p = std::path::Path::new(&dir).join("logprobs.json");
        if let Ok(text) = std::fs::read_to_string(&p) {
            // the t3000 fixture's prompt: the array after the last `"prompt"`
            if let Some(at) = text.rfind("\"prompt\"") {
                let rest = &text[at..];
                if let (Some(a), Some(b)) = (rest.find('['), rest.find(']')) {
                    let ids = ints(&rest[a..b]);
                    if ids.len() > 1000 {
                        return ids;
                    }
                }
            }
        }
    }
    eprintln!("no --prompt and no $GEMMA_FIXTURES/logprobs.json: using a synthetic token sequence (speeds are valid, the text is not)");
    std::iter::once(2).chain((0..4000u32).map(|i| 1000 + (i.wrapping_mul(2654435761) >> 12) % 50000)).collect()
}

/// A prompt of exactly `n` tokens: BOS, then the source text repeated.
fn prompt_of(src: &[u32], n: usize) -> Vec<u32> {
    let body = &src[1..];
    std::iter::once(src[0]).chain(body.iter().copied().cycle()).take(n).collect()
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

fn best(c: &Logits) -> u32 {
    let pick = |it: &mut dyn Iterator<Item = (u32, f32)>| it.fold((0u32, f32::NEG_INFINITY), |b, (i, v)| if v > b.1 || (v == b.1 && i < b.0) { (i, v) } else { b }).0;
    match c {
        Logits::Dense(l) => pick(&mut l.iter().copied().enumerate().map(|(i, v)| (i as u32, v))),
        Logits::Sparse(c) => pick(&mut c.iter().copied()),
    }
}

/// Greedy decode of `n` tokens from `first`; returns the ids and the seconds.
fn generate<B: Backend + Send>(m: &mut Gemma4Gpu<B>, first: u32, n: usize) -> (Vec<u32>, f64) {
    let mut out = Vec::with_capacity(n);
    let mut tok = first;
    let t0 = Instant::now();
    for _ in 0..n {
        out.push(tok);
        tok = best(&m.eval_k(&[tok], 1).expect("decode"));
    }
    (out, t0.elapsed().as_secs_f64())
}

fn print_profile(title: &str, prof: &bonsai_model::Profile, per: f64, unit: &str) {
    println!("\n== {title}");
    let total = prof.total();
    let mut ops = prof.ops.clone();
    ops.sort_by(|a, b| b.2.total_cmp(&a.2));
    println!("{:<24} {:>9} {:>12} {:>7}", "op", format!("calls/{unit}"), format!("ms/{unit}"), "share");
    for (name, calls, secs) in &ops {
        println!("{:<24} {:>9.1} {:>12.3} {:>6.1}%", name, *calls as f64 / per, secs * 1e3 / per, 100.0 * secs / total);
    }
    println!("{:<24} {:>9.1} {:>12.3}", "total", ops.iter().map(|o| o.1).sum::<u64>() as f64 / per, total * 1e3 / per);
}

fn main() {
    let args = parse_args();
    let g = GgufFile::open(std::path::Path::new(&args.path)).unwrap_or_else(|e| panic!("{}: {e}", args.path));
    let hp = Gemma4Hparams::from_gguf(&g).unwrap_or_else(|e| panic!("{e}"));
    let mut nvo = NvOptions::default();
    if args.exact {
        nvo.mma_min_tokens = usize::MAX;
        nvo.attn_mma_min_tokens = usize::MAX;
    }
    let be = NvBackend::with_options(nvo).unwrap_or_else(|e| panic!("{e}"));
    let opts = Gemma4GpuOptions { chunk: args.chunk, fused: !args.unfused, stack_ffn: !args.no_stack, act_q8: args.act_q8, ..Gemma4GpuOptions::new(args.n_ctx) };
    let plan = gemma4_mem_plan(&g, &hp, &opts);
    let (free, total) = be.mem_info().unwrap();
    println!("host load average {}; device memory {:.0} MiB free of {:.0} MiB", loadavg(), free as f64 / MIB, total as f64 / MIB);
    println!(
        "memory plan: weights {:.0} MiB, sliding-window cache {:.0} MiB ({} rows x {} B), full-attention cache {} B per context token ({:.0} MiB at n_ctx {}), arena + scratch {:.0} MiB; total {:.0} MiB",
        plan.weights as f64 / MIB,
        plan.swa_cache(args.n_ctx) as f64 / MIB,
        plan.swa_rows_for(args.n_ctx),
        plan.swa_row,
        plan.per_ctx_token,
        (args.n_ctx * plan.per_ctx_token) as f64 / MIB,
        args.n_ctx,
        plan.arena as f64 / MIB,
        plan.total(args.n_ctx) as f64 / MIB
    );
    println!("largest n_ctx that fits now with {:.0} MiB kept free: {}", opts.reserve as f64 / MIB, plan.max_ctx(free, opts.reserve));
    if args.plan {
        return;
    }
    drop(g);
    let mut m = Gemma4Gpu::load_with(&args.path, be, opts).unwrap_or_else(|e| panic!("{e}"));
    let rep = m.load_report().clone();
    println!(
        "loaded in {:.1} s: {:.0} MiB of weights uploaded, device memory taken {:.0} MiB (plan {:.0} MiB), {:.0} MiB free now",
        rep.seconds,
        rep.weights as f64 / MIB,
        rep.device_bytes() as f64 / MIB,
        plan.total(args.n_ctx) as f64 / MIB,
        rep.free_after as f64 / MIB
    );

    if !args.tokens.is_empty() {
        let t0 = Instant::now();
        let mut logits = Vec::new();
        if args.stepwise {
            for &t in &args.tokens {
                logits = m.eval(&[t]).expect("eval");
            }
        } else {
            logits = m.eval(&args.tokens).expect("eval");
        }
        let secs = t0.elapsed().as_secs_f64();
        let lp = log_softmax(&logits);
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        for &i in &idx[..args.top.min(idx.len())] {
            println!("{i:>7} logit {:>9.4} logprob {:>9.4}", logits[i], lp[i]);
        }
        let (gen, _) = if args.gen > 0 && m.n_past() + args.gen <= m.n_ctx() { generate(&mut m, idx[0] as u32, args.gen) } else { (Vec::new(), 0.0) };
        let items: Vec<String> = idx[..args.top.min(idx.len())].iter().map(|&i| format!("{{\"id\":{i},\"logit\":{},\"logprob\":{}}}", logits[i], lp[i])).collect();
        println!("{{\"n_tokens\":{},\"seconds\":{secs},\"top\":[{}],\"generated\":{gen:?}}}", args.tokens.len(), items.join(","));
        return;
    }

    let src = prompt_source(&args);
    let mut json: Vec<String> = Vec::new();
    println!("\n{:>7} {:>12} {:>12} {:>12} {:>12}   load", "prompt", "prefill s", "prefill t/s", "decode ms/t", "decode t/s");
    for &size in &args.sizes {
        if size + args.gen > m.n_ctx() {
            println!("{size:>7} skipped: {size} + {} tokens exceed n_ctx {}", args.gen, m.n_ctx());
            continue;
        }
        let prompt = prompt_of(&src, size);
        m.reset();
        let l0 = m.backend().launch_count();
        let t0 = Instant::now();
        let first = best(&m.eval_k(&prompt, 1).expect("prefill"));
        let pre = t0.elapsed().as_secs_f64();
        let l1 = m.backend().launch_count();
        let (ids, dec) = generate(&mut m, first, args.gen);
        let l2 = m.backend().launch_count();
        println!("{size:>7} {pre:>12.3} {:>12.1} {:>12.3} {:>12.1}   {}", size as f64 / pre, dec * 1e3 / args.gen as f64, args.gen as f64 / dec, loadavg());
        println!("        launches: {:.1} per prefill token, {:.1} per decoded token; first generated ids {:?}", (l1 - l0) as f64 / size as f64, (l2 - l1) as f64 / args.gen.max(1) as f64, &ids[..ids.len().min(8)]);
        json.push(format!("{{\"name\":\"gemma prefill@{size}\",\"n_tok\":{size},\"us\":{}}}", pre * 1e6 / size as f64));
        json.push(format!("{{\"name\":\"gemma decode@{size}\",\"n_tok\":1,\"us\":{}}}", dec * 1e6 / args.gen.max(1) as f64));

        if args.profile {
            // decode: a few steps with every op synchronised
            let steps = 20.min(m.n_ctx() - m.n_past());
            m.set_profiling(true);
            let (_, _) = generate(&mut m, *ids.last().unwrap_or(&first), steps);
            let prof = m.profile().cloned().unwrap();
            m.set_profiling(false);
            print_profile(&format!("per-op profile of one decode step at depth {} (mean of {steps} steps, every op followed by a sync)", m.n_past()), &prof, steps as f64, "tok");
            // prefill: the whole prompt again
            m.reset();
            m.set_profiling(true);
            m.eval_k(&prompt, 1).expect("prefill");
            let prof = m.profile().cloned().unwrap();
            m.set_profiling(false);
            print_profile(&format!("per-op profile of the {size}-token prefill (every op followed by a sync)"), &prof, size.div_ceil(m.options().chunk) as f64, "pass");
            println!();
        }
    }
    println!("sliding-window cache compactions so far: {}", m.compactions());
    if let Some(p) = &args.json {
        std::fs::write(p, format!("{{\"kernels\":[{}]}}", json.join(","))).unwrap_or_else(|e| panic!("{p}: {e}"));
    }
}
