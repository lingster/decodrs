//! Evaluate token ids with the Gemma 4 CPU reference and print the top-k
//! log-probabilities (of the soft-capped logits, i.e. what the reference
//! server reports).
//!
//! ```text
//! cargo run --release -p bonsai-model --example gemma_eval -- MODEL.gguf \
//!     [--top 20] [--stepwise] [--kv-f16] [--trace] [--all] --tokens 2,9259
//! ```
//!
//! Token ids may be given after `--tokens` (or bare), separated by spaces
//! and/or commas. `--stepwise` feeds them one at a time through the cache.
//! `--kv-f16` rounds K/V to f16 like the reference's default cache.
//! `--act-q8 BLOCK` rounds every mat-mul input to 8 bits per BLOCK values
//! (a diagnostic for the reference's activation quantisation).
//! `--trace` prints every checkpoint's last-token RMS. `--dump DIR` writes
//! every checkpoint to `DIR/<name>-<layer>.bin` (four little-endian i64
//! dims `[width, n_tokens, 1, 1]`, then f32 data), the layout of a ggml
//! tensor dump, for comparing with the reference's intermediate tensors.
//! `--layer-from DIR L --dump OUT` runs only layer `L` on the input found in
//! `DIR` (`l_out-{L-1}.bin`), so one layer can be checked without the
//! noise accumulated in the layers before it. `--all` prints one
//! JSON line per position (teacher forcing) instead of only the last.
//! The last stdout line is a JSON object for scripts:
//! `{"n_tokens", "seconds", "top": [{"id", "logit", "logprob"}, ...]}`.

use bonsai_model::gemma4::Gemma4Model;
use std::time::Instant;

fn top_json(logits: &[f32], top: usize) -> (Vec<(usize, f32, f64)>, String) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max
        + logits
            .iter()
            .map(|&l| (l as f64 - max).exp())
            .sum::<f64>()
            .ln();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    idx.truncate(top);
    let rows: Vec<(usize, f32, f64)> = idx
        .iter()
        .map(|&i| (i, logits[i], logits[i] as f64 - lse))
        .collect();
    let items: Vec<String> = rows
        .iter()
        .map(|(i, l, lp)| format!("{{\"id\":{i},\"logit\":{l},\"logprob\":{lp}}}"))
        .collect();
    (rows, format!("[{}]", items.join(",")))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: gemma_eval MODEL.gguf [--top N] [--stepwise] [--kv-f16] [--trace] [--all] --tokens IDS...");
        std::process::exit(2);
    };
    let (mut top, mut stepwise, mut kv_f16, mut trace, mut all) =
        (20usize, false, false, false, false);
    let mut act_q8: Option<usize> = None;
    let mut dump: Option<String> = None;
    let mut layer_from: Option<(String, usize)> = None;
    let mut tokens: Vec<u32> = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--top" => top = args.next().and_then(|v| v.parse().ok()).expect("--top N"),
            "--stepwise" => stepwise = true,
            "--kv-f16" => kv_f16 = true,
            "--act-q8" => {
                act_q8 = Some(
                    args.next()
                        .and_then(|v| v.parse().ok())
                        .expect("--act-q8 BLOCK"),
                )
            }
            "--trace" => trace = true,
            "--all" => all = true,
            "--tokens" => {}
            "--dump" => dump = Some(args.next().expect("--dump DIR")),
            "--layer-from" => {
                let dir = args.next().expect("--layer-from DIR LAYER");
                let il = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .expect("--layer-from DIR LAYER");
                layer_from = Some((dir, il));
            }
            other => {
                for part in other.split(',').filter(|p| !p.trim().is_empty()) {
                    tokens.push(
                        part.trim()
                            .parse()
                            .unwrap_or_else(|_| panic!("bad token id '{part}'")),
                    );
                }
            }
        }
    }
    assert!(!tokens.is_empty(), "no token ids given");

    let t0 = Instant::now();
    let mut model = Gemma4Model::load(&path).expect("load model");
    model.set_kv_f16(kv_f16);
    model.set_act_q8(act_q8);
    eprintln!("loaded in {:.2}s", t0.elapsed().as_secs_f64());

    let mut state = model.new_state();
    let t0 = Instant::now();
    if let Some((dir, il)) = &layer_from {
        // run one layer from another implementation's dump of its input
        // (`l_out-{il-1}.bin`, or `inp_scaled.bin` for layer 0) and dump
        // this layer's checkpoints to --dump
        let out = dump.as_ref().expect("--layer-from needs --dump OUT");
        std::fs::create_dir_all(out).expect("create dump dir");
        let src = if *il == 0 {
            format!("{dir}/inp_scaled.bin")
        } else {
            format!("{dir}/l_out-{}.bin", il - 1)
        };
        let raw = std::fs::read(&src).expect("read layer input");
        let mut x: Vec<f32> = raw[32..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let n_tok = x.len() / model.hparams().n_embd;
        assert_eq!(n_tok, tokens.len(), "dump has a different token count");
        model.eval_layer(*il, &mut x, n_tok, 0, &mut state.layers[*il], &mut |it| {
            let w = it.data.len() / it.n_tokens;
            let name = format!("{}-{}", it.name, it.layer.unwrap());
            let mut b = Vec::with_capacity(32 + it.data.len() * 4);
            for d in [w as i64, it.n_tokens as i64, 1, 1] {
                b.extend_from_slice(&d.to_le_bytes());
            }
            it.data
                .iter()
                .for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
            std::fs::write(format!("{out}/{name}.bin"), b).expect("write dump");
        });
        eprintln!(
            "layer {il} from {src} in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        return;
    }
    if all {
        let hidden = model.eval_hidden(&mut state, &tokens);
        let logits = model.logits(&hidden);
        let dt = t0.elapsed().as_secs_f64();
        let nv = model.hparams().n_vocab;
        for (p, l) in logits.chunks_exact(nv).enumerate() {
            println!("{{\"pos\":{p},\"top\":{}}}", top_json(l, top).1);
        }
        eprintln!(
            "eval {} tokens (one batch, all logits) in {dt:.2}s",
            tokens.len()
        );
        return;
    }
    let logits = if stepwise {
        let mut last = Vec::new();
        for &tok in &tokens {
            last = model.eval(&mut state, &[tok]);
        }
        last
    } else if let Some(dir) = &dump {
        std::fs::create_dir_all(dir).expect("create dump dir");
        model.eval_traced(&mut state, &tokens, &mut |it| {
            let w = it.data.len() / it.n_tokens;
            let name = match it.layer {
                Some(l) => format!("{}-{l}", it.name),
                None => it.name.to_string(),
            };
            let mut b = Vec::with_capacity(32 + it.data.len() * 4);
            for d in [w as i64, it.n_tokens as i64, 1, 1] {
                b.extend_from_slice(&d.to_le_bytes());
            }
            it.data
                .iter()
                .for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
            std::fs::write(format!("{dir}/{name}.bin"), b).expect("write dump");
        })
    } else if trace {
        let mut last_t = Instant::now();
        model.eval_traced(&mut state, &tokens, &mut |it| {
            let ms = last_t.elapsed().as_secs_f64() * 1e3;
            last_t = Instant::now();
            let w = it.data.len() / it.n_tokens;
            let last = &it.data[it.data.len() - w..];
            let rms = (last.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / w as f64).sqrt();
            let layer = it.layer.map(|l| l.to_string()).unwrap_or_else(|| "-".into());
            println!(
                "trace {layer:>3} {:<16} +{ms:>8.1}ms width {w:>6} last-token rms {rms:<12.6} head {:?}",
                it.name,
                &last[..4.min(w)]
            );
        })
    } else {
        model.eval(&mut state, &tokens)
    };
    let dt = t0.elapsed().as_secs_f64();
    eprintln!(
        "eval {} tokens ({}) in {:.2}s = {:.2} tok/s",
        tokens.len(),
        if stepwise { "stepwise" } else { "one batch" },
        dt,
        tokens.len() as f64 / dt
    );
    let (rows, json) = top_json(&logits, top);
    for (i, l, lp) in &rows {
        println!("{i:>7} logit {l:>10.5} logprob {lp:>10.5}");
    }
    println!(
        "{{\"n_tokens\":{},\"seconds\":{dt},\"top\":{json}}}",
        tokens.len()
    );
}
