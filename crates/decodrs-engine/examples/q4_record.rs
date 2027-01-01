//! Run documents through Qwen4 and record activations (`docs/recording-activations.md`).
//!
//! ```text
//! cargo run --release -p decodrs-engine --example q4_record -- MODEL.gguf docs.jsonl OUT_DIR \
//!     [--layers 20] [--points hc_mixed_attn,moe_ids,moe_wts] [--max-tokens 1024] \
//!     [--shard-rows 65536] [--backend nv|nv2|cpu]
//! ```
//! One document per line: `{"text": "..."}` or `{"ids": [1, 2, 3]}`.

use std::io::BufRead;

use decodrs_engine::tokenizer_from_gguf;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Q4Entry, Qwen4Batch};
use decodrs_model::qwen4::record::{Recorder, Row};

const CHUNK: usize = 256;

fn main() {
    if let Err(e) = real_main() {
        eprintln!("q4_record: {e}");
        std::process::exit(1);
    }
}

fn num(k: &str, v: &str) -> Result<usize, String> {
    v.parse().map_err(|_| format!("{k} {v}: not a number"))
}

fn real_main() -> Result<(), String> {
    let (mut pos, mut layers, mut points) = (Vec::new(), vec![20usize], "hc_mixed_attn,moe_ids,moe_wts".to_string());
    let (mut max_tokens, mut shard_rows, mut backend) = (1024usize, 65536usize, "nv".to_string());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if !a.starts_with("--") {
            pos.push(a);
            continue;
        }
        let v = args.next().ok_or(format!("{a} needs a value"))?;
        match a.as_str() {
            "--layers" => layers = v.split(',').map(|x| num(&a, x)).collect::<Result<_, _>>()?,
            "--points" => points = v,
            "--max-tokens" => max_tokens = num(&a, &v)?.max(1),
            "--shard-rows" => shard_rows = num(&a, &v)?,
            "--backend" => backend = v,
            _ => return Err(format!("unknown option {a}")),
        }
    }
    let [model, docs, out] = <[String; 3]>::try_from(pos).map_err(|_| "usage: q4_record MODEL.gguf docs.jsonl OUT_DIR [options]")?;
    let points = layers.iter().flat_map(|&l| points.split(',').map(move |p| (l, p.to_string()))).collect();
    let rec = Recorder::new(&out, points, shard_rows)?;
    let split = if backend == "nv2" { None } else { Some(usize::MAX) };
    let o = Q4BatchOptions {
        n_ctx: max_tokens.next_multiple_of(256),
        page_rows: if split.is_some() { 128 } else { 256 },
        max_rows: CHUNK,
        max_seq_rows: CHUNK,
        max_seqs: 1,
        split,
        budget_bytes: if backend == "cpu" { 1 << 30 } else { 0 },
        keep_free: 768 << 20,
        kv_q4: false,
    };
    match backend.as_str() {
        "nv" => run(decodrs_gpu::nv::NvBackend::try_new().ok_or("no usable NVIDIA card")?, &model, &docs, &out, max_tokens, &o, rec),
        "nv2" => run(decodrs_gpu::nv2::Nv2Backend::try_new().ok_or("needs two NVIDIA cards")?, &model, &docs, &out, max_tokens, &o, rec),
        "cpu" => run(decodrs_gpu::cpu::CpuBackend::new(), &model, &docs, &out, max_tokens, &o, rec),
        b => Err(format!("--backend {b}: nv, nv2 or cpu")),
    }
}

fn run<B: Qwen4Ops>(be: B, model: &str, docs: &str, out: &str, max_tokens: usize, o: &Q4BatchOptions, mut rec: Recorder) -> Result<(), String> {
    let file = std::fs::File::open(docs).map_err(|e| format!("{docs}: {e}"))?;
    let mut b = Qwen4Batch::load(model, be, o)?;
    // a model without a tokenizer still records `ids`
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(model)).map_err(|e| e.to_string())?;
    let tok = tokenizer_from_gguf(&g).map(|t| t.0);
    let mut seen = std::collections::BTreeSet::new();
    b.set_trace_filter(Some(rec.filter()));
    b.set_trace(Some(rec.tracer()));
    let n_vocab = b.hparams().n_vocab;
    let (mut total, t0) = (0usize, std::time::Instant::now());
    for (i, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.map_err(|e| format!("{docs}: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let at = |e: String| format!("{docs}:{}: {e}", i + 1);
        let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| at(e.to_string()))?;
        let mut ids: Vec<u32> = if let Some(a) = v["ids"].as_array() {
            a.iter().map(|x| x.as_u64().map(|x| x as u32).ok_or_else(|| at("ids must be integers".into()))).collect::<Result<_, _>>()?
        } else {
            let text = v["text"].as_str().ok_or_else(|| at("needs \"text\" or \"ids\"".into()))?;
            tok.as_ref().map_err(|e| at(e.clone()))?.encode(text, true)
        };
        ids.truncate(max_tokens);
        if let Some(x) = ids.iter().find(|&&x| x as usize >= n_vocab) {
            return Err(at(format!("token {x} is outside the vocabulary")));
        }
        seen.extend(ids.iter().copied());
        // one sequence and one state slot, emptied after every document
        let pages: Vec<u32> = (0..ids.len().div_ceil(o.page_rows) as u32).collect();
        b.seq_open(0, 0, None, 0)?;
        for (c, chunk) in ids.chunks(CHUNK).enumerate() {
            let p0 = c * CHUNK;
            rec.begin_pass(chunk.iter().enumerate().map(|(t, &token)| Row { token, doc: i as u32, pos: (p0 + t) as u32 }));
            b.eval(&[Q4Entry { seq: 0, pos: p0, tokens: chunk, pages: &pages, logits: None }])?;
            rec.end_pass()?;
        }
        b.seq_close(0);
        b.release(&pages, &[0]);
        total += ids.len();
    }
    rec.flush()?;
    if let Ok(t) = &tok {
        // the text of every token recorded, for the viewers
        let m: serde_json::Map<String, serde_json::Value> =
            seen.iter().map(|&i| (i.to_string(), String::from_utf8_lossy(t.token_bytes(i)).into_owned().into())).collect();
        let p = std::path::Path::new(out).join("tokens.json");
        std::fs::write(&p, serde_json::Value::Object(m).to_string()).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let s = t0.elapsed().as_secs_f64();
    eprintln!("recorded {total} tokens in {s:.1} s ({:.0} tok/s)", total as f64 / s);
    Ok(())
}
