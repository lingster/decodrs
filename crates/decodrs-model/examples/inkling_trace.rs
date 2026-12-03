//! Dump every trace checkpoint of the Inkling-2 CPU reference for a prompt,
//! one raw little-endian f32 file per tensor (`NAME-SLOT.f32`, token-major),
//! named like upstream's `cb()` names so they can be compared with
//! `llama-eval-callback` output (`tools/inkling_cb_compare.py`).
//!
//! `cargo run --release -p decodrs-model --example inkling_trace -- MODEL.gguf OUT_DIR [--ggml-cpu] ID [ID ...]`
//!
//! `--ggml-cpu` rounds like ggml's CPU backend ([`Numerics::GgmlCpu`]), for `-ngl 0` dumps.

use std::io::Write;

use decodrs_model::inkling::{InklingModel, Numerics, TraceItem};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (path, out) = (&args[0], std::path::PathBuf::from(&args[1]));
    let emulate = args.iter().any(|a| a == "--ggml-cpu");
    let ids: Vec<u32> = args[2..].iter().filter(|a| *a != "--ggml-cpu").map(|a| a.parse().expect("token id")).collect();
    std::fs::create_dir_all(&out).unwrap();
    let numerics = if emulate { Numerics::GgmlCpu } else { Numerics::Exact };
    let model = InklingModel::load_with(path, numerics).expect("load");
    let mut st = model.new_state();
    let mut cb = |t: TraceItem<'_>| {
        let name = match t.slot {
            Some(s) => format!("{}-{s}", t.name),
            None => t.name.to_string(),
        };
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(out.join(format!("{name}.f32"))).unwrap();
        let bytes: Vec<u8> = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        f.write_all(&bytes).unwrap();
    };
    let logits = model.eval_traced(&mut st, &ids, Some(&mut cb));
    let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
    eprintln!("argmax {best}");
}
