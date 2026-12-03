//! Dump GGUF metadata and the tensor directory.
//!
//! `cargo run --release -p decodrs-gguf --example gguf_dump -- model.gguf [--tensors] [--show NAME]`
//!
//! `--show NAME` dequantises one tensor and prints its range and first values.

use decodrs_gguf::{type_name, GgufFile, MetaArray, MetaValue};
use std::collections::BTreeMap;

fn preview(a: &MetaArray) -> String {
    const N: usize = 8;
    let body = match a {
        MetaArray::Str(v) => v
            .iter()
            .take(N)
            .map(|s| format!("{s:?}"))
            .collect::<Vec<_>>(),
        MetaArray::F32(v) => v.iter().take(N).map(|s| s.to_string()).collect(),
        MetaArray::F64(v) => v.iter().take(N).map(|s| s.to_string()).collect(),
        MetaArray::Array(v) => v.iter().take(N).map(|s| format!("[{}]", s.len())).collect(),
        other => other
            .to_i64_vec()
            .unwrap_or_default()
            .iter()
            .take(N)
            .map(|s| s.to_string())
            .collect(),
    };
    let more = if a.len() > N { ", ..." } else { "" };
    format!(
        "{}[{}] = [{}{}]",
        a.elem_type_name(),
        a.len(),
        body.join(", "),
        more
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: gguf_dump <file.gguf> [--tensors] [--show TENSOR_NAME]");
        std::process::exit(2);
    };
    let list_tensors = args.iter().any(|a| a == "--tensors");
    let g = GgufFile::open(std::path::Path::new(path)).expect("open gguf");

    if let Some(i) = args.iter().position(|a| a == "--show") {
        let name = args.get(i + 1).expect("--show needs a tensor name");
        let t = g
            .tensor(name)
            .unwrap_or_else(|| panic!("no tensor '{name}'"));
        let w = g.dequantize_f32(t).expect("dequantize");
        let (min, max) = w
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let rms = (w.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / w.len() as f64).sqrt();
        println!(
            "{} {} {:?}: min {min} max {max} rms {rms:.6}\nfirst values: {:?}",
            t.name,
            type_name(t.ggml_type),
            t.dims,
            &w[..w.len().min(16)]
        );
        return;
    }

    println!(
        "GGUF v{}  alignment {}  data_start {}  {} tensors",
        g.version(),
        g.alignment(),
        g.data_start(),
        g.tensors().len()
    );
    println!("--- metadata ---");
    for (k, v) in g.meta_iter() {
        match v {
            MetaValue::Array(a) => println!("{k}: {}", preview(a)),
            MetaValue::Str(s) if s.len() > 200 => {
                println!(
                    "{k}: str[{}] {:?}...",
                    s.len(),
                    s.chars().take(120).collect::<String>()
                )
            }
            other => println!("{k}: {other:?}"),
        }
    }

    println!("--- tensor types ---");
    let mut by_type: BTreeMap<u32, (usize, u64, u64)> = BTreeMap::new();
    for t in g.tensors() {
        let e = by_type.entry(t.ggml_type).or_default();
        e.0 += 1;
        e.1 += t.n_elements();
        e.2 += t.nbytes;
    }
    for (ty, (n, el, bytes)) in &by_type {
        println!(
            "type {ty:>3} {:<7} {n:>4} tensors {el:>14} elements {bytes:>12} bytes",
            type_name(*ty)
        );
    }

    if list_tensors {
        println!("--- tensors ---");
        for t in g.tensors() {
            println!(
                "{:<44} {:<7} {:?} off={} nbytes={}",
                t.name,
                type_name(t.ggml_type),
                t.dims,
                t.offset,
                t.nbytes
            );
        }
    }
}
