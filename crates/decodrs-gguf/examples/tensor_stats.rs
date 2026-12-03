//! Dequantise (the first rows of) a tensor and print summary statistics as
//! one JSON line, for cross-checking the dequantisers against another
//! implementation (`tools/check_dequant.py` compares with llama.cpp's gguf-py).
//!
//! `cargo run --release -p decodrs-gguf --example tensor_stats -- MODEL.gguf NAME [MAX_ROWS]`

use decodrs_gguf::GgufFile;

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(path), Some(name)) = (args.next(), args.next()) else {
        eprintln!("usage: tensor_stats MODEL.gguf NAME [MAX_ROWS]");
        std::process::exit(2);
    };
    let max_rows: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let g = GgufFile::open(std::path::Path::new(&path)).expect("open gguf");
    let t = g.tensor(&name).unwrap_or_else(|| panic!("no tensor {name}"));
    let n_in = t.dims[0] as usize;
    let rows = (t.n_elements() as usize / n_in).min(max_rows);
    let w = g.dequantize_rows_f32(t, 0, rows).expect("dequantise");
    let (mut sum, mut sumsq, mut min, mut max) = (0f64, 0f64, f32::INFINITY, f32::NEG_INFINITY);
    for &v in &w {
        sum += v as f64;
        sumsq += (v as f64) * (v as f64);
        min = min.min(v);
        max = max.max(v);
    }
    // samples at a fixed pseudo-random set of indices
    let mut idx = 12345u64;
    let samples: Vec<String> = (0..32)
        .map(|_| {
            idx = idx.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let i = ((idx >> 33) as usize) % w.len();
            format!("[{i}, {:e}]", w[i])
        })
        .collect();
    println!(
        "{{\"name\": \"{name}\", \"type\": {}, \"offset\": {}, \"n_in\": {n_in}, \"rows\": {rows}, \"n\": {}, \"sum\": {sum:e}, \"sumsq\": {sumsq:e}, \"min\": {min:e}, \"max\": {max:e}, \"samples\": [{}]}}",
        t.ggml_type,
        g.data_start() + t.offset,
        w.len(),
        samples.join(", ")
    );
}
