//! Gate (a) of the Inkling-2 port: the host dequantisers that the CPU
//! reference decodes rows with (Q8_0, NVFP4 = ggml type 40, BF16) agree with
//! llama.cpp's gguf-py on real tensors of the file.
//!
//! The reference numbers in `fixtures/inkling2/dequant.json` were produced by
//! `tools/inkling_dequant_fixture.py` (gguf-py from upstream llama.cpp at
//! `/data/cache/bonsai/ref/llama.cpp-up`). Skipped unless
//! `DECODRS_INKLING_MODEL` points at `Inkling-2-Mini-UD-Q4_K_XL.gguf`.

use std::sync::Arc;

use decodrs_gguf::GgufFile;
use decodrs_model::inkling::mat::Mat;
use serde_json::Value;

#[test]
fn dequantisers_match_gguf_py() {
    let Some(path) = std::env::var_os("DECODRS_INKLING_MODEL") else {
        eprintln!("DECODRS_INKLING_MODEL not set; skipping");
        return;
    };
    let g = Arc::new(GgufFile::open(std::path::Path::new(&path)).expect("open"));
    let fx: Value = serde_json::from_str(include_str!("fixtures/inkling2/dequant.json")).unwrap();
    let mut types_seen = std::collections::BTreeSet::new();
    for case in fx.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (row0, rows, n_in) = (
            case["row0"].as_u64().unwrap() as usize,
            case["rows"].as_u64().unwrap() as usize,
            case["n_in"].as_u64().unwrap() as usize,
        );
        // decoded by the forward pass's own row decoder; expert tensors expert by expert
        let d: Vec<usize> = g.tensor(name).unwrap().dims.iter().map(|&x| x as usize).collect();
        let m = match d.len() {
            3 => Mat::load_experts(&g, name, d[0], d[1], d[2]),
            _ => Mat::load(&g, name, d[0], d[1]),
        }
        .unwrap();
        assert_eq!(m.n_in, n_in);
        let per = m.n_out;
        let mut w = vec![0.0f32; rows * n_in];
        for (i, row) in w.chunks_exact_mut(n_in).enumerate() {
            let r = row0 + i;
            m.expert(r / per, 1.0).decode_row(r % per, row);
        }
        assert_eq!(m.ggml_type() as u64, case["type"].as_u64().unwrap());
        types_seen.insert(m.ggml_type());
        let (mut sum, mut sumsq) = (0f64, 0f64);
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in &w {
            sum += v as f64;
            sumsq += (v as f64) * (v as f64);
            min = min.min(v);
            max = max.max(v);
        }
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * b.abs().max(1.0);
        assert!(close(sum, case["sum"].as_f64().unwrap()), "{name} row {row0}: sum {sum} vs {}", case["sum"]);
        assert!(close(sumsq, case["sumsq"].as_f64().unwrap()), "{name} row {row0}: sumsq");
        assert_eq!(min as f64, case["min"].as_f64().unwrap() as f32 as f64, "{name}: min");
        assert_eq!(max as f64, case["max"].as_f64().unwrap() as f32 as f64, "{name}: max");
        for s in case["samples"].as_array().unwrap() {
            let (i, v) = (s[0].as_u64().unwrap() as usize, s[1].as_f64().unwrap() as f32);
            assert_eq!(w[i], v, "{name} row {row0}: element {i}");
        }
        eprintln!("ok {name} rows {row0}..{} type {}", row0 + rows, m.ggml_type());
    }
    assert_eq!(types_seen.into_iter().collect::<Vec<_>>(), vec![8, 30, 40], "Q8_0, BF16 and NVFP4 all covered");
}
