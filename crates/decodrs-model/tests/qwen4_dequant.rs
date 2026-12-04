//! Gate (a) of the qwen4exp port: the host dequantisers that the CPU
//! reference decodes rows with agree with llama.cpp's gguf-py on real
//! tensors of both builds: one tensor per ggml type of each file (both
//! shards, the n-gram table included), rows at its start and inside its last
//! expert. Fixtures from `tools/qwen4_dequant_fixture.py` (gguf-py of
//! upstream llama.cpp at `/data/cache/bonsai/ref/llama.cpp-up`). Skipped
//! unless `DECODRS_QWEN4_MODEL` (general build) / `DECODRS_QWEN4_CODER_MODEL` / `DECODRS_QWEN4_35B_MODEL` (Qwen4-35B-A3B)
//! (coder build) point at the first shard.

use decodrs_model::inkling::mat::Mat;
use decodrs_model::qwen4::split::Shards;
use serde_json::Value;

fn check(env: &str, fixture: &str, want_types: &[u32]) {
    let Some(path) = std::env::var_os(env) else {
        eprintln!("{env} not set; skipping");
        return;
    };
    let s = Shards::open(std::path::Path::new(&path)).expect("open shards");
    let fx: Value = serde_json::from_str(fixture).unwrap();
    let mut types_seen = std::collections::BTreeSet::new();
    for case in fx.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (row0, rows, n_in) = (
            case["row0"].as_u64().unwrap() as usize,
            case["rows"].as_u64().unwrap() as usize,
            case["n_in"].as_u64().unwrap() as usize,
        );
        let (g, t) = s.get(name).unwrap();
        let d: Vec<usize> = t.dims.iter().map(|&x| x as usize).collect();
        let m = match d.len() {
            3 => Mat::load_experts(g, name, d[0], d[1], d[2]),
            _ => Mat::load(g, name, d[0], d[1]),
        }
        .unwrap();
        assert_eq!(m.n_in, n_in);
        assert_eq!(m.ggml_type() as u64, case["type"].as_u64().unwrap());
        types_seen.insert(m.ggml_type());
        let per = m.n_out;
        let mut w = vec![0.0f32; rows * n_in];
        for (i, row) in w.chunks_exact_mut(n_in).enumerate() {
            let r = row0 + i;
            m.expert(r / per, 1.0).decode_row(r % per, row);
        }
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
        for smp in case["samples"].as_array().unwrap() {
            let (i, v) = (smp[0].as_u64().unwrap() as usize, smp[1].as_f64().unwrap() as f32);
            assert_eq!(w[i], v, "{name} row {row0}: element {i}");
        }
        eprintln!("ok {name} rows {row0}..{} type {}", row0 + rows, m.ggml_type());
    }
    assert_eq!(types_seen.into_iter().collect::<Vec<_>>(), want_types, "every type of the file covered");
}

#[test]
fn general_build_matches_gguf_py() {
    // F32 F16 Q4_0 Q5_0 Q8_0 Q3_K Q4_K Q5_K Q6_K IQ4_NL IQ4_XS BF16 Q2_0
    let types = [0, 1, 2, 6, 8, 11, 12, 13, 14, 20, 23, 30, 42];
    check("DECODRS_QWEN4_MODEL", include_str!("fixtures/qwen4exp/dequant_general.json"), &types);
}

#[test]
fn coder_build_matches_gguf_py() {
    // F32 F16 Q8_0 Q4_K Q5_K Q6_K IQ3_XXS IQ4_NL IQ3_S IQ2_S IQ4_XS BF16 Q2_0
    let types = [0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42];
    check("DECODRS_QWEN4_CODER_MODEL", include_str!("fixtures/qwen4exp/dequant_coder.json"), &types);
}

#[test]
fn qwen4_35b_matches_gguf_py() {
    // Qwen4-35B-A3B UD-IQ4_XS: F32 F16 Q8_0 Q4_K Q5_K Q6_K IQ4_NL IQ4_XS BF16
    let types = [0, 1, 8, 12, 13, 14, 20, 23, 30];
    check("DECODRS_QWEN4_35B_MODEL", include_str!("fixtures/qwen4_35b/dequant.json"), &types);
}
