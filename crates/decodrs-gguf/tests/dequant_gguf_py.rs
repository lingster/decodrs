//! Every host dequantiser added for qwen4exp (Q2_0, Q4_0, Q5_0, IQ4_NL,
//! Q3_K, Q5_K, IQ4_XS, IQ2_S, IQ3_XXS, IQ3_S) equals llama.cpp's gguf-py
//! bit for bit on random blocks. The fixture is made by
//! `tools/dequant_random_fixture.py` (gguf-py of upstream llama.cpp); the
//! same decoders are checked on real tensors of both qwen4exp builds by
//! `crates/decodrs-model/tests/qwen4_dequant.rs`.

use decodrs_gguf::{dequant, type_block, type_name};
use serde_json::Value;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn random_blocks_match_gguf_py() {
    let fx: Value = serde_json::from_str(include_str!("fixtures/dequant_random.json")).unwrap();
    let mut n = 0;
    for case in fx.as_array().unwrap() {
        let ty = case["type"].as_u64().unwrap() as u32;
        let bytes = unhex(case["bytes"].as_str().unwrap());
        let want: Vec<f32> = case["values"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let (blk, nb) = type_block(ty).unwrap();
        assert_eq!(bytes.len() as u64 / nb * blk, want.len() as u64);
        let mut got = vec![f32::NAN; want.len()];
        assert!(dequant::dequantize(ty, &bytes, &mut got));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits() & 0x7fff_ffff, w.to_bits() & 0x7fff_ffff, "{} element {i}: {g} vs {w}", type_name(ty));
            assert!(*g == *w, "{} element {i}: {g} vs {w}", type_name(ty));
        }
        n += 1;
    }
    assert_eq!(n, 10);
}
