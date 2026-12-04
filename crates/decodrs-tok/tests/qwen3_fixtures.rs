//! Qwen3-0.6B token ids recorded from the reference llama-server `/tokenize`
//! (`tests/fixtures/qwen3/tokens.json`, pre-tokenizer `qwen2`). Needs a
//! Qwen3 GGUF in `DECODRS_QWEN3_MODEL`; skipped otherwise.

mod common;

use decodrs_gguf::GgufFile;
use decodrs_tok::Tokenizer;
use serde_json::Value;

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn tokens_match_reference() {
    let Ok(path) = std::env::var("DECODRS_QWEN3_MODEL") else {
        eprintln!("DECODRS_QWEN3_MODEL not set; skipping");
        return;
    };
    let g = GgufFile::open(std::path::Path::new(&path)).unwrap();
    let tok = Tokenizer::new(common::vocab_from_gguf(&g)).unwrap();
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen3/tokens.json")).unwrap();
    for (name, case) in fx["texts"].as_object().unwrap() {
        let text = case["text"].as_str().unwrap();
        for ps in [false, true] {
            let want = ids(&case[format!("ids_parse_special_{ps}_add_special_false")]);
            assert_eq!(tok.encode(text, ps), want, "{name} parse_special={ps}");
            // no BOS in either add_special mode
            assert_eq!(ids(&case[format!("ids_parse_special_{ps}_add_special_true")]), want, "{name} add_special");
        }
    }
    assert!(!tok.add_bos());
    assert_eq!(tok.eos_id(), Some(151645));
    for (text, id) in fx["special_token_ids"].as_object().unwrap() {
        assert_eq!(tok.token_id(text), Some(id[0].as_u64().unwrap() as u32), "{text}");
    }
    eprintln!("eog ids: {:?}", tok.eog_ids());
}
