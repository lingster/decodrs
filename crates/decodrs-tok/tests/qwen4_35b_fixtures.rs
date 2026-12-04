//! Qwen4-35B-A3B's tokenizer (`tokenizer.ggml.pre = qwen4`: the Qwen3.5
//! matcher with `ignore_merges`, as upstream llama.cpp 1579b02 defines it)
//! against the reference server's own `/tokenize` answers for 12 texts
//! (`fixtures/qwen4_35b/reference_tokens.json`, from the reference agent's
//! run; the same ids with and without the old `qwen35` override). Needs
//! `DECODRS_QWEN4_35B_MODEL`; skipped otherwise. The 6,000-request
//! differential against the new upstream's vocab-only `ref_tokenize`
//! (corpus of `tools/qwen_corpus.py`, parse_special off and on) had 0
//! mismatches (2026-12-04).

mod common;

use serde_json::Value;

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn server_tokenize_answers_match() {
    let Some(tok) = common::qwen4_35b_tokenizer() else {
        eprintln!("DECODRS_QWEN4_35B_MODEL not set; skipping");
        return;
    };
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen4_35b/reference_tokens.json")).unwrap();
    let mut n = 0;
    for (name, case) in fx["texts"].as_object().unwrap() {
        let text = case["text"].as_str().unwrap();
        for ps in [false, true] {
            let want = ids(&case[format!("ids_parse_special_{ps}_add_special_false")]);
            assert_eq!(tok.encode(text, ps), want, "{name} parse_special={ps}");
            assert_eq!(ids(&case[format!("ids_parse_special_{ps}_add_special_true")]), want, "{name}: no BOS added");
            n += 1;
        }
    }
    for (text, id) in fx["special_token_ids"].as_object().unwrap() {
        assert_eq!(tok.token_id(text), Some(id[0].as_u64().unwrap() as u32), "{text}");
    }
    assert!(n >= 24);
}
