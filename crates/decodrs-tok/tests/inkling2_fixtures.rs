//! Token ids recorded from the reference llama-server `/tokenize`
//! (`tests/fixtures/inkling2/tokens.json`). Needs the Inkling 2 GGUF in
//! `DECODRS_INKLING_MODEL`; skipped otherwise.

mod common;

use serde_json::Value;

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn tokens_match_reference() {
    let Some(tok) = common::inkling_tokenizer() else {
        eprintln!("DECODRS_INKLING_MODEL not set; skipping");
        return;
    };
    let fx: Value = serde_json::from_str(include_str!("fixtures/inkling2/tokens.json")).unwrap();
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
    assert_eq!(tok.bos_id(), None);
    assert_eq!(tok.eos_id(), Some(200006));
    assert_eq!(tok.eog_ids(), &[199999, 200006]);
    for (text, id) in fx["special_token_ids"].as_object().unwrap() {
        assert_eq!(tok.token_id(text), Some(id[0].as_u64().unwrap() as u32), "{text}");
    }
}
