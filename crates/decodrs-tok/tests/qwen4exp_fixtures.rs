//! Token ids recorded from the reference (`llama_tokenize`, vocab only) for
//! Qwen3.8-Flash-Next (`tokenizer.ggml.model = gpt2`, pre `qwen35`).
//! Needs the first GGUF shard in `DECODRS_QWEN4_MODEL`; skipped otherwise.
//! The full 24,000-request differential is `tools/qwen_diff.sh`.

mod common;

use serde_json::Value;

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

#[test]
fn tokens_match_reference() {
    let Some(tok) = common::qwen4_tokenizer() else {
        eprintln!("DECODRS_QWEN4_MODEL not set; skipping");
        return;
    };
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen4exp/tokenize.json")).unwrap();
    let cases = fx["cases"].as_array().unwrap();
    assert!(cases.len() > 500);
    for (i, c) in cases.iter().enumerate() {
        let text = c["text"].as_str().unwrap();
        assert_eq!(tok.encode(text, false), ids(&c["ids"]), "case {i} parse_special=false: {text:?}");
        assert_eq!(tok.encode(text, true), ids(&c["ids_special"]), "case {i} parse_special=true: {text:?}");
        assert_eq!(tok.decode(&tok.encode(text, true)), text.as_bytes(), "case {i} round trip");
    }
}

#[test]
fn vocabulary_and_stop_tokens() {
    let Some(tok) = common::qwen4_tokenizer() else {
        return;
    };
    assert_eq!(tok.n_vocab(), 248_320);
    // add_bos_token = false: no BOS is ever prepended.
    assert!(!tok.add_bos());
    assert_eq!(tok.encode("hi", true).first().copied(), tok.token_id("hi"));
    assert_eq!(tok.bos_id(), Some(248_044));
    assert_eq!(tok.eos_id(), Some(248_046));
    // <|endoftext|>, <|im_end|>, <|fim_pad|>, <|repo_name|>, <|file_sep|>
    assert_eq!(tok.eog_ids(), &[248_044, 248_046, 248_063, 248_064, 248_065]);
    for (text, id) in [("<|im_start|>", 248_045), ("<|im_end|>", 248_046)] {
        assert_eq!(tok.token_id(text), Some(id), "{text}");
        assert_eq!(tok.encode(text, true), [id], "{text} parses as one special token");
        assert_ne!(tok.encode(text, false), [id], "{text} is plain text without parse_special");
    }
    // `<think>` / `</think>` are ordinary vocabulary entries (not control tokens): one token either way.
    for text in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
        let id = tok.token_id(text).unwrap_or_else(|| panic!("{text} missing"));
        assert_eq!(tok.encode(text, false), [id], "{text}");
        assert_eq!(tok.encode(text, true), [id], "{text}");
    }
}

/// The reference server's own `/tokenize` answers for 12 texts (empty, one
/// space, a full ChatML turn with `<think>`, a 3,069-token text, ...), and its
/// statement that no BOS is added in either `add_special` mode.
#[test]
fn server_tokenize_answers_match() {
    let Some(tok) = common::qwen4_tokenizer() else {
        return;
    };
    let fx: Value = serde_json::from_str(include_str!("fixtures/qwen4exp/reference_tokens.json")).unwrap();
    for (name, case) in fx["texts"].as_object().unwrap() {
        let text = case["text"].as_str().unwrap();
        for ps in [false, true] {
            let want = ids(&case[format!("ids_parse_special_{ps}_add_special_false")]);
            assert_eq!(tok.encode(text, ps), want, "{name} parse_special={ps}");
            assert_eq!(ids(&case[format!("ids_parse_special_{ps}_add_special_true")]), want, "{name}: no BOS added");
        }
    }
    for (text, id) in fx["special_token_ids"].as_object().unwrap() {
        assert_eq!(tok.token_id(text), Some(id[0].as_u64().unwrap() as u32), "{text}");
    }
}
