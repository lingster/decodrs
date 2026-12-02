//! Gemma 4 tokenizer vs the reference llama-server `/tokenize`, on a committed
//! subset (`fixtures/gemma4_mini.json`, built by `tools/gemma4_mini_fixture.py`):
//! 60 oracle cases plus the slice of the 262k vocab / 515k merges they can reach.
//! Runs without the model file. Also: decode round trips and special ids.

mod common;

use bonsai_tok::{Tokenizer, TokenizerKind, VocabData};
use serde_json::Value;

fn mini() -> (Tokenizer, Vec<common::Case>) {
    let v: Value = serde_json::from_str(include_str!("fixtures/gemma4_mini.json")).unwrap();
    let n = v["n_vocab"].as_u64().unwrap() as usize;
    let mut tokens = vec![Vec::new(); n]; // absent ids become "[EMPTY_i]" NORMAL tokens
    let mut token_types = vec![1; n];
    for (id, tt) in v["tokens"].as_object().unwrap() {
        let id: usize = id.parse().unwrap();
        tokens[id] = tt[0].as_str().unwrap().as_bytes().to_vec();
        token_types[id] = tt[1].as_i64().unwrap() as i32;
    }
    let merges = v["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_str().unwrap().to_string())
        .collect();
    let tok = Tokenizer::new(VocabData {
        model: v["model"].as_str().unwrap().into(),
        pre: String::new(),
        tokens,
        token_types,
        merges,
        bos_id: v["bos_id"].as_u64().map(|x| x as u32),
        eos_id: v["eos_id"].as_u64().map(|x| x as u32),
        add_bos: v["add_bos"].as_bool().unwrap_or(false),
        ..Default::default()
    })
    .unwrap();
    let cases = common::load_cases(&v["cases"].to_string());
    (tok, cases)
}

#[test]
fn gemma4_mini_fixture() {
    let (tok, cases) = mini();
    assert_eq!(tok.kind(), TokenizerKind::Gemma4);
    let (ok, fails) = common::check(&tok, &cases);
    eprintln!("gemma4 mini parity: {ok}/{} cases identical", cases.len());
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn gemma4_decode_round_trip() {
    let (tok, cases) = mini();
    for c in &cases {
        if c.text.contains('\u{2581}') {
            // a literal U+2581 in the input is indistinguishable from an
            // escaped space and decodes as ' ' (same as llama.cpp)
            let want = c.text.replace('\u{2581}', " ");
            assert_eq!(String::from_utf8(tok.decode(&c.ids)).unwrap(), want);
            continue;
        }
        // every case text survives encode -> decode (pieces concatenated, as
        // llama-server /detokenize does), with and without special parsing
        assert_eq!(
            String::from_utf8(tok.decode(&c.ids)).unwrap(),
            c.text,
            "parse_special={}",
            c.parse_special
        );
    }
}

#[test]
fn gemma4_special_ids() {
    let (tok, _) = mini();
    assert_eq!(tok.n_vocab(), 262144);
    assert_eq!(tok.bos_id(), Some(2));
    assert_eq!(tok.eos_id(), Some(1));
    assert!(tok.add_bos()); // forced on for gemma4, like llama.cpp
    assert_eq!(tok.eot_id(), None);
    // EOG: <eos>, <|tool_response>, <turn|>; "</s>" removed by the gemma4 workaround
    assert_eq!(tok.eog_ids(), &[1, 50, 106]);
    for (t, id) in [
        ("<|turn>", 105),
        ("<turn|>", 106),
        ("<|channel>", 100),
        ("<channel|>", 101),
        ("<|tool_call>", 48),
        ("<tool_call|>", 49),
        ("<|\"|>", 52),
        ("<|think|>", 98),
    ] {
        assert_eq!(tok.token_id(t), Some(id), "{t}");
        assert_eq!(tok.token_bytes(id), t.as_bytes());
    }
    assert!(tok.is_control(105) && !tok.is_control(100)); // <|channel> is USER_DEFINED
    assert_eq!(tok.token_bytes(248), b"\n"); // <0x0A> BYTE token -> raw byte
                                             // NORMAL tokens un-escape U+2581 to a space
    let id = tok.token_id("\u{2581}\u{2581}").unwrap();
    assert_eq!(tok.token_bytes(id), b"  ");
    // a CONTROL token is literal text unless parse_special
    assert_eq!(tok.encode("<|turn>", true), vec![105]);
    assert_ne!(tok.encode("<|turn>", false), vec![105]);
    // generation-time rendering: CONTROL pieces vanish without `special`
    assert_eq!(tok.token_piece(98, false), b""); // <|think|>
    assert_eq!(tok.token_piece(98, true), b"<|think|>");
    assert_eq!(tok.token_piece(100, false), b"<|channel>"); // USER_DEFINED
                                                            // USER_DEFINED tokens are always recognised
    assert_eq!(tok.encode("<|channel>", false), vec![100]);
}

#[test]
fn gemma4_streaming_split_utf8() {
    // byte-fallback tokens split a code point across tokens; the existing
    // per-token byte API carries the partial UTF-8 (bonsai_chat::Utf8Decoder
    // reassembles it), so the concatenation is still the original text
    let (tok, cases) = mini();
    let mut saw_split = false;
    for c in cases.iter().filter(|c| !c.text.contains('\u{2581}')) {
        for &id in &c.ids {
            if std::str::from_utf8(tok.token_bytes(id)).is_err() {
                saw_split = true;
            }
        }
        let bytes: Vec<u8> = c
            .ids
            .iter()
            .flat_map(|&i| tok.token_bytes(i).to_vec())
            .collect();
        assert_eq!(bytes, c.text.as_bytes());
    }
    assert!(
        saw_split,
        "fixture should contain a code point split into <0xXX> tokens"
    );
}
