//! Shared helpers for the Gemma 4 tokenizer tests.
#![allow(dead_code)]

use bonsai_gguf::{GgufFile, MetaArray};
use bonsai_tok::{Tokenizer, VocabData};

/// `VocabData` straight from a GGUF (same mapping as
/// `bonsai-engine/src/vocab.rs::vocab_from_gguf`, which cannot be used here
/// without a dependency cycle).
pub fn vocab_from_gguf(path: &str) -> VocabData {
    let g = GgufFile::open(std::path::Path::new(path)).expect("open GGUF");
    let id = |name: &str| g.meta_u32(&format!("tokenizer.ggml.{name}_token_id"));
    VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap().to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or("").to_string(),
        tokens: g
            .meta_str_array("tokenizer.ggml.tokens")
            .unwrap()
            .iter()
            .map(|t| t.as_bytes().to_vec())
            .collect(),
        token_types: g
            .meta_array("tokenizer.ggml.token_type")
            .map(|a| {
                a.to_i64_vec()
                    .unwrap()
                    .into_iter()
                    .map(|x| x as i32)
                    .collect()
            })
            .unwrap_or_default(),
        merges: match g.meta_array("tokenizer.ggml.merges") {
            Some(MetaArray::Str(v)) => v.clone(),
            _ => Vec::new(),
        },
        bos_id: id("bos"),
        eos_id: id("eos"),
        eot_id: id("eot"),
        eom_id: id("eom"),
        pad_id: id("padding"),
        fim_pad_id: id("fim_pad"),
        fim_rep_id: id("fim_rep"),
        fim_sep_id: id("fim_sep"),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}

/// The Gemma 4 tokenizer from `GEMMA_MODEL=<gemma-4-*.gguf>`, if set.
pub fn gemma() -> Option<Tokenizer> {
    let path = std::env::var("GEMMA_MODEL").ok()?;
    Some(Tokenizer::new(vocab_from_gguf(&path)).expect("tokenizer"))
}

pub struct Case {
    pub text: String,
    pub parse_special: bool,
    pub ids: Vec<u32>,
}

pub fn load_cases(json: &str) -> Vec<Case> {
    let v: serde_json::Value = serde_json::from_str(json).expect("fixture JSON");
    v.as_array()
        .expect("array")
        .iter()
        .map(|c| Case {
            text: c["text"].as_str().unwrap().to_string(),
            parse_special: c["parse_special"].as_bool().unwrap(),
            ids: c["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect(),
        })
        .collect()
}

/// Run every case; returns (passed, failure descriptions).
pub fn check(tok: &Tokenizer, cases: &[Case]) -> (usize, Vec<String>) {
    let mut ok = 0;
    let mut fails = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let ours = tok.encode(&c.text, c.parse_special);
        if ours == c.ids {
            ok += 1;
        } else {
            let k = ours.iter().zip(&c.ids).take_while(|(a, b)| a == b).count();
            let show: String = c.text.chars().take(80).collect();
            fails.push(format!(
                "case {i} (parse_special={}): {} vs {} ids, first diff at {k}: ours {:?} oracle {:?}; text {show:?}",
                c.parse_special,
                ours.len(),
                c.ids.len(),
                &ours[k..(k + 5).min(ours.len())],
                &c.ids[k..(k + 5).min(c.ids.len())],
            ));
        }
    }
    (ok, fails)
}
