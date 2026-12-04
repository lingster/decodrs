//! Shared by the integration tests and `examples/tokcheck.rs`: build a
//! [`Tokenizer`] from a GGUF (path in `DECODRS_INKLING_MODEL`) or from a
//! `BTOKDUMP1` vocab dump.
#![allow(dead_code)]

use decodrs_gguf::{GgufFile, MetaArray};
use decodrs_tok::{Tokenizer, VocabData};

fn opt_id(g: &GgufFile, name: &str) -> Option<u32> {
    g.meta_u32(&format!("tokenizer.ggml.{name}_token_id"))
}

/// Same field mapping as `decodrs_engine::vocab::vocab_from_gguf`.
pub fn vocab_from_gguf(g: &GgufFile) -> VocabData {
    let tokens = g.meta_str_array("tokenizer.ggml.tokens").expect("tokens");
    let token_types = g
        .meta_array("tokenizer.ggml.token_type")
        .and_then(|a| a.to_i64_vec())
        .unwrap_or_default()
        .into_iter()
        .map(|x| x as i32)
        .collect();
    let merges = match g.meta_array("tokenizer.ggml.merges") {
        Some(MetaArray::Str(v)) => v.clone(),
        _ => Vec::new(),
    };
    VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or("").to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or("").to_string(),
        tokens: tokens.iter().map(|t| t.as_bytes().to_vec()).collect(),
        token_types,
        merges,
        bos_id: opt_id(g, "bos"),
        eos_id: opt_id(g, "eos"),
        eot_id: opt_id(g, "eot"),
        eom_id: opt_id(g, "eom"),
        pad_id: opt_id(g, "padding"),
        fim_pad_id: opt_id(g, "fim_pad"),
        fim_rep_id: opt_id(g, "fim_rep"),
        fim_sep_id: opt_id(g, "fim_sep"),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}

/// `*.gguf` -> read its tokenizer keys; anything else -> `BTOKDUMP1` dump.
pub fn load_tokenizer(path: &str) -> Tokenizer {
    let data = if path.ends_with(".gguf") {
        let g = GgufFile::open(std::path::Path::new(path)).expect("open gguf");
        vocab_from_gguf(&g)
    } else {
        VocabData::load_dump(path).expect("load dump")
    };
    Tokenizer::new(data).expect("tokenizer")
}

/// The Inkling 2 tokenizer when `DECODRS_INKLING_MODEL` is set.
pub fn inkling_tokenizer() -> Option<Tokenizer> {
    let path = std::env::var("DECODRS_INKLING_MODEL").ok()?;
    Some(load_tokenizer(&path))
}

/// The Qwen3.8-Flash-Next tokenizer when `DECODRS_QWEN4_MODEL` (first shard) is set.
/// Opening the shard maps the file but reads only the header and metadata.
pub fn qwen4_tokenizer() -> Option<Tokenizer> {
    let path = std::env::var("DECODRS_QWEN4_MODEL").ok()?;
    Some(load_tokenizer(&path))
}

/// Qwen4-35B-A3B (`DECODRS_QWEN4_35B_MODEL`, pre-tokenizer `qwen4`).
pub fn qwen4_35b_tokenizer() -> Option<Tokenizer> {
    let path = std::env::var("DECODRS_QWEN4_35B_MODEL").ok()?;
    Some(load_tokenizer(&path))
}
