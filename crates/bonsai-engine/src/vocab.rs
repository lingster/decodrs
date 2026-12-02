//! GGUF metadata -> [`VocabData`] / [`Tokenizer`] + chat-template strings.
//!
//! The tokenizer family is picked from `tokenizer.ggml.model` /
//! `tokenizer.ggml.pre` by [`bonsai_tok::TokenizerKind::detect`]: `gpt2` +
//! `qwen35` (Ternary-Bonsai-2) or `gemma4` (Gemma 4, no `pre` key). For
//! Gemma 4 the tokenizer reports `add_bos() == true` (llama.cpp forces it), so
//! callers that mirror llama-server's `add_special = true` must prepend
//! `bos_id()` themselves; `Tokenizer::encode` never adds it.

use bonsai_gguf::{GgufFile, MetaArray};
use bonsai_tok::{Tokenizer, VocabData};

/// What the chat layer needs besides the tokenizer.
#[derive(Clone, Debug, Default)]
pub struct ChatMeta {
    /// `tokenizer.chat_template`.
    pub chat_template: Option<String>,
    /// Rendered text of the BOS / EOS tokens (template `bos_token` / `eos_token`).
    pub bos_token: String,
    pub eos_token: String,
}

fn opt_id(g: &GgufFile, name: &str) -> Option<u32> {
    g.meta_u32(&format!("tokenizer.ggml.{name}_token_id"))
}

/// Build [`VocabData`] from the `tokenizer.ggml.*` keys (same fields as
/// `bonsai-tok/tools/dump_vocab.py`).
pub fn vocab_from_gguf(g: &GgufFile) -> Result<VocabData, String> {
    let model = g
        .meta_str("tokenizer.ggml.model")
        .ok_or("GGUF has no tokenizer.ggml.model")?
        .to_string();
    let pre = g.meta_str("tokenizer.ggml.pre").unwrap_or("").to_string();
    let tokens = g
        .meta_str_array("tokenizer.ggml.tokens")
        .ok_or("GGUF has no tokenizer.ggml.tokens string array")?;
    // Note: the GGUF reader decodes strings lossily. Byte-level BPE vocab
    // entries are printable UTF-8 by construction, and Gemma 4's entries are
    // valid UTF-8 (raw bytes live in <0xXX> BYTE tokens), so nothing is lost
    // for either vocab (checked against the reference /tokenize).
    let token_types = match g.meta_array("tokenizer.ggml.token_type") {
        None => Vec::new(),
        Some(a) => a
            .to_i64_vec()
            .ok_or("tokenizer.ggml.token_type is not an integer array")?
            .into_iter()
            .map(|x| x as i32)
            .collect(),
    };
    let merges = match g.meta_array("tokenizer.ggml.merges") {
        None => Vec::new(),
        Some(MetaArray::Str(v)) => v.clone(),
        Some(_) => return Err("tokenizer.ggml.merges is not a string array".into()),
    };
    Ok(VocabData {
        model,
        pre,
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
    })
}

/// Tokenizer + template strings from an open GGUF.
pub fn tokenizer_from_gguf(g: &GgufFile) -> Result<(Tokenizer, ChatMeta), String> {
    let tok = Tokenizer::new(vocab_from_gguf(g)?)?;
    let piece = |id: Option<u32>| {
        id.map(|i| String::from_utf8_lossy(tok.token_bytes(i)).into_owned())
            .unwrap_or_default()
    };
    let meta = ChatMeta {
        chat_template: g.meta_str("tokenizer.chat_template").map(String::from),
        bos_token: piece(tok.bos_id()),
        eos_token: piece(tok.eos_id()),
    };
    Ok((tok, meta))
}

/// `tokenizer.ggml.suppress_tokens` (llama.cpp gives these ids a `-inf`
/// logit bias in every sampler chain): Gemma 4 has `<image|>` / `<audio|>`;
/// empty when the key is absent.
pub fn suppress_tokens(g: &GgufFile) -> Result<Vec<u32>, String> {
    match g.meta_array("tokenizer.ggml.suppress_tokens") {
        None => Ok(Vec::new()),
        Some(a) => Ok(a
            .to_i64_vec()
            .ok_or("tokenizer.ggml.suppress_tokens is not an integer array")?
            .into_iter()
            .filter_map(|x| u32::try_from(x).ok())
            .collect()),
    }
}
