//! BPE tokenizers bit-exact with the llama.cpp fork's `llama_vocab`
//! (tokenize / token_to_piece / EOG set), for two vocab kinds:
//!
//! * [`TokenizerKind::Qwen35`]: `tokenizer.ggml.model = gpt2`, `pre = qwen35`
//!   (Ternary-Bonsai-2 / Qwen3.5). Byte-level (GPT-2 byte encoding) BPE.
//! * [`TokenizerKind::Gemma4`]: `tokenizer.ggml.model = gemma4` (Gemma 4).
//!   SPM-style BPE on raw UTF-8: spaces are escaped to `▁` (U+2581), the text
//!   is split only into runs of `\n` / non-`\n`, an all-newline run that is a
//!   vocab token is taken whole, everything else is merged char by char;
//!   symbols left outside the vocab fall back to `<0xXX>` byte tokens.
//!   Decoding un-escapes `▁` to a space; BYTE tokens yield their raw byte.
//!
//! Pipeline (mirrors `llama_vocab::impl::tokenize`, BPE branch):
//! 1. special-token partitioning (`tokenizer_st_partition`): CONTROL and
//!    USER_DEFINED tokens are cut out of the text, longest first; CONTROL ones
//!    only when `parse_special` is true, USER_DEFINED ones always.
//! 2. pre-tokenization of each remaining text fragment (`pretok`; Gemma 4:
//!    whitespace escaping + newline split).
//! 3. ranked-merge BPE per word (cached per word).

mod dump;
mod pretok;
mod unicode;
mod unicode_data;

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;

/// Tokenizer metadata, straight from GGUF `tokenizer.*` keys.
#[derive(Clone, Debug, Default)]
pub struct VocabData {
    /// `tokenizer.ggml.model` ("gpt2" or "gemma4")
    pub model: String,
    /// `tokenizer.ggml.pre` ("qwen35" for gpt2; absent / "gemma4" for gemma4)
    pub pre: String,
    /// `tokenizer.ggml.tokens`
    pub tokens: Vec<Vec<u8>>,
    /// `tokenizer.ggml.token_type` (empty = all NORMAL)
    pub token_types: Vec<i32>,
    /// `tokenizer.ggml.merges`
    pub merges: Vec<String>,
    /// `tokenizer.ggml.bos_token_id`
    pub bos_id: Option<u32>,
    /// `tokenizer.ggml.eos_token_id`
    pub eos_id: Option<u32>,
    /// `tokenizer.ggml.eot_token_id` (absent for this model; auto-detected)
    pub eot_id: Option<u32>,
    /// `tokenizer.ggml.eom_token_id`
    pub eom_id: Option<u32>,
    /// `tokenizer.ggml.padding_token_id`
    pub pad_id: Option<u32>,
    /// `tokenizer.ggml.fim_pad_token_id` (auto-detected from text if absent)
    pub fim_pad_id: Option<u32>,
    /// `tokenizer.ggml.fim_rep_token_id` (auto-detected from text if absent)
    pub fim_rep_id: Option<u32>,
    /// `tokenizer.ggml.fim_sep_token_id` (auto-detected from text if absent)
    pub fim_sep_id: Option<u32>,
    /// `tokenizer.ggml.add_bos_token` (absent => false for gpt2-type BPE;
    /// forced to true for gemma4, like llama.cpp)
    pub add_bos: bool,
}

impl VocabData {
    /// Load a dump written by `tools/dump_vocab.py` (format `BTOKDUMP1`).
    pub fn load_dump(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        dump::load(path.as_ref())
    }
}

// llama_token_attr bits
const ATTR_UNKNOWN: u32 = 1 << 0;
const ATTR_UNUSED: u32 = 1 << 1;
const ATTR_NORMAL: u32 = 1 << 2;
const ATTR_CONTROL: u32 = 1 << 3;
const ATTR_USER_DEFINED: u32 = 1 << 4;
const ATTR_BYTE: u32 = 1 << 5;

const WORD_CACHE_MAX: usize = 1 << 20;

#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        for &b in chunks.remainder() {
            self.add(b as u64);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}
impl FxHasher {
    #[inline]
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Which tokenizer family a vocab belongs to (chosen from GGUF metadata).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    /// `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen35`.
    Qwen35,
    /// `tokenizer.ggml.model = gemma4` (no / `gemma4` pre-tokenizer).
    Gemma4,
}

impl TokenizerKind {
    /// Pick the kind from `tokenizer.ggml.model` / `tokenizer.ggml.pre`.
    pub fn detect(model: &str, pre: &str) -> Result<Self, String> {
        match (model, pre) {
            ("gpt2", "qwen35") => Ok(Self::Qwen35),
            ("gpt2", other) => Err(format!(
                "unsupported pre-tokenizer '{other}' (only qwen35 is implemented)"
            )),
            ("gemma4", "" | "gemma4") => Ok(Self::Gemma4),
            ("gemma4", other) => Err(format!(
                "unsupported pre-tokenizer '{other}' for tokenizer model gemma4"
            )),
            (other, _) => Err(format!(
                "unsupported tokenizer model '{other}' (expected gpt2 or gemma4)"
            )),
        }
    }
}

/// Symbol id for a character that is neither a vocab token nor a merge string
/// (it can never take part in a merge).
const NO_SYM: u32 = u32::MAX;
/// `▁` (U+2581), the escaped space of SPM-style vocabs.
const SPM_SPACE: &[u8] = "\u{2581}".as_bytes();

pub struct Tokenizer {
    kind: TokenizerKind,
    /// raw GGUF token texts
    texts: Vec<Vec<u8>>,
    attrs: Vec<u32>,
    /// rendered pieces (token_to_piece with special=true), concatenated
    piece_buf: Vec<u8>,
    piece_off: Vec<u32>,
    token_to_id: FxMap<Vec<u8>, u32>,
    /// symbol interning: ids < n_vocab are vocab tokens, others are merge
    /// strings that are not in the vocab
    n_syms: u32,
    /// (left sym, right sym) -> (rank, merged sym)
    merges: FxMap<(u32, u32), (u32, u32)>,
    /// sym id of the byte-encoded form of each raw byte
    byte_sym: [u32; 256],
    /// fallback token per raw byte when a final symbol is not in the vocab
    /// (Qwen35: the byte-encoded char's token; Gemma4: the `<0xXX>` token)
    byte_fallback: Vec<Vec<u32>>,
    /// Gemma4: interned merge strings that are not vocab tokens (needed at
    /// encode time to look up initial char symbols); empty for Qwen35
    extra_syms: FxMap<Vec<u8>, u32>,
    /// special tokens for partitioning, longest text first
    special_cache: Vec<u32>,
    eog: Vec<u32>,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    eot_id: Option<u32>,
    add_bos: bool,
    word_cache: Mutex<FxMap<Vec<u8>, Vec<u32>>>,
}

#[derive(Clone, Copy)]
struct Sym {
    start: u32,
    n: u32,
    prev: i32,
    next: i32,
    sym: u32,
}

impl Tokenizer {
    pub fn new(v: VocabData) -> Result<Self, String> {
        let kind = TokenizerKind::detect(&v.model, &v.pre)?;
        let n = v.tokens.len();
        if n == 0 || n >= i32::MAX as usize {
            return Err("empty or oversized vocab".into());
        }
        if !v.token_types.is_empty() && v.token_types.len() < n {
            return Err(format!(
                "token_type has {} entries < {} tokens",
                v.token_types.len(),
                n
            ));
        }

        // --- tokens, attrs (llama_vocab::impl::load) ---
        let mut texts = v.tokens;
        let mut token_to_id: FxMap<Vec<u8>, u32> = FxMap::default();
        token_to_id.reserve(n);
        let mut attrs = vec![ATTR_NORMAL; n];
        for (i, t) in texts.iter_mut().enumerate() {
            if t.is_empty() {
                *t = format!("[EMPTY_{i}]").into_bytes();
            }
            if token_to_id.insert(t.clone(), i as u32).is_some() {
                // llama.cpp asserts id_to_token.size() == token_to_id.size()
                return Err(format!("duplicate token text at id {i}"));
            }
            if !v.token_types.is_empty() {
                attrs[i] = match v.token_types[i] {
                    2 => ATTR_UNKNOWN,
                    5 => ATTR_UNUSED,
                    1 => ATTR_NORMAL,
                    3 => ATTR_CONTROL,
                    4 => ATTR_USER_DEFINED,
                    6 => ATTR_BYTE,
                    _ => 0, // UNDEFINED
                };
            }
        }
        let tid = |s: &str| token_to_id.get(s.as_bytes()).copied();
        let valid = |id: Option<u32>| id.filter(|&x| (x as usize) < n);

        // --- special ids: gpt2 defaults bos = eos = 11 (gemma4: none), then
        // GGUF overrides ---
        let default11 = if 11 < n && kind == TokenizerKind::Qwen35 {
            Some(11)
        } else {
            None
        };
        let bos_id = valid(v.bos_id).or(default11);
        let eos_id = valid(v.eos_id).or(default11);
        let mut eot_id = valid(v.eot_id);
        let eom_id = valid(v.eom_id);
        let mut fim_pad = valid(v.fim_pad_id);
        let mut fim_rep = valid(v.fim_rep_id);
        let mut fim_sep = valid(v.fim_sep_id);
        let _ = v.pad_id;

        // auto-detect by text. llama.cpp walks an unordered_map, so the pick
        // among several candidates depends on hash order; we use list order,
        // which agrees with libstdc++ for this vocab (<|im_end|> before
        // <|endoftext|>; verified with a std::unordered_map replica).
        let mark_control = |attrs: &mut Vec<u32>, id: u32| attrs[id as usize] |= ATTR_CONTROL;
        let detect = |cur: &mut Option<u32>, cands: &[&str], attrs: &mut Vec<u32>| {
            if cur.is_none() {
                if let Some(id) = cands.iter().find_map(|c| tid(c)) {
                    *cur = Some(id);
                    mark_control(attrs, id);
                }
            }
        };
        detect(
            &mut eot_id,
            &[
                "<|eot_id|>",
                "<|im_end|>",
                "<|end|>",
                "<end_of_turn>",
                "<|endoftext|>",
                "<|end_of_text|>",
                "<EOT>",
                "_<EOT>",
                "[EOT]",
                "<｜end▁of▁sentence｜>",
                "<end_of_utterance>",
            ],
            &mut attrs,
        );
        let mut eom_id = eom_id;
        detect(&mut eom_id, &["<|eom_id|>"], &mut attrs);
        // FIM pre/suf/mid only matter for the CONTROL attr they may add
        let (mut fp, mut fs, mut fm) = (None, None, None);
        detect(
            &mut fp,
            &[
                "<|fim_prefix|>",
                "<fim-prefix>",
                "<fim_prefix>",
                "<｜fim▁begin｜>",
                "<PRE>",
                "▁<PRE>",
                "<|code_prefix|>",
                "<|prefix|>",
            ],
            &mut attrs,
        );
        detect(
            &mut fs,
            &[
                "<|fim_suffix|>",
                "<fim-suffix>",
                "<fim_suffix>",
                "<｜fim▁hole｜>",
                "<SUF>",
                "▁<SUF>",
                "<|code_suffix|>",
                "<|suffix|>",
            ],
            &mut attrs,
        );
        detect(
            &mut fm,
            &[
                "<|fim_middle|>",
                "<fim-middle>",
                "<fim_middle>",
                "<｜fim▁end｜>",
                "<MID>",
                "▁<MID>",
                "<|code_middle|>",
                "<|middle|>",
            ],
            &mut attrs,
        );
        detect(
            &mut fim_pad,
            &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
            &mut attrs,
        );
        detect(
            &mut fim_rep,
            &[
                "<|fim_repo|>",
                "<|repo_name|>",
                "<fim-repo>",
                "<REPO>",
                "<reponame>",
            ],
            &mut attrs,
        );
        detect(&mut fim_sep, &["<|file_sep|>"], &mut attrs);

        // --- EOG set ---
        let mut eog: Vec<u32> = Vec::new();
        let add_eog = |eog: &mut Vec<u32>, id: Option<u32>| {
            if let Some(id) = id {
                if !eog.contains(&id) {
                    eog.push(id);
                }
            }
        };
        add_eog(&mut eog, fim_pad);
        add_eog(&mut eog, fim_rep);
        add_eog(&mut eog, fim_sep);
        for t in [
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<|return|>",
            "<|call|>",
            "<|flush|>",
            "<|calls|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "</s>",
            "<|eom_id|>",
            "<EOT>",
            "_<EOT>",
            "[EOT]",
            "[EOS]",
            "<|end_of_text|>",
            "<end_of_utterance>",
            "<eos>",
            "<turn|>",
            "<|tool_response>",
            "<｜end▁of▁sentence｜>",
            "[e~[",
        ] {
            if let Some(id) = tid(t) {
                add_eog(&mut eog, Some(id));
                mark_control(&mut attrs, id);
            }
        }
        for t in ["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"] {
            if let Some(id) = tid(t) {
                attrs[id as usize] = ATTR_USER_DEFINED;
            }
        }
        add_eog(&mut eog, eos_id);
        add_eog(&mut eog, eot_id);
        add_eog(&mut eog, eom_id);
        {
            let has = |eog: &Vec<u32>, s: &str| tid(s).filter(|id| eog.contains(id));
            let (ret, call, calls, flush, end) = (
                has(&eog, "<|return|>"),
                has(&eog, "<|call|>"),
                has(&eog, "<|calls|>"),
                has(&eog, "<|flush|>"),
                has(&eog, "<|end|>"),
            );
            let has_call = call.is_some() || calls.is_some();
            if let Some(end) = end {
                if (ret.is_some() && has_call) || (has_call && flush.is_some()) {
                    eog.retain(|&x| x != end);
                    attrs[end as usize] = ATTR_USER_DEFINED;
                }
            }
            if let (Some(_), Some(s)) = (has(&eog, "<|tool_response>"), has(&eog, "</s>")) {
                eog.retain(|&x| x != s);
                attrs[s as usize] = ATTR_NORMAL;
            }
        }
        eog.sort_unstable();

        // --- special token cache ---
        let mut special_cache: Vec<u32> = (0..n as u32)
            .filter(|&i| attrs[i as usize] & (ATTR_CONTROL | ATTR_USER_DEFINED | ATTR_UNKNOWN) != 0)
            .collect();
        special_cache.sort_by(|&a, &b| {
            texts[b as usize]
                .len()
                .cmp(&texts[a as usize].len())
                .then(a.cmp(&b))
        });

        // --- merges / symbol interning ---
        let mut extra: FxMap<Vec<u8>, u32> = FxMap::default();
        let mut n_syms = n as u32;
        let mut intern = |s: &[u8], extra: &mut FxMap<Vec<u8>, u32>| -> u32 {
            if let Some(&id) = token_to_id.get(s) {
                return id;
            }
            if let Some(&id) = extra.get(s) {
                return id;
            }
            let id = n_syms;
            n_syms += 1;
            extra.insert(s.to_vec(), id);
            id
        };
        let mut merges: FxMap<(u32, u32), (u32, u32)> = FxMap::default();
        merges.reserve(v.merges.len());
        for (rank, m) in v.merges.iter().enumerate() {
            let mb = m.as_bytes();
            // word.find(' ', 1); missing space => ("", "")
            let (first, second): (&[u8], &[u8]) = match mb.iter().skip(1).position(|&c| c == b' ') {
                Some(p) => (&mb[..p + 1], &mb[p + 2..]),
                None => (b"", b""),
            };
            let l = intern(first, &mut extra);
            let r = intern(second, &mut extra);
            let mut cat = first.to_vec();
            cat.extend_from_slice(second);
            let res = intern(&cat, &mut extra);
            merges.entry((l, r)).or_insert((rank as u32, res));
        }
        let b2c = unicode::byte_to_cpt_table();
        let mut byte_sym = [NO_SYM; 256];
        let mut byte_fallback = Vec::with_capacity(256);
        let extra_syms = match kind {
            TokenizerKind::Qwen35 => {
                for b in 0..256 {
                    let mut enc = Vec::new();
                    unicode::cpt_to_utf8(b2c[b], &mut enc);
                    byte_sym[b] = intern(&enc, &mut extra);
                    byte_fallback.push(
                        enc.iter()
                            .filter_map(|&c| token_to_id.get(&[c][..]).copied())
                            .collect(),
                    );
                }
                FxMap::default()
            }
            TokenizerKind::Gemma4 => {
                // llama.cpp builds "<0xXX>" with uppercase hex digits
                for b in 0..256usize {
                    let name = format!("<0x{b:02X}>");
                    byte_fallback.push(token_to_id.get(name.as_bytes()).copied().into_iter().collect());
                }
                extra
            }
        };

        // --- pieces (token_to_piece, special = true) ---
        let mut c2b: FxMap<u32, u8> = FxMap::default();
        for (b, &c) in b2c.iter().enumerate() {
            c2b.insert(c, b as u8);
        }
        let mut piece_buf = Vec::new();
        let mut piece_off = Vec::with_capacity(n + 1);
        piece_off.push(0u32);
        for i in 0..n {
            let a = attrs[i];
            let t = &texts[i];
            if a & (ATTR_UNKNOWN | ATTR_CONTROL | ATTR_USER_DEFINED) != 0 {
                piece_buf.extend_from_slice(t);
            } else if a & ATTR_NORMAL != 0 && kind == TokenizerKind::Gemma4 {
                // escape_whitespaces: llama_unescape_whitespace
                let mut i = 0;
                while i < t.len() {
                    if t[i..].starts_with(SPM_SPACE) {
                        piece_buf.push(b' ');
                        i += SPM_SPACE.len();
                    } else {
                        piece_buf.push(t[i]);
                        i += 1;
                    }
                }
            } else if a & ATTR_NORMAL != 0 {
                // llama_decode_text
                for c in unicode::cpts_from_utf8(t) {
                    match c2b.get(&c) {
                        Some(&b) => piece_buf.push(b),
                        None => {
                            piece_buf.extend_from_slice(b"[UNK_BYTE_0x");
                            let mut u = Vec::new();
                            unicode::cpt_to_utf8(c, &mut u);
                            for x in u {
                                piece_buf.extend_from_slice(format!("{x:02x}").as_bytes());
                            }
                            piece_buf.extend_from_slice(t);
                            piece_buf.push(b']');
                        }
                    }
                }
            } else if a & ATTR_BYTE != 0 {
                // token_to_byte for BPE: hex digits at text[3..5] ("<0xXX>"),
            // strtol semantics (invalid => 0)
                let hex = t.get(3..5).and_then(|h| std::str::from_utf8(h).ok());
                piece_buf.push(
                    hex.and_then(|h| u8::from_str_radix(h, 16).ok())
                        .unwrap_or(0),
                );
            }
            piece_off.push(piece_buf.len() as u32);
        }

        Ok(Tokenizer {
            kind,
            texts,
            attrs,
            piece_buf,
            piece_off,
            token_to_id,
            n_syms,
            merges,
            byte_sym,
            byte_fallback,
            extra_syms,
            special_cache,
            eog,
            bos_id,
            eos_id,
            eot_id,
            // llama.cpp: "override 'tokenizer.ggml.add_bos_token' to 'true' for Gemma4"
            add_bos: v.add_bos || kind == TokenizerKind::Gemma4,
            word_cache: Mutex::new(FxMap::default()),
        })
    }

    /// Tokenize `text` (no BOS is added). With `parse_special`, CONTROL tokens
    /// such as `<|im_start|>` are recognised; USER_DEFINED tokens such as
    /// `<think>` / `<tool_call>` are recognised either way (llama.cpp rule).
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if text.is_empty() {
            return out;
        }
        let frags = self.partition(text.as_bytes(), parse_special);
        let mut cache = self.word_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() > WORD_CACHE_MAX {
            cache.clear();
        }
        let mut lens = Vec::new();
        for f in frags {
            match f {
                Frag::Token(id) => out.push(id),
                Frag::Text(a, b) => {
                    self.encode_fragment(&text.as_bytes()[a..b], &mut lens, &mut cache, &mut out)
                }
            }
        }
        out
    }

    fn partition(&self, text: &[u8], parse_special: bool) -> Vec<Frag> {
        let mut frags = vec![Frag::Text(0, text.len())];
        for &sid in &self.special_cache {
            if !parse_special && self.attrs[sid as usize] & (ATTR_CONTROL | ATTR_UNKNOWN) != 0 {
                continue;
            }
            let pat = &self.texts[sid as usize][..];
            // quick reject: pattern must occur somewhere in a text fragment
            let mut next = Vec::with_capacity(frags.len());
            let mut changed = false;
            for f in &frags {
                let (mut a, b) = match *f {
                    Frag::Text(a, b) => (a, b),
                    tok => {
                        next.push(tok);
                        continue;
                    }
                };
                while let Some(m) = find(&text[a..b], pat) {
                    changed = true;
                    let m = a + m;
                    if m > a {
                        next.push(Frag::Text(a, m));
                    }
                    next.push(Frag::Token(sid));
                    a = m + pat.len();
                }
                if a < b {
                    next.push(Frag::Text(a, b));
                }
            }
            if changed {
                frags = next;
            }
        }
        frags
    }

    fn encode_fragment(
        &self,
        frag: &[u8],
        lens: &mut Vec<usize>,
        cache: &mut FxMap<Vec<u8>, Vec<u32>>,
        out: &mut Vec<u32>,
    ) {
        if self.kind == TokenizerKind::Gemma4 {
            return self.encode_fragment_gemma4(frag, cache, out);
        }
        // fragment boundaries are always char boundaries when special token
        // texts are valid UTF-8; decode like llama.cpp regardless.
        let (cpts, byte_offs): (Vec<u32>, Option<Vec<usize>>) = match std::str::from_utf8(frag) {
            Ok(s) => {
                let mut offs = Vec::with_capacity(s.len() + 1);
                let cpts = s
                    .char_indices()
                    .map(|(i, c)| {
                        offs.push(i);
                        c as u32
                    })
                    .collect();
                offs.push(s.len());
                (cpts, Some(offs))
            }
            Err(_) => (unicode::cpts_from_utf8(frag), None),
        };
        lens.clear();
        pretok::split_qwen35(&cpts, lens);
        let mut start = 0usize;
        let mut buf = Vec::new();
        for &l in lens.iter() {
            let word: &[u8] = match &byte_offs {
                Some(offs) => &frag[offs[start]..offs[start + l]],
                None => {
                    buf.clear();
                    for &c in &cpts[start..start + l] {
                        unicode::cpt_to_utf8(c, &mut buf);
                    }
                    &buf
                }
            };
            start += l;
            if let Some(ids) = cache.get(word) {
                out.extend_from_slice(ids);
                continue;
            }
            let before = out.len();
            self.bpe_word(word, out);
            cache.insert(word.to_vec(), out[before..].to_vec());
        }
    }

    /// Gemma 4 (`LLAMA_VOCAB_PRE_TYPE_GEMMA4`): escape spaces to `▁`, split
    /// into runs of `\n` / non-`\n` (`unicode_regex_split_custom_newlines`),
    /// then BPE over UTF-8 chars per run.
    fn encode_fragment_gemma4(
        &self,
        frag: &[u8],
        cache: &mut FxMap<Vec<u8>, Vec<u32>>,
        out: &mut Vec<u32>,
    ) {
        // llama.cpp decodes the fragment to code points and re-encodes each
        // word; for valid UTF-8 (always the case for &str input split at
        // special-token texts) that is the identity.
        let mut esc = Vec::with_capacity(frag.len() + frag.len() / 4);
        for &b in frag {
            if b == b' ' {
                esc.extend_from_slice(SPM_SPACE);
            } else {
                esc.push(b);
            }
        }
        let mut i = 0;
        while i < esc.len() {
            let nl = esc[i] == b'\n';
            let mut j = i + 1;
            while j < esc.len() && (esc[j] == b'\n') == nl {
                j += 1;
            }
            let word = &esc[i..j];
            i = j;
            if let Some(ids) = cache.get(word) {
                out.extend_from_slice(ids);
                continue;
            }
            let before = out.len();
            match self.token_to_id.get(word) {
                // "fix for gemma 4": an all-newline run that is a token is kept whole
                Some(&id) if nl => out.push(id),
                _ => self.bpe_word_chars(word, out),
            }
            cache.insert(word.to_vec(), out[before..].to_vec());
        }
    }

    /// Ranked-merge loop of `llm_tokenizer_bpe_session::tokenize` over an
    /// initial symbol chain (`syms`, linked by prev/next); merged-away symbols
    /// are left with `n == 0`.
    fn merge_syms(&self, syms: &mut [Sym]) {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        // (rank, left, right, size); ties broken by left index like llama.cpp
        let mut heap: BinaryHeap<Reverse<(u32, i32, i32, u32)>> =
            BinaryHeap::with_capacity(syms.len());
        let push = |heap: &mut BinaryHeap<_>, syms: &[Sym], l: i32, r: i32| {
            if l < 0 || r < 0 {
                return;
            }
            let (ls, rs) = (&syms[l as usize], &syms[r as usize]);
            if let Some(&(rank, _)) = self.merges.get(&(ls.sym, rs.sym)) {
                heap.push(Reverse((rank, l, r, ls.n + rs.n)));
            }
        };
        for i in 1..syms.len() as i32 {
            push(&mut heap, syms, i - 1, i);
        }
        while let Some(Reverse((_rank, l, r, size))) = heap.pop() {
            let (lu, ru) = (l as usize, r as usize);
            if syms[lu].n == 0 || syms[ru].n == 0 || syms[lu].n + syms[ru].n != size {
                continue; // outdated
            }
            let merged = self.merges[&(syms[lu].sym, syms[ru].sym)].1;
            syms[lu].n += syms[ru].n;
            syms[lu].sym = merged;
            syms[ru].n = 0;
            syms[lu].next = syms[ru].next;
            if syms[ru].next >= 0 {
                let nx = syms[ru].next as usize;
                syms[nx].prev = l;
            }
            let (p, nx) = (syms[lu].prev, syms[lu].next);
            push(&mut heap, syms, p, l);
            push(&mut heap, syms, l, nx);
        }
    }

    /// Emit the final symbols of a merged word: vocab tokens as is, anything
    /// else byte by byte through `byte_fallback`.
    fn emit_syms(&self, word: &[u8], syms: &[Sym], out: &mut Vec<u32>) {
        let n_vocab = self.texts.len() as u32;
        for s in syms.iter().filter(|s| s.n > 0) {
            if s.sym < n_vocab {
                out.push(s.sym);
            } else {
                for i in s.start..s.start + s.n {
                    out.extend_from_slice(&self.byte_fallback[word[i as usize] as usize]);
                }
            }
        }
    }

    /// llm_tokenizer_bpe_session::tokenize for one word (raw bytes, GPT-2
    /// byte-encoded symbols).
    fn bpe_word(&self, word: &[u8], out: &mut Vec<u32>) {
        let n = word.len();
        let mut syms: Vec<Sym> = (0..n)
            .map(|i| Sym {
                start: i as u32,
                n: 1,
                prev: i as i32 - 1,
                next: if i + 1 == n { -1 } else { i as i32 + 1 },
                sym: self.byte_sym[word[i] as usize],
            })
            .collect();
        self.merge_syms(&mut syms);
        self.emit_syms(word, &syms, out);
    }

    /// Same for raw UTF-8 symbols (one per char, `unicode_len_utf8` of the
    /// lead byte, clamped to the word end), as used by Gemma 4.
    fn bpe_word_chars(&self, word: &[u8], out: &mut Vec<u32>) {
        let mut syms: Vec<Sym> = Vec::with_capacity(word.len());
        let mut off = 0usize;
        while off < word.len() {
            let len = utf8_len(word[off]).min(word.len() - off);
            let text = &word[off..off + len];
            let sym = self
                .token_to_id
                .get(text)
                .or_else(|| self.extra_syms.get(text))
                .copied()
                .unwrap_or(NO_SYM);
            let idx = syms.len() as i32;
            syms.push(Sym {
                start: off as u32,
                n: len as u32,
                prev: idx - 1,
                next: if off + len == word.len() { -1 } else { idx + 1 },
                sym,
            });
            off += len;
        }
        self.merge_syms(&mut syms);
        self.emit_syms(word, &syms, out);
    }

    /// Rendered piece of a token, as llama.cpp `token_to_piece(.., special=true)`
    /// (control / user-defined tokens render as their text, unused ones as "").
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let i = id as usize;
        if i + 1 >= self.piece_off.len() {
            return &[];
        }
        &self.piece_buf[self.piece_off[i] as usize..self.piece_off[i + 1] as usize]
    }

    /// `token_to_piece(id, special)`: with `special == false`, CONTROL and
    /// UNKNOWN tokens render as nothing (USER_DEFINED ones still render).
    /// llama-server streams generated tokens this way, with `special` true
    /// only for the chat format's preserved tokens (Gemma 4: `<|channel>`,
    /// `<channel|>`, `<|tool_call>`, `<tool_call|>`, `<|turn>`).
    pub fn token_piece(&self, id: u32, special: bool) -> &[u8] {
        if !special
            && self
                .attrs
                .get(id as usize)
                .is_some_and(|a| a & (ATTR_CONTROL | ATTR_UNKNOWN) != 0)
        {
            return &[];
        }
        self.token_bytes(id)
    }

    /// Concatenation of `token_bytes` (what llama-server `/detokenize` returns).
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.token_bytes(id));
        }
        out
    }

    /// llama.cpp `llama_detokenize(.., remove_special = false,
    /// unparse_special = true)`: the concatenated pieces, followed for Gemma 4
    /// by the `clean_spaces` (`clean_up_tokenization_spaces`) passes.
    ///
    /// Note: llama-server's `/detokenize` and its generated text do NOT go
    /// through this (they concatenate `token_to_piece`, i.e. [`decode`](Self::decode));
    /// only `common_detokenize` callers (e.g. the prompt echo) see the cleanup.
    pub fn detokenize(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = self.decode(ids);
        if self.clean_spaces() {
            clean_spaces(&mut out);
        }
        out
    }

    /// Whether llama.cpp's detokenizer applies `clean_spaces` for this vocab
    /// (true for gemma4, false for qwen35).
    pub fn clean_spaces(&self) -> bool {
        self.kind == TokenizerKind::Gemma4
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.binary_search(&id).is_ok()
    }

    /// The end-of-generation id set (sorted).
    pub fn eog_ids(&self) -> &[u32] {
        &self.eog
    }

    /// Exact lookup of a raw token text (e.g. `"<|im_start|>"`).
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text.as_bytes()).copied()
    }

    /// Raw vocab text of a token (byte-level encoded for normal tokens).
    pub fn token_text(&self, id: u32) -> Option<&[u8]> {
        self.texts.get(id as usize).map(|t| &t[..])
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.attrs
            .get(id as usize)
            .is_some_and(|a| a & ATTR_CONTROL != 0)
    }

    pub fn n_vocab(&self) -> usize {
        self.texts.len()
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }
    pub fn eot_id(&self) -> Option<u32> {
        self.eot_id
    }
    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    #[doc(hidden)]
    pub fn n_symbols(&self) -> u32 {
        self.n_syms
    }
}

#[derive(Clone, Copy)]
enum Frag {
    Text(usize, usize),
    Token(u32),
}

/// The three `clean_spaces` passes of `llama_vocab::impl::detokenize`,
/// byte for byte: drop the space in " ?", " !", " .", " ,"; turn " ' " into
/// "'"; drop the space in " 's", " 'm", " 're", " 've".
pub fn clean_spaces(text: &mut Vec<u8>) {
    // first pass: " ?", " !", " .", " ,"
    let total1 = text.len();
    let mut total = usize::from(total1 > 0);
    for i in 1..total1 {
        let x = text[i];
        if text[i - 1] == b' ' && matches!(x, b'?' | b'!' | b'.' | b',') {
            total -= 1;
        }
        text[total] = x;
        total += 1;
    }
    text.truncate(total);

    // second pass: strip a single apostrophe's surrounding spaces " ' "
    let total2 = text.len();
    let mut total = usize::from(total2 > 0);
    let mut i = 1;
    while i < total2 {
        let x = text[i];
        if x == b'\'' && i + 1 < total2 && text[i - 1] == b' ' && text[i + 1] == b' ' {
            total -= 1; // remove prev space
            i += 1;
            text[i] = 0; // remove next space (skipped by the ++i below)
        }
        text[total] = x;
        total += 1;
        i += 1;
    }
    text.truncate(total);

    // third pass: apostrophe contractions
    let total3 = text.len();
    let mut total = usize::from(total3 > 0);
    for i in 1..total3 {
        let x = text[i];
        if text[i - 1] == b' ' && x == b'\'' && i + 1 < total3 {
            let x1 = text[i + 1];
            if x1 == b's' || x1 == b'm' {
                total -= 1;
            } else if x1 != b't' && x1 != b'd' && i + 2 < total3 {
                let x2 = text[i + 2];
                if (x1 == b'r' && x2 == b'e') || (x1 == b'v' && x2 == b'e') {
                    total -= 1;
                }
            }
        }
        text[total] = x;
        total += 1;
    }
    text.truncate(total);
}

/// `unicode_len_utf8`: sequence length from the lead byte (1 for stray
/// continuation bytes).
fn utf8_len(b: u8) -> usize {
    const LOOKUP: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    LOOKUP[(b >> 4) as usize]
}

fn find(hay: &[u8], pat: &[u8]) -> Option<usize> {
    if pat.is_empty() || pat.len() > hay.len() {
        return None;
    }
    let first = pat[0];
    let last = hay.len() - pat.len();
    let mut i = 0;
    while i <= last {
        match hay[i..=last].iter().position(|&c| c == first) {
            None => return None,
            Some(p) => {
                i += p;
                if &hay[i..i + pat.len()] == pat {
                    return Some(i);
                }
                i += 1;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny synthetic vocab: bytes a,b,c + merges.
    fn toy() -> Tokenizer {
        let mut tokens: Vec<Vec<u8>> = vec![
            b"a".to_vec(),
            b"b".to_vec(),
            b"c".to_vec(),
            b"ab".to_vec(),
            b"abc".to_vec(),
            "Ġ".as_bytes().to_vec(),
            "Ġab".as_bytes().to_vec(),
            b"<|im_start|>".to_vec(),
            b"<think>".to_vec(),
            b"<|im_end|>".to_vec(),
        ];
        let mut types = vec![1; tokens.len()];
        types[7] = 3;
        types[8] = 4;
        types[9] = 3;
        tokens.push(b"x".to_vec());
        types.push(1);
        Tokenizer::new(VocabData {
            model: "gpt2".into(),
            pre: "qwen35".into(),
            tokens,
            token_types: types,
            merges: vec!["a b".into(), "ab c".into(), "Ġ ab".into()],
            eos_id: Some(9),
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn toy_bpe_and_specials() {
        let t = toy();
        assert_eq!(t.encode("abc ab", false), vec![4, 6]);
        assert_eq!(t.encode("<|im_start|>ab", true), vec![7, 3]);
        // CONTROL not parsed without parse_special; USER_DEFINED always parsed
        assert_eq!(t.encode("<think>ab", false), vec![8, 3]);
        assert!(!t.encode("<|im_start|>", false).contains(&7));
        assert_eq!(t.decode(&[7, 4, 6]), b"<|im_start|>abc ab");
        assert!(t.is_eog(9));
        assert!(!t.is_eog(7));
        assert_eq!(t.eot_id(), Some(9));
        assert_eq!(t.token_id("<think>"), Some(8));
    }

    #[test]
    fn clean_spaces_matches_llama_detokenize() {
        // oracle: the "prompt" echo of llama-server /completion (common_detokenize)
        let mut t = b"<bos>Hello , world . Is it ? Yes ! I 'm here , he 's ok , we 're , they 've , don 't , I 'd , we 'll ; a ' b".to_vec();
        clean_spaces(&mut t);
        assert_eq!(
            String::from_utf8(t).unwrap(),
            "<bos>Hello, world. Is it? Yes! I'm here, he's ok, we're, they've, don 't, I 'd, we 'll ; a'b"
        );
        for (a, b) in [("", ""), (" ", " "), (" .", "."), ("x .", "x."), ("a ' ", "a'")] {
            let mut t = a.as_bytes().to_vec();
            clean_spaces(&mut t);
            assert_eq!(t, b.as_bytes(), "{a:?}");
        }
    }

    #[test]
    fn find_works() {
        assert_eq!(find(b"hello world", b"world"), Some(6));
        assert_eq!(find(b"aaab", b"ab"), Some(2));
        assert_eq!(find(b"ab", b"abc"), None);
    }
}
