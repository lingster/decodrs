//! Pre-tokenizer for llama.cpp's `GPT4O` pre-type (used by `inkling2`).
//!
//! llama.cpp runs this through `std::regex` on a "collapsed" copy of the text
//! (`unicode_regex_split`): ASCII bytes stay as they are, every other
//! codepoint becomes one class byte (number 0xD1, other letter 0xD2,
//! punctuation 0xD3, mark 0xD4, symbol 0xD5, uppercase 0xD6, lowercase 0xD7,
//! anything else 0xD0, non-ASCII whitespace 0x0B). The regex is
//!
//! ```text
//! [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?
//! |[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'[sS]|...)?
//! |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! This is a hand-written backtracking matcher with the same semantics
//! (ordered alternatives, greedy quantifiers, collapsed classes, quirks such
//! as non-ASCII lowercase letters counting as "not a-z" included).

use crate::unicode::{cpt_flags_full, FULL_LOWER, FULL_UPPER, ACCENT_MARK, LETTER, NUMBER, WHITESPACE_F};

const C_OTHER: u8 = 0xD0;
const C_NUM: u8 = 0xD1;
const C_LETTER: u8 = 0xD2;
const C_MARK: u8 = 0xD4;
const C_UPPER: u8 = 0xD6;
const C_LOWER: u8 = 0xD7;
const C_WS: u8 = 0x0B;

/// The collapsed class byte of one codepoint (`unicode_regex_split`).
fn collapse(cpt: u32) -> u8 {
    if cpt < 128 {
        return cpt as u8;
    }
    let f = cpt_flags_full(cpt);
    if f & WHITESPACE_F != 0 {
        return C_WS;
    }
    let ucat = f & (0x00FF | FULL_UPPER | FULL_LOWER);
    match ucat {
        x if x == NUMBER => C_NUM,
        x if x == LETTER => C_LETTER,
        x if x == 0x0020 => 0xD3,
        x if x == ACCENT_MARK => C_MARK,
        x if x == 0x0040 => 0xD5,
        x if x == LETTER | FULL_UPPER => C_UPPER,
        x if x == LETTER | FULL_LOWER => C_LOWER,
        _ => C_OTHER,
    }
}

fn is_ws(c: u8) -> bool {
    matches!(c, 9..=13 | b' ')
}
fn is_letter(c: u8) -> bool {
    c.is_ascii_alphabetic() || matches!(c, C_LETTER | C_UPPER | C_LOWER)
}
fn is_num(c: u8) -> bool {
    c.is_ascii_digit() || c == C_NUM
}
/// `(?=[\p{L}\p{M}])[^a-z]`
fn is_a(c: u8) -> bool {
    (is_letter(c) || c == C_MARK) && !c.is_ascii_lowercase()
}
/// `(?=[\p{L}\p{M}])[^A-Z]`
fn is_b(c: u8) -> bool {
    (is_letter(c) || c == C_MARK) && !c.is_ascii_uppercase()
}
/// `[^\r\n\p{L}\p{N}]`
fn is_prefix(c: u8) -> bool {
    c != b'\r' && c != b'\n' && !is_letter(c) && !is_num(c)
}

/// Length of the optional contraction at `p` (0 when absent).
fn contraction(t: &[u8], p: usize) -> usize {
    if t.get(p) != Some(&b'\'') {
        return 0;
    }
    let l = |i: usize| t.get(p + i).map(|c| c.to_ascii_lowercase());
    match l(1) {
        Some(b's' | b't' | b'm' | b'd') => 2,
        Some(b'r') if l(2) == Some(b'e') => 3,
        Some(b'v') if l(2) == Some(b'e') => 3,
        Some(b'l') if l(2) == Some(b'l') => 3,
        _ => 0,
    }
}

fn run(t: &[u8], mut p: usize, f: fn(u8) -> bool) -> usize {
    while p < t.len() && f(t[p]) {
        p += 1;
    }
    p
}

/// One of the two word alternatives starting at `p`; `first` selects
/// `A* B+` (true) or `A+ B*` (false). Returns the end of the match.
fn word_with(t: &[u8], p: usize, first: bool, fa: fn(u8) -> bool, fb: fn(u8) -> bool, with_contraction: bool) -> Option<usize> {
    let at = |i: usize| t.get(i).copied();
    // the optional prefix is tried first, then skipped
    let starts = [at(p).filter(|&c| is_prefix(c)).map(|_| p + 1), Some(p)];
    for s in starts.into_iter().flatten() {
        let a_end = run(t, s, fa);
        let n_a = a_end - s;
        // greedy A, backing off one at a time
        let mut a = n_a as isize;
        while a >= if first { 0 } else { 1 } {
            let q = s + a as usize;
            if first {
                if at(q).is_some_and(fb) {
                    let e = run(t, q, fb);
                    return Some(e + if with_contraction { contraction(t, e) } else { 0 });
                }
            } else {
                let e = run(t, q, fb);
                return Some(e + if with_contraction { contraction(t, e) } else { 0 });
            }
            a -= 1;
        }
    }
    None
}

fn word(t: &[u8], p: usize, first: bool) -> Option<usize> {
    word_with(t, p, first, is_a, is_b, true)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`
fn is_tekken_upper(c: u8) -> bool {
    c.is_ascii_uppercase() || matches!(c, C_UPPER | C_LETTER | C_MARK)
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`
fn is_tekken_lower(c: u8) -> bool {
    c.is_ascii_lowercase() || matches!(c, C_LOWER | C_LETTER | C_MARK)
}

fn token_tekken_num3(t: &[u8], p: usize) -> usize {
    if let Some(e) = word_with(t, p, true, is_tekken_upper, is_tekken_lower, false)
        .or_else(|| word_with(t, p, false, is_tekken_upper, is_tekken_lower, false))
    {
        return e;
    }
    // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) — right-aligned groups of 3 digits
    if is_num(t[p]) {
        let end = run(t, p, is_num);
        let rem = (end - p) % 3;
        return p + if rem == 0 { 3 } else { rem };
    }
    let sym = |c: u8| !is_ws(c) && !is_letter(c) && !is_num(c);
    for s in [p + (t[p] == b' ') as usize, p] {
        if s < t.len() && sym(t[s]) {
            let e = run(t, s, sym);
            return run(t, e, |c| matches!(c, b'\r' | b'\n' | b'/'));
        }
        if s == p {
            break;
        }
    }
    let ws_end = run(t, p, is_ws);
    if let Some(i) = t[p..ws_end].iter().rposition(|&c| c == b'\r' || c == b'\n') {
        return p + i + 1;
    }
    if ws_end - p > 1 && ws_end < t.len() {
        return ws_end - 1;
    }
    ws_end.max(p + 1)
}

/// Split `cpts` into word lengths for llama.cpp's `TEKKEN_NUM3` pre-type.
pub fn split_tekken_num3(cpts: &[u32], out: &mut Vec<usize>) {
    let t: Vec<u8> = cpts.iter().map(|&c| collapse(c)).collect();
    let mut p = 0;
    while p < t.len() {
        let e = token_tekken_num3(&t, p);
        out.push(e - p);
        p = e;
    }
}

/// Match one pre-token at `p`; returns its end.
fn token(t: &[u8], p: usize) -> usize {
    if let Some(e) = word(t, p, true).or_else(|| word(t, p, false)) {
        return e;
    }
    // \p{N}{1,3}
    if is_num(t[p]) {
        return p + run(&t[p..(p + 3).min(t.len())], 0, is_num);
    }
    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let sym = |c: u8| !is_ws(c) && !is_letter(c) && !is_num(c);
    for s in [p + (t[p] == b' ') as usize, p] {
        if s < t.len() && sym(t[s]) {
            let e = run(t, s, sym);
            return run(t, e, |c| matches!(c, b'\r' | b'\n' | b'/'));
        }
        if s == p {
            break;
        }
    }
    let ws_end = run(t, p, is_ws);
    // \s*[\r\n]+
    if let Some(i) = t[p..ws_end].iter().rposition(|&c| c == b'\r' || c == b'\n') {
        return p + i + 1;
    }
    // \s+(?!\S) then \s+
    if ws_end - p > 1 && ws_end < t.len() {
        return ws_end - 1;
    }
    ws_end.max(p + 1)
}

/// Split `cpts` into word lengths (in codepoints), appended to `out`.
pub fn split_gpt4o(cpts: &[u32], out: &mut Vec<usize>) {
    let t: Vec<u8> = cpts.iter().map(|&c| collapse(c)).collect();
    let mut p = 0;
    while p < t.len() {
        let e = token(&t, p);
        out.push(e - p);
        p = e;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<String> {
        let cpts: Vec<u32> = s.chars().map(|c| c as u32).collect();
        let mut lens = Vec::new();
        split_gpt4o(&cpts, &mut lens);
        let mut i = 0;
        lens.iter()
            .map(|&l| {
                let w = cpts[i..i + l].iter().map(|&c| char::from_u32(c).unwrap()).collect();
                i += l;
                w
            })
            .collect()
    }

    #[test]
    fn splits() {
        assert_eq!(split("Hello world"), ["Hello", " world"]);
        assert_eq!(split("I'm 12345 ok!!\n\n  x"), ["I'm", " ", "123", "45", " ok", "!!\n\n", " ", " x"]);
        assert_eq!(split("HelloWorld"), ["Hello", "World"]);
        assert_eq!(split("ABC def"), ["ABC", " def"]);
        assert_eq!(split("fn main() {}"), ["fn", " main", "()", " {}"]);
        assert_eq!(split("a  \n b"), ["a", "  \n", " b"]);
        assert_eq!(split("x   "), ["x", "   "]);
        assert_eq!(split("http://a/b"), ["http", "://", "a", "/b"]);
    }

    #[test]
    fn splits_tekken_num3() {
        let split_t = |s: &str| -> Vec<String> {
            let cpts: Vec<u32> = s.chars().map(|c| c as u32).collect();
            let mut lens = Vec::new();
            split_tekken_num3(&cpts, &mut lens);
            let mut i = 0;
            lens.iter()
                .map(|&l| {
                    let w = cpts[i..i + l].iter().map(|&c| char::from_u32(c).unwrap()).collect();
                    i += l;
                    w
                })
                .collect()
        };
        assert_eq!(split_t("12345"), ["12", "345"]);
        assert_eq!(split_t("123456"), ["123", "456"]);
        assert_eq!(split_t("1234"), ["1", "234"]);
        assert_eq!(split_t("I'm 12345 ok"), ["I", "'m", " ", "12", "345", " ok"]);
        assert_eq!(split_t("HelloWorld"), ["Hello", "World"]);
    }
}
