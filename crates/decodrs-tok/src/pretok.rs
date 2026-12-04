//! Pre-tokenizer: port of llama.cpp `unicode_regex_split_custom_qwen35`.
//!
//! Regex (Qwen3.5 tokenizer.json):
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! llama.cpp does not run this regex; it uses a hand-written matcher whose
//! behaviour is the reference here, quirks included, so this is a
//! line-by-line port of that matcher rather than a regex engine.

use crate::unicode::{cpt_flags, tolower_ascii, ACCENT_MARK, LETTER, NUMBER, WHITESPACE_F};

const OUT_OF_RANGE: u32 = 0xFFFF_FFFF;

/// Split `cpts` into word lengths (in codepoints), appended to `out`.
pub fn split_qwen35(cpts: &[u32], out: &mut Vec<usize>) {
    split_qwen(cpts, out, true)
}

/// The Qwen2 / Qwen3 regex (`tokenizer.ggml.pre = qwen2`): the same as
/// Qwen3.5's except that marks (`\p{M}`) are not letters, so they fall in
/// the punctuation class:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn split_qwen2(cpts: &[u32], out: &mut Vec<usize>) {
    split_qwen(cpts, out, false)
}

/// The matcher of both; `marks`: marks count as letters (Qwen3.5).
fn split_qwen(cpts: &[u32], out: &mut Vec<usize>, marks: bool) {
    let mark = if marks { ACCENT_MARK } else { 0 };
    let end = cpts.len();
    let get_cpt = |pos: usize| if pos < end { cpts[pos] } else { OUT_OF_RANGE };
    let get_flags = |pos: usize| {
        if pos < end {
            cpt_flags(cpts[pos])
        } else {
            0u16
        }
    };

    let mut prev_end = 0usize;
    let mut add_token = |end_: usize, out: &mut Vec<usize>| -> usize {
        let len = end_ - prev_end;
        if len > 0 {
            out.push(len);
        }
        prev_end = end_;
        len
    };

    let mut pos = 0usize;
    while pos < end {
        let cpt = get_cpt(pos);
        let flags = get_flags(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' as u32 && pos + 1 < end {
            let next = tolower_ascii(get_cpt(pos + 1));
            if next == 's' as u32 || next == 't' as u32 || next == 'm' as u32 || next == 'd' as u32
            {
                pos += add_token(pos + 2, out);
                continue;
            }
            if pos + 2 < end {
                let next_next = tolower_ascii(get_cpt(pos + 2));
                if (next == 'r' as u32 && next_next == 'e' as u32)
                    || (next == 'v' as u32 && next_next == 'e' as u32)
                    || (next == 'l' as u32 && next_next == 'l' as u32)
                {
                    pos += add_token(pos + 3, out);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+   (qwen2: \p{L}+)
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || flags & NUMBER != 0) {
            let lm = LETTER | mark;
            if flags & lm != 0 || get_flags(pos + 1) & lm != 0 {
                pos += 1;
                while get_flags(pos) & lm != 0 {
                    pos += 1;
                }
                add_token(pos, out);
                continue;
            }
        }

        // \p{N}
        if flags & NUMBER != 0 {
            pos += 1;
            add_token(pos, out);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let cls = WHITESPACE_F | LETTER | mark | NUMBER;
        let mut flags2 = if cpt == ' ' as u32 {
            get_flags(pos + 1)
        } else {
            flags
        };
        if flags2 & cls == 0 && flags != 0 {
            pos += (cpt == ' ' as u32) as usize;
            while flags2 & cls == 0 && flags2 != 0 {
                pos += 1;
                flags2 = get_flags(pos);
            }
            let mut cpt2 = get_cpt(pos);
            while cpt2 == '\r' as u32 || cpt2 == '\n' as u32 {
                pos += 1;
                cpt2 = get_cpt(pos);
            }
            add_token(pos, out);
            continue;
        }

        let mut num_ws = 0usize;
        let mut last_end_r_or_n = 0usize;
        while get_flags(pos + num_ws) & WHITESPACE_F != 0 {
            let cpt2 = get_cpt(pos + num_ws);
            if cpt2 == '\r' as u32 || cpt2 == '\n' as u32 {
                last_end_r_or_n = pos + num_ws + 1;
            }
            num_ws += 1;
        }

        // \s*[\r\n]+
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            add_token(pos, out);
            continue;
        }

        // \s+(?!\S)
        if num_ws > 1 && get_cpt(pos + num_ws) != OUT_OF_RANGE {
            pos += num_ws - 1;
            add_token(pos, out);
            continue;
        }

        // \s+
        if num_ws > 0 {
            pos += num_ws;
            add_token(pos, out);
            continue;
        }

        // no matches
        pos += 1;
        add_token(pos, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<String> {
        let cpts: Vec<u32> = s.chars().map(|c| c as u32).collect();
        let mut lens = Vec::new();
        split_qwen35(&cpts, &mut lens);
        let mut out = Vec::new();
        let mut i = 0;
        for l in lens {
            out.push(
                cpts[i..i + l]
                    .iter()
                    .map(|&c| char::from_u32(c).unwrap())
                    .collect(),
            );
            i += l;
        }
        out
    }

    #[test]
    fn basic_split() {
        assert_eq!(split("Hello world"), ["Hello", " world"]);
        assert_eq!(
            split("I'm 123 ok!!\n\n  x"),
            ["I", "'m", " ", "1", "2", "3", " ok", "!!\n\n", " ", " x"]
        );
        assert_eq!(split("a  \n b"), ["a", "  \n", " b"]);
        assert_eq!(split("e\u{301}t\u{e9}"), ["e\u{301}t\u{e9}"]);
        assert_eq!(split("fn main() {}"), ["fn", " main", "()", " {}"]);
        assert_eq!(split("x   "), ["x", "   "]);
    }
}
