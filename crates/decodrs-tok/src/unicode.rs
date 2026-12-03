//! Unicode helpers mirroring llama.cpp `src/unicode.cpp`.

use crate::unicode_data_full::RANGES_FLAGS_FULL;
use crate::unicode_data::{LOWER_TO_ASCII, RANGES_FLAGS, WHITESPACE};

pub const NUMBER: u16 = 0x0002;
pub const LETTER: u16 = 0x0004;
pub const ACCENT_MARK: u16 = 0x0010;
pub const WHITESPACE_F: u16 = 0x0100;
const UNDEFINED: u16 = 0x0001;
const MAX_CODEPOINTS: u32 = 0x110000;

/// Flags of a codepoint (category bits | WHITESPACE_F). Like
/// `unicode_cpt_flags_from_cpt`, except the lowercase/uppercase/nfd helper bits
/// are not reproduced (only "flags != 0" is ever observed from them, and every
/// in-range codepoint already has a non-zero category).
#[inline]
pub fn cpt_flags(cpt: u32) -> u16 {
    if cpt < 0x80 {
        return ASCII_FLAGS[cpt as usize];
    }
    flags_slow(cpt)
}

fn flags_slow(cpt: u32) -> u16 {
    if cpt >= MAX_CODEPOINTS {
        return UNDEFINED;
    }
    let i = match RANGES_FLAGS.binary_search_by(|&(start, _)| start.cmp(&cpt)) {
        Ok(i) => i,
        Err(i) => i - 1,
    };
    let mut f = RANGES_FLAGS[i].1;
    if WHITESPACE.binary_search(&cpt).is_ok() {
        f |= WHITESPACE_F;
    }
    f
}

static ASCII_FLAGS: [u16; 128] = {
    let mut t = [0u16; 128];
    let mut c = 0u32;
    while c < 128 {
        // const-eval version of flags_slow for the ASCII range
        let mut i = 0;
        while i + 1 < RANGES_FLAGS.len() && RANGES_FLAGS[i + 1].0 <= c {
            i += 1;
        }
        let mut f = RANGES_FLAGS[i].1;
        let mut w = 0;
        while w < WHITESPACE.len() {
            if WHITESPACE[w] == c {
                f |= WHITESPACE_F;
            }
            w += 1;
        }
        t[c as usize] = f;
        c += 1;
    }
    t
};

pub const FULL_LOWER: u16 = 0x0200;
pub const FULL_UPPER: u16 = 0x0400;

/// Full llama.cpp flags (category bits, Lu/Ll bits, whitespace) of a
/// codepoint, as `unicode_cpt_flags_from_cpt(..).as_uint()` (minus NFD).
pub fn cpt_flags_full(cpt: u32) -> u16 {
    if cpt >= MAX_CODEPOINTS {
        return UNDEFINED;
    }
    let i = match RANGES_FLAGS_FULL.binary_search_by(|&(start, _)| start.cmp(&cpt)) {
        Ok(i) => i,
        Err(i) => i - 1,
    };
    let mut f = RANGES_FLAGS_FULL[i].1;
    if WHITESPACE.binary_search(&cpt).is_ok() {
        f |= WHITESPACE_F;
    }
    f
}

/// `unicode_tolower`, restricted to results that matter for contraction
/// matching (mappings into ASCII); other codepoints map to themselves or to a
/// non-ASCII codepoint, which compares unequal to any ASCII letter either way.
#[inline]
pub fn tolower_ascii(cpt: u32) -> u32 {
    if (b'A' as u32..=b'Z' as u32).contains(&cpt) {
        return cpt + 32;
    }
    if cpt < 0x80 {
        return cpt;
    }
    match LOWER_TO_ASCII.binary_search_by(|&(a, _)| a.cmp(&cpt)) {
        Ok(i) => LOWER_TO_ASCII[i].1,
        Err(_) => cpt,
    }
}

/// GPT-2 byte -> unicode codepoint table (`unicode_byte_to_utf8_map`).
pub fn byte_to_cpt_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut set = [false; 256];
    for ch in (0x21..=0x7E).chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        t[ch] = ch as u32;
        set[ch] = true;
    }
    let mut n = 0;
    for ch in 0..256 {
        if !set[ch] {
            t[ch] = 256 + n;
            n += 1;
        }
    }
    t
}

/// Decode UTF-8 exactly like llama.cpp `unicode_cpts_from_utf8`
/// (invalid sequences become U+FFFD, consuming one byte).
pub fn cpts_from_utf8(s: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    let mut off = 0;
    while off < s.len() {
        match cpt_from_utf8(s, &mut off) {
            Some(c) => out.push(c),
            None => {
                off += 1;
                out.push(0xFFFD);
            }
        }
    }
    out
}

fn cpt_from_utf8(s: &[u8], off: &mut usize) -> Option<u32> {
    let o = *off;
    let b0 = s[o] as u32;
    let cont = |i: usize| o + i < s.len() && (s[o + i] & 0xC0) == 0x80;
    if b0 & 0x80 == 0 {
        *off += 1;
        return Some(b0);
    }
    if b0 & 0x40 == 0 {
        return None;
    }
    if b0 & 0x20 == 0 {
        if !cont(1) {
            return None;
        }
        *off += 2;
        return Some(((b0 & 0x1f) << 6) | (s[o + 1] as u32 & 0x3f));
    }
    if b0 & 0x10 == 0 {
        if !(cont(1) && cont(2)) {
            return None;
        }
        *off += 3;
        return Some(
            ((b0 & 0x0f) << 12) | ((s[o + 1] as u32 & 0x3f) << 6) | (s[o + 2] as u32 & 0x3f),
        );
    }
    if b0 & 0x08 == 0 {
        if !(cont(1) && cont(2) && cont(3)) {
            return None;
        }
        *off += 4;
        return Some(
            ((b0 & 0x07) << 18)
                | ((s[o + 1] as u32 & 0x3f) << 12)
                | ((s[o + 2] as u32 & 0x3f) << 6)
                | (s[o + 3] as u32 & 0x3f),
        );
    }
    None
}

/// `unicode_cpt_to_utf8` (codepoints above 0x10FFFF, which llama.cpp rejects
/// with an exception, are emitted as U+FFFD).
pub fn cpt_to_utf8(cpt: u32, out: &mut Vec<u8>) {
    if cpt <= 0x7f {
        out.push(cpt as u8);
    } else if cpt <= 0x7ff {
        out.extend_from_slice(&[0xc0 | ((cpt >> 6) & 0x1f) as u8, 0x80 | (cpt & 0x3f) as u8]);
    } else if cpt <= 0xffff {
        out.extend_from_slice(&[
            0xe0 | ((cpt >> 12) & 0x0f) as u8,
            0x80 | ((cpt >> 6) & 0x3f) as u8,
            0x80 | (cpt & 0x3f) as u8,
        ]);
    } else if cpt <= 0x10ffff {
        out.extend_from_slice(&[
            0xf0 | ((cpt >> 18) & 0x07) as u8,
            0x80 | ((cpt >> 12) & 0x3f) as u8,
            0x80 | ((cpt >> 6) & 0x3f) as u8,
            0x80 | (cpt & 0x3f) as u8,
        ]);
    } else {
        out.extend_from_slice("\u{FFFD}".as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_basic() {
        assert_ne!(cpt_flags('a' as u32) & LETTER, 0);
        assert_ne!(cpt_flags('Z' as u32) & LETTER, 0);
        assert_ne!(cpt_flags('7' as u32) & NUMBER, 0);
        assert_ne!(cpt_flags(' ' as u32) & WHITESPACE_F, 0);
        assert_ne!(cpt_flags('\n' as u32) & WHITESPACE_F, 0);
        assert_ne!(cpt_flags(0x3000) & WHITESPACE_F, 0);
        assert_ne!(cpt_flags('中' as u32) & LETTER, 0);
        assert_ne!(cpt_flags(0x0301) & ACCENT_MARK, 0);
        assert_eq!(
            cpt_flags('!' as u32) & (LETTER | NUMBER | WHITESPACE_F | ACCENT_MARK),
            0
        );
        assert_ne!(cpt_flags('!' as u32), 0);
        assert_eq!(tolower_ascii('S' as u32), 's' as u32);
        assert_eq!(tolower_ascii(0x212A), 'k' as u32);
    }

    #[test]
    fn byte_table() {
        let t = byte_to_cpt_table();
        assert_eq!(t[b' ' as usize], 0x120); // 'Ġ'
        assert_eq!(t[b'\n' as usize], 0x10A); // 'Ċ'
        assert_eq!(t[b'a' as usize], 'a' as u32);
    }
}
