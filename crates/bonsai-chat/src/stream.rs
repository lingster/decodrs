//! Byte-level helpers for turning a token stream into text: UTF-8 assembly
//! (tokens may split multi-byte characters) and stop-string detection with
//! hold-back of partial matches.

use crate::parser::partial_suffix_len;

/// Assembles token bytes into valid UTF-8 text, holding back incomplete
/// trailing sequences. Invalid bytes become U+FFFD.
#[derive(Debug, Default)]
pub struct Utf8Decoder {
    pending: Vec<u8>,
}

impl Utf8Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut start = 0;
        loop {
            match std::str::from_utf8(&self.pending[start..]) {
                Ok(s) => {
                    out.push_str(s);
                    start = self.pending.len();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    // SAFETY-free: the prefix is valid UTF-8 per `valid_up_to`.
                    out.push_str(std::str::from_utf8(&self.pending[start..start + valid]).unwrap());
                    start += valid;
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{FFFD}');
                            start += n;
                        }
                        None => break, // incomplete sequence at the end: wait
                    }
                }
            }
        }
        self.pending.drain(..start);
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Detects user stop strings in streamed text.
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
        }
    }

    /// Returns `(text safe to emit, stopped)`. Once `stopped` is true the
    /// returned text excludes the stop string and everything after it.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.held.push_str(text);
        let mut first: Option<usize> = None;
        for s in &self.stops {
            if let Some(p) = self.held.find(s.as_str()) {
                first = Some(first.map_or(p, |f: usize| f.min(p)));
            }
        }
        if let Some(p) = first {
            let out = self.held[..p].to_string();
            self.held.clear();
            return (out, true);
        }
        let stops: Vec<&str> = self.stops.iter().map(|s| s.as_str()).collect();
        let keep = partial_suffix_len(&self.held, &stops);
        let n = self.held.len() - keep;
        let out = self.held[..n].to_string();
        self.held.drain(..n);
        (out, false)
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_every_split() {
        let s = "aé✓日本🙂z";
        let b = s.as_bytes();
        for i in 0..=b.len() {
            for j in i..=b.len() {
                let mut d = Utf8Decoder::new();
                let mut out = d.push(&b[..i]);
                out += &d.push(&b[i..j]);
                out += &d.push(&b[j..]);
                out += &d.finish();
                assert_eq!(out, s);
            }
        }
    }

    #[test]
    fn utf8_invalid() {
        let mut d = Utf8Decoder::new();
        let out = d.push(&[b'a', 0xff, b'b']);
        assert_eq!(out, "a\u{FFFD}b");
        assert_eq!(d.push(&[0xe2, 0x9c]), "");
        assert_eq!(d.finish(), "\u{FFFD}");
    }

    #[test]
    fn stop_strings_split() {
        let text = "hello STOP world";
        for i in 0..=text.len() {
            let mut m = StopMatcher::new(vec!["STOP".into()]);
            let (a, s1) = m.push(&text[..i]);
            let (b, s2) = if s1 {
                (String::new(), true)
            } else {
                m.push(&text[i..])
            };
            assert!(s2);
            assert_eq!(format!("{a}{b}"), "hello ");
        }
        let mut m = StopMatcher::new(vec!["STOP".into()]);
        let (a, s) = m.push("abc ST");
        assert_eq!((a.as_str(), s), ("abc ", false));
        assert_eq!(m.finish(), "ST");
    }
}
