//! The raw text of a member of a JSON object, as written (llama.cpp keeps
//! a Hermes-style tool call's `arguments` verbatim; re-serialising would
//! change spacing).

/// The value text of top-level member `key` of the JSON object `body`
/// (which must already be known to parse), trimmed.
pub fn raw_member<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let b = body.trim().as_bytes();
    if b.first() != Some(&b'{') {
        return None;
    }
    let mut i = 1;
    loop {
        i = skip_ws(b, i);
        if b.get(i) != Some(&b'"') {
            return None;
        }
        let k_end = string_end(b, i)?;
        let name = serde_json::from_slice::<String>(&b[i..k_end]).ok()?;
        i = skip_ws(b, k_end);
        if b.get(i) != Some(&b':') {
            return None;
        }
        let v0 = skip_ws(b, i + 1);
        let v1 = value_end(b, v0)?;
        if name == key {
            return std::str::from_utf8(&b[v0..v1]).ok();
        }
        i = skip_ws(b, v1);
        match b.get(i) {
            Some(b',') => i += 1,
            _ => return None,
        }
    }
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// One past the closing quote of the string starting at `i`.
fn string_end(b: &[u8], mut i: usize) -> Option<usize> {
    i += 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// One past the end of the value starting at `i`.
fn value_end(b: &[u8], i: usize) -> Option<usize> {
    match *b.get(i)? {
        b'"' => string_end(b, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut j = i;
            while j < b.len() {
                match b[j] {
                    b'"' => {
                        j = string_end(b, j)?;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(j + 1);
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            None
        }
        _ => {
            let mut j = i;
            while j < b.len() && !matches!(b[j], b',' | b'}' | b']') && !b[j].is_ascii_whitespace() {
                j += 1;
            }
            Some(j)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::raw_member;

    #[test]
    fn members_verbatim() {
        let s = r#"{"name": "f", "arguments": {"a": "x}\"", "b": [1, {"c": 2}]}, "z": 3}"#;
        assert_eq!(raw_member(s, "name"), Some("\"f\""));
        assert_eq!(raw_member(s, "arguments"), Some(r#"{"a": "x}\"", "b": [1, {"c": 2}]}"#));
        assert_eq!(raw_member(s, "z"), Some("3"));
        assert_eq!(raw_member(s, "q"), None);
    }
}
