//! Gemma 4 tokenizer vs the reference llama-server `/tokenize`
//! (`add_special=false`), over the full oracle fixture.
//!
//! Needs `GEMMA_MODEL=<gemma-4-12B-it-*.gguf>` and
//! `GEMMA_FIXTURES=<dir with tokenize.json>`; skipped otherwise.

mod common;

#[test]
fn gemma4_tokenize_full_fixture() {
    let (Some(tok), Ok(dir)) = (common::gemma(), std::env::var("GEMMA_FIXTURES")) else {
        eprintln!("GEMMA_MODEL / GEMMA_FIXTURES not set; skipping");
        return;
    };
    let json = std::fs::read_to_string(format!("{dir}/tokenize.json")).expect("tokenize.json");
    let cases = common::load_cases(&json);
    let (ok, fails) = common::check(&tok, &cases);
    eprintln!(
        "gemma4 tokenize parity: {ok}/{} cases identical",
        cases.len()
    );
    for f in fails.iter().take(20) {
        eprintln!("{f}");
    }
    assert!(
        fails.is_empty(),
        "{} of {} cases differ",
        fails.len(),
        cases.len()
    );
}

/// Decode vs the reference `/detokenize` (`{"ids", "content"}` cases captured
/// with `tools/gemma4_detok_capture.py`). Needs `GEMMA_MODEL` and
/// `GEMMA_DETOK=<detokenize.json>`; skipped otherwise. Pieces that are not
/// valid UTF-8 on their own (lone `<0xXX>` bytes) are compared after the
/// server's lossy JSON encoding, i.e. as U+FFFD.
#[test]
fn gemma4_detokenize_oracle() {
    let (Some(tok), Ok(path)) = (common::gemma(), std::env::var("GEMMA_DETOK")) else {
        eprintln!("GEMMA_MODEL / GEMMA_DETOK not set; skipping");
        return;
    };
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = v.as_array().unwrap();
    let mut bad = Vec::new();
    for c in cases {
        let ids: Vec<u32> = c["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let want = c["content"].as_str().unwrap();
        let ours = String::from_utf8_lossy(&tok.decode(&ids)).into_owned();
        if ours != want {
            bad.push(format!(
                "{:?}: ours {ours:?} oracle {want:?}",
                &ids[..ids.len().min(8)]
            ));
        }
    }
    eprintln!(
        "gemma4 detokenize parity: {}/{} identical",
        cases.len() - bad.len(),
        cases.len()
    );
    for b in bad.iter().take(20) {
        eprintln!("{b}");
    }
    assert!(bad.is_empty());
}
