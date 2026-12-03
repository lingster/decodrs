//! `applytpl <template.jinja>`: read OpenAI request bodies (one JSON per line)
//! on stdin, print `{"prompt":...}` or `{"error":...}` per line. Used to diff
//! against the reference server's `/apply-template`.
use decodrs_chat::{ChatDefaults, ChatFormatter};
use std::io::BufRead;

fn main() {
    let src = std::fs::read_to_string(std::env::args().nth(1).expect("template path")).unwrap();
    let f = ChatFormatter::new(&src, "", "<|content_model_end_sampling|>", ChatDefaults::default()).unwrap();
    for line in std::io::stdin().lock().lines() {
        let body: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let out = match f.prepare(&body) {
            Ok(p) => serde_json::json!({"prompt": p.prompt}),
            Err(e) => serde_json::json!({"error": e.0}),
        };
        println!("{out}");
    }
}
