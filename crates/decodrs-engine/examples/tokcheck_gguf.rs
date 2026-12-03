//! Compare the GGUF-built tokenizer against a reference llama-server `/tokenize`.
//!
//! `cargo run --release -p decodrs-engine --example tokcheck_gguf -- <model.gguf> [http://127.0.0.1:8898]`
//!
//! Uses `curl` for the reference calls (no HTTP client dependency).
//! `TOKCHECK_FILES=a.txt:b.txt` adds whole files as extra cases.

use std::process::Command;

use decodrs_engine::tokenizer_from_gguf;

const CASES: &[&str] = &[
    "Hello world",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello!<|im_end|>\n",
    "fn main() {\n    let v: Vec<u32> = vec![1, 2, 3];\n    println!(\"{:?}\", v);\n}\n",
    "中文测试，你好世界！日本語のテキスト。 Привет, мир! 🙂👍🏽 e\u{301}",
    "<tool_call>\n<function=bash>\n<parameter=command>\nls -la /tmp && echo \"done\"\n</parameter>\n</function>\n</tool_call>",
    "   leading spaces\t\ttabs\r\n\r\nCRLF   \n\n\n trailing  ",
    "x<|im_end|>y <|endoftext|> [PAD248077] <|fim_pad|> <think>reasoning</think>",
    "{\"key\": \"value\", \"n\": [1, 2.5, -3e4], \"nested\": {\"a\": null}}",
];

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn reference(url: &str, text: &str, parse_special: bool) -> Vec<u32> {
    let body = format!(
        "{{\"content\":{},\"parse_special\":{parse_special}}}",
        json_str(text)
    );
    let out = Command::new("curl")
        .args([
            "-s",
            "-m",
            "20",
            "-H",
            "Content-Type: application/json",
            "-d",
        ])
        .arg(&body)
        .arg(format!("{url}/tokenize"))
        .output()
        .expect("curl");
    let s = String::from_utf8_lossy(&out.stdout);
    let inner = s
        .split('[')
        .nth(1)
        .and_then(|x| x.split(']').next())
        .unwrap_or_else(|| panic!("bad reply: {s}"));
    inner
        .split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|x| x.trim().parse().unwrap())
        .collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: tokcheck_gguf <model.gguf> [url]");
    let url = args
        .next()
        .unwrap_or_else(|| "http://127.0.0.1:8898".into());
    let t = std::time::Instant::now();
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(&path)).expect("open gguf");
    let (tok, meta) = tokenizer_from_gguf(&g).expect("tokenizer");
    println!(
        "loaded in {:.0} ms: n_vocab {}, bos {:?} eos {:?}, eog {:?}, template {} bytes",
        t.elapsed().as_secs_f64() * 1e3,
        tok.n_vocab(),
        meta.bos_token,
        meta.eos_token,
        tok.eog_ids(),
        meta.chat_template.as_ref().map_or(0, |s| s.len())
    );
    let mut cases: Vec<String> = CASES.iter().map(|s| s.to_string()).collect();
    // Extra cases: files given in TOKCHECK_FILES (colon separated).
    if let Ok(files) = std::env::var("TOKCHECK_FILES") {
        for f in files.split(':').filter(|f| !f.is_empty()) {
            cases.push(std::fs::read_to_string(f).expect("read case file"));
        }
    }
    let mut bad = 0;
    for case in &cases {
        let case = case.as_str();
        for ps in [true, false] {
            let ours = tok.encode(case, ps);
            let theirs = reference(&url, case, ps);
            let ok = ours == theirs;
            if !ok {
                bad += 1;
            }
            println!(
                "{} parse_special={ps:5} {:3} tokens  {:?}",
                if ok { "OK  " } else { "DIFF" },
                ours.len(),
                case.chars().take(40).collect::<String>()
            );
            if !ok {
                println!("  ours   {ours:?}\n  theirs {theirs:?}");
            }
            // Round trip through token bytes.
            assert_eq!(
                String::from_utf8_lossy(&tok.decode(&ours)),
                case,
                "decode round trip"
            );
        }
    }
    println!("{} mismatches", bad);
    std::process::exit(if bad == 0 { 0 } else { 1 });
}
