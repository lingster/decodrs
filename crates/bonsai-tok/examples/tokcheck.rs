//! Oracle-comparison helper.
//!
//! `tokcheck <vocab.btok> <dir>`: for each file `<dir>/*.txt` prints
//! `<name>\t<parse_special 0|1>\t<decode round-trip ok 0|1>\t<space-separated ids>` for parse_special = false and true,
//! plus a timing line on stderr.
//! `tokcheck <vocab.btok> --bench <file>`: tokenize a file repeatedly.
use bonsai_tok::{Tokenizer, VocabData};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t0 = Instant::now();
    let tok = Tokenizer::new(VocabData::load_dump(&args[1]).unwrap()).unwrap();
    eprintln!("load: {:?}", t0.elapsed());
    if args[2] == "--pieces" {
        // ids on stdin (one per line) -> hex of rendered piece per line
        use std::io::BufRead;
        for line in std::io::stdin().lock().lines() {
            let id: u32 = line.unwrap().trim().parse().unwrap();
            let hex: String = tok
                .token_bytes(id)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            println!("{id}\t{hex}");
        }
        return;
    }
    if args[2] == "--bench" {
        let text = std::fs::read_to_string(&args[3]).unwrap();
        for i in 0..5 {
            // fresh tokenizer for the first (cold cache) run is not needed:
            // report cold (i==0) and warm runs
            let t = Instant::now();
            let ids = tok.encode(&text, true);
            eprintln!(
                "run {i}: {} bytes -> {} tokens in {:?}",
                text.len(),
                ids.len(),
                t.elapsed()
            );
        }
        return;
    }
    let mut names: Vec<_> = std::fs::read_dir(&args[2])
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "txt"))
        .collect();
    names.sort();
    let mut total = std::time::Duration::ZERO;
    let mut bytes = 0;
    for p in names {
        let text = std::fs::read_to_string(&p).unwrap();
        bytes += text.len();
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        for ps in [false, true] {
            let t = Instant::now();
            let ids = tok.encode(&text, ps);
            total += t.elapsed();
            let s: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
            let rt = tok.decode(&ids) == text.as_bytes();
            println!("{}\t{}\t{}\t{}", name, ps as u8, rt as u8, s.join(" "));
        }
    }
    eprintln!("encoded {} bytes x2 in {:?}", bytes, total);
}
