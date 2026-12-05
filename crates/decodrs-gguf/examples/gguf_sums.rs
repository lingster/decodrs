//! Build or verify `<shard>.sums` host-side integrity sidecars (`docs/data-integrity.md`).
//!
//! Usage:
//!   gguf_sums build  <shard.gguf> [<shard2.gguf> ...]
//!   gguf_sums verify <shard.gguf> [<shard2.gguf> ...]

use std::path::Path;
use std::time::Instant;

use decodrs_gguf::integrity::{build_sidecar, hex_sha256, Sidecar};
use memmap2::Mmap;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: gguf_sums <build|verify> <shard.gguf> [...]");
        std::process::exit(2);
    }
    let cmd = args[1].as_str();
    for path_s in &args[2..] {
        let path = Path::new(path_s);
        let t0 = Instant::now();
        match cmd {
            "build" => {
                let (dst, sha, nb) = build_sidecar(path).unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                });
                let dt = t0.elapsed().as_secs_f64();
                let sz = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                println!(
                    "built {} ({} blocks, {:.2} GiB in {:.2} s, {:.0} MB/s) sha256={}",
                    dst.display(),
                    nb,
                    sz as f64 / (1u64 << 30) as f64,
                    dt,
                    sz as f64 / (dt.max(1e-6) * 1e6),
                    hex_sha256(&sha)
                );
            }
            "verify" => {
                let f = std::fs::File::open(path).unwrap_or_else(|e| {
                    eprintln!("{}: {e}", path.display());
                    std::process::exit(1);
                });
                let mmap = unsafe { Mmap::map(&f).expect("mmap") };
                let sc = match Sidecar::open(path, mmap.len() as u64) {
                    Some(Ok(s)) => s,
                    Some(Err(e)) => {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                    None => {
                        eprintln!("{}: no .sums sidecar found", path.display());
                        std::process::exit(1);
                    }
                };
                if let Err(e) = sc.verify_range(&mmap, 0, mmap.len(), "whole-file") {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
                let dt = t0.elapsed().as_secs_f64();
                println!(
                    "OK {} ({} blocks, {:.2} GiB verified in {:.2} s, {:.0} MB/s) sha256={}",
                    path.display(),
                    sc.n_blocks(),
                    mmap.len() as f64 / (1u64 << 30) as f64,
                    dt,
                    mmap.len() as f64 / (dt.max(1e-6) * 1e6),
                    hex_sha256(sc.sha256())
                );
            }
            other => {
                eprintln!("unknown subcommand `{other}` (expected `build` or `verify`)");
                std::process::exit(2);
            }
        }
    }
}
