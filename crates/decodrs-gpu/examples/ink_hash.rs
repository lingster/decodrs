//! Determinism harness for the Inkling-2 device ops: every op of
//! `InklingOps` and the Q8_0 / NVFP4 ops on fixed seeded inputs at the
//! model's shapes, 1, 8, 17 and 256 rows; prints one line per output buffer
//! (and per K/V pool and conv state written):
//!
//! ```text
//! <op>/<case>/r<rows>/<output> pass<k> <fnv1a-64 of the bytes>
//! ```
//!
//! Every case runs `--passes` times (default 2) in the process, each from a
//! fresh upload of the same inputs, after the other cases (scratch buffers,
//! counters and tuning state are whatever the earlier calls left). Run it in
//! many processes and compare the lines (`scripts` in the ledger directory).
//!
//! `ink_hash [--only SUBSTR[|..]] [--passes N] [--pre-alloc MB] [--dump DIR]`
//! * `--pre-alloc MB`: allocate, touch and free MB of device memory first,
//!   then keep a small allocation, so buffer addresses move.
//! * `--dump DIR`: also write every output's raw bytes to DIR/<line>.bin;
//!   with `--expect FILE` (lines of an earlier run) only the outputs whose
//!   hash differs from it, with a `MISMATCH` line on stderr.
//!
//! Large random matrices are generated once and cached under
//! `$INK_HASH_DATA` (default `/data/cache/bonsai/ink-hash-data`).

#[path = "../tests/ink_attn_common/mod.rs"]
#[allow(dead_code)]
mod ink_attn_common;
#[path = "ink_hash/attn.rs"]
mod attn;
#[path = "ink_hash/extra.rs"]
mod extra;
#[path = "ink_hash/glue.rs"]
mod glue;
#[path = "ink_hash/qops.rs"]
mod qops;

use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, Buf, View};

pub const ROWS: [usize; 4] = [1, 8, 17, 256];

/// FNV-1a, 64 bit.
pub fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
}

/// Where the lines go: stdout, and the raw bytes to `dump` when asked.
pub struct Out {
    pub only: Option<String>,
    pub dump: Option<String>,
    pub pass: usize,
    pub expect: Option<std::collections::HashMap<String, String>>,
}

impl Out {
    pub fn wanted(&self, name: &str) -> bool {
        self.only.as_deref().is_none_or(|o| o.split('|').any(|x| name.contains(x)))
    }
    /// Hash `bytes` bytes of `v` (synchronises) and print the line.
    pub fn put(&self, nv: &mut NvBackend, name: &str, v: View, bytes: usize) {
        let mut b = vec![0u8; bytes];
        nv.download(v, &mut b).unwrap();
        self.put_host(name, &b);
    }
    pub fn put_host(&self, name: &str, b: &[u8]) {
        let h = format!("{:016x}", fnv(b));
        println!("{name} pass{} {h}", self.pass);
        let key = format!("{name} pass{}", self.pass);
        let odd = self.expect.as_ref().is_some_and(|e| e.get(&key).is_some_and(|x| *x != h));
        if odd {
            eprintln!("MISMATCH {key} {h}");
        }
        if let (Some(d), true) = (&self.dump, odd || self.expect.is_none()) {
            std::fs::write(format!("{d}/{}.pass{}.bin", name.replace('/', "~"), self.pass), b).unwrap();
        }
    }
}

/// Device buffers of one case, freed together.
pub struct Bufs(pub Vec<Buf>);
impl Bufs {
    pub fn f32(&mut self, nv: &mut NvBackend, v: &[f32]) -> View {
        let b = nv.alloc_f32(v).unwrap();
        self.0.push(b);
        b.into()
    }
    pub fn bytes(&mut self, nv: &mut NvBackend, v: &[u8]) -> View {
        let b = nv.alloc(v.len().max(4)).unwrap();
        nv.upload(b.into(), v).unwrap();
        self.0.push(b);
        b.into()
    }
    pub fn u32(&mut self, nv: &mut NvBackend, v: &[u32]) -> View {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.bytes(nv, &b)
    }
    pub fn free(self, nv: &mut NvBackend) {
        for b in self.0 {
            nv.free(b).unwrap();
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let mut keep = None;
    if let Some(mb) = val("--pre-alloc").and_then(|s| s.parse::<usize>().ok()) {
        let big = nv.alloc(mb << 20).unwrap();
        nv.zero(big.into(), mb << 20).unwrap();
        nv.sync().unwrap();
        nv.free(big).unwrap();
        keep = Some(nv.alloc((mb % 97 + 1) << 16).unwrap());
    }
    let passes = val("--passes").and_then(|s| s.parse().ok()).unwrap_or(2);
    let expect = val("--expect").map(|f| {
        let text = std::fs::read_to_string(f).unwrap();
        text.lines()
            .filter_map(|l| {
                let p: Vec<&str> = l.split_whitespace().collect();
                (p.len() == 3).then(|| (format!("{} {}", p[0], p[1]), p[2].to_string()))
            })
            .collect()
    });
    let mut out = Out { only: val("--only"), dump: val("--dump"), pass: 0, expect };
    if let Some(d) = &out.dump {
        std::fs::create_dir_all(d).unwrap();
    }
    let mut q = qops::Weights::load(&mut nv, &out);
    for pass in 0..passes {
        out.pass = pass;
        glue::run(&mut nv, &out);
        qops::run(&mut nv, &mut q, &out);
        attn::run(&mut nv, &out);
        extra::run(&mut nv, &out);
        q.hash(&mut nv, &out);
    }
    q.free(&mut nv);
    if let Some(k) = keep {
        nv.free(k).unwrap();
    }
    nv.sync().unwrap();
    eprintln!("ink_hash: done, {} launches", nv.launch_count());
}
