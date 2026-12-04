//! The host path without a device and without HTTP: the scheduler thread
//! (`SchedEngine`) over `NullForward` (a pass takes `a + b * rows` us and
//! computes nothing), C client threads calling `Engine::generate` with the
//! throughput benchmark's workload (prompts of 16-512 tokens, 64-256
//! generated, greedy, `ignore_eos`), each decoding its tokens to bytes as the
//! server does. Prints aggregate tok/s against what the null model alone
//! allows, and (with `DECODRS_SCHED_PROFILE=N`) the scheduler's host time
//! per step.
//!
//! `cargo run --release -p decodrs-server --example host_bench -- <gguf> [conc=256] [n=256] [a_us=2500] [b_us=60]`

use std::sync::Arc;
use std::time::Instant;

use decodrs_api::{Engine, GenParams};
use decodrs_engine::tokenizer_from_gguf;
use decodrs_sched::{BatchCaps, NullForward, SchedConfig, SchedEngine, Vocab};

struct Tok(decodrs_tok::Tokenizer);

impl Vocab for Tok {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.0.encode(text, parse_special)
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.0.token_bytes(token).to_vec()
    }
    fn is_eog(&self, token: u32) -> bool {
        self.0.eog_ids().contains(&token)
    }
    fn chat_template(&self) -> Option<String> {
        None
    }
    fn bos_token(&self) -> String {
        String::new()
    }
    fn eos_token(&self) -> String {
        String::new()
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: f64| a.get(i).map_or(d, |s| s.parse().unwrap());
    let (conc, n, ta, tb) = (arg(2, 256.0) as usize, arg(3, 256.0) as usize, arg(4, 2500.0), arg(5, 60.0));
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(&a[1])).unwrap();
    let (tok, _) = tokenizer_from_gguf(&g).unwrap();
    let eog = tok.eog_ids().to_vec();
    let caps = BatchCaps { n_ctx: 2048, n_vocab: 151936, max_rows: 512, page_size: 16, page_bytes: 16 * 114688, state_bytes: 0, budget_bytes: 4 << 30, draft: false };
    let live = conc.min(512);
    let cfg = SchedConfig { row_cap: 512, mixed_row_cap: (live + 128).min(512), max_live: live, boundary: eog, ..SchedConfig::default() };
    let engine = Arc::new(SchedEngine::new(Box::new(NullForward::new(caps, ta, tb)), Tok(tok), cfg));
    // the workload: seeded lengths
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = |lo: u64, hi: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        lo + x % (hi - lo + 1)
    };
    let jobs: Vec<(Vec<u32>, usize)> = (0..n).map(|i| ((0..rnd(16, 512)).map(|j| (1000 + (i as u64 * 31 + j) % 50000) as u32).collect(), rnd(64, 256) as usize)).collect();
    let jobs = Arc::new(std::sync::Mutex::new(jobs));
    let t0 = Instant::now();
    let workers: Vec<_> = (0..conc)
        .map(|_| {
            let (e, jobs) = (engine.clone(), jobs.clone());
            std::thread::spawn(move || {
                let mut made = 0usize;
                loop {
                    let job = jobs.lock().unwrap().pop();
                    let Some((p, m)) = job else { break };
                    let params = GenParams { max_tokens: m, temperature: 0.0, ignore_eos: true, draft: false, ..GenParams::default() };
                    let mut bytes = 0usize;
                    let (s, _) = e.generate(&p, &params, &mut |t| {
                        bytes += e.token_bytes(t).len();
                        true
                    }).unwrap();
                    made += s.completion_tokens;
                    std::hint::black_box(bytes);
                }
                made
            })
        })
        .collect();
    let gen: usize = workers.into_iter().map(|w| w.join().unwrap()).sum();
    let wall = t0.elapsed().as_secs_f64();
    println!("conc {conc}, {n} requests: {gen} tokens in {wall:.2} s = {:.0} tok/s (null model {ta} + {tb} x rows us per pass)", gen as f64 / wall);
}
