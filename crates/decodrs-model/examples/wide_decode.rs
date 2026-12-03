//! Phase timings of the wide draft/verify cycle on two devices with
//! replicated weights (`gpu/wide.rs`): the chained draft steps, the pass up
//! to the first token's logits, and the accepts.
//!
//! ```text
//! cargo run --release -p decodrs-model --example wide_decode -- MODEL.gguf [PASSES] [DRAFTS] [ACCEPT]
//! ```
//!
//! Every pass accepts `ACCEPT` of its `DRAFTS` drafts (default: all of 3).

use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gpu::nv2::{Nv2Backend, Nv2Options};
use decodrs_model::{GpuModel, GpuOptions};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: wide_decode MODEL.gguf [PASSES] [DRAFTS] [ACCEPT]");
    let mut num = |d: usize| args.next().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (passes, n, acc) = (num(200), num(3), num(3));
    let be = Nv2Backend::with_options(Nv2Options { replicate: true, ..Default::default() }).expect("two devices");
    let mut m = GpuModel::load_with(&path, be, GpuOptions { wide: true, ..GpuOptions::new(4096) }).expect("load model");
    let prompt: Vec<u32> = (0..256u32).map(|i| 1000 + i * 7).collect();
    m.eval(&prompt).expect("prefill");
    let mut tok = 2000u32;
    let mut t = [0f64; 3];
    for i in 0..passes + 10 {
        if i == 10 {
            t = [0.0; 3];
            m.backend_mut().take_stats();
        }
        let t0 = Instant::now();
        let drafts = m.draft_n(tok, n).expect("draft");
        let t1 = Instant::now();
        m.eval_drafts_k(tok, &drafts, 40).expect("pass");
        let t2 = Instant::now();
        for _ in 0..acc.min(drafts.len()) {
            m.accept_draft_k(40).expect("accept");
        }
        m.reject_draft();
        t[0] += (t1 - t0).as_secs_f64();
        t[1] += (t2 - t1).as_secs_f64();
        t[2] += t2.elapsed().as_secs_f64();
        tok = 2000 + (drafts[0] % 5000);
    }
    let st = m.backend_mut().take_stats();
    println!("cross-device copies per pass: {:.0}, {:.0} KiB, {:.2} ms of host time ({:.1} us each)", st.peer_copies as f64 / passes as f64, st.peer_bytes as f64 / 1024.0 / (passes + 10) as f64, st.peer_host_ns as f64 / 1e6 / (passes + 10) as f64, st.peer_host_ns as f64 / 1e3 / st.peer_copies.max(1) as f64);
    let ms = |x: f64| x * 1e3 / passes as f64;
    println!("{n} drafts, {acc} accepted: drafting {:.2} ms, pass to first logits {:.2} ms, accepts {:.2} ms, cycle {:.2} ms", ms(t[0]), ms(t[1]), ms(t[2]), ms(t[0] + t[1] + t[2]));
}
