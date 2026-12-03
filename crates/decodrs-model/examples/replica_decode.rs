//! What a second copy of the weights could buy in decode: the draft/verify
//! cycle (draft step, two-column pass, accept) timed on one card alone and
//! on two cards at once, each with its own full model.
//!
//! ```text
//! cargo run --release -p decodrs-model --example replica_decode -- MODEL.gguf [PASSES]
//! ```
//!
//! The two models do not talk to each other: the concurrent figure is the
//! ceiling of any scheme that verifies two more drafted tokens on the second
//! card (it leaves out the per-layer exchange between the cards).

use std::sync::{Arc, Barrier};
use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gpu::nv::{NvBackend, NvOptions};
use decodrs_model::GpuModel;

/// (ms per draft step, ms per two-column pass, ms per one-column pass)
fn cycle(path: &str, device: i32, passes: usize, start: Arc<Barrier>) -> (f64, f64, f64) {
    let be = NvBackend::with_options(NvOptions { device, ..NvOptions::default() }).expect("open device");
    let mut m = GpuModel::load(path, be, 4096).expect("load model");
    let prompt: Vec<u32> = (0..256u32).map(|i| 1000 + i * 7).collect();
    m.eval(&prompt).expect("prefill");
    let mut tok = 2000u32;
    let mut run = |m: &mut GpuModel<NvBackend>, n: usize| {
        let (mut td, mut tp) = (0.0, 0.0);
        for _ in 0..n {
            let t0 = Instant::now();
            let g = m.draft(tok).expect("draft").expect("model has no draft head");
            let t1 = Instant::now();
            m.eval_draft_k(tok, g, 40).expect("pass");
            m.accept_draft_k(40).expect("accept");
            td += (t1 - t0).as_secs_f64();
            tp += t1.elapsed().as_secs_f64();
            tok = 2000 + (g % 5000);
        }
        (td * 1e3 / n as f64, tp * 1e3 / n as f64)
    };
    run(&mut m, 20);
    start.wait();
    let (d, p) = run(&mut m, passes);
    let t = Instant::now();
    for i in 0..passes {
        m.eval_k(&[3000 + i as u32], 40).expect("pass");
    }
    (d, p, t.elapsed().as_secs_f64() * 1e3 / passes as f64)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: replica_decode MODEL.gguf [PASSES]");
    let passes: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(300);
    for d in 0..2 {
        let (dr, p2, p1) = cycle(&path, d, passes, Arc::new(Barrier::new(1)));
        println!("card {d} alone:      draft step {dr:.3} ms, two-column pass {p2:.3} ms, one-column pass {p1:.3} ms");
    }
    let start = Arc::new(Barrier::new(2));
    let hs: Vec<_> = (0..2)
        .map(|d| {
            let (path, start) = (path.clone(), start.clone());
            std::thread::spawn(move || cycle(&path, d, passes, start))
        })
        .collect();
    for (d, h) in hs.into_iter().enumerate() {
        let (dr, p2, p1) = h.join().expect("thread");
        println!("card {d} concurrent: draft step {dr:.3} ms, two-column pass {p2:.3} ms, one-column pass {p1:.3} ms");
    }
}
