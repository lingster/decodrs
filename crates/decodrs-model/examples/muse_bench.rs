//! Real-model RTX 3090 profiler for Muse-Glimmer-1.5-30B (decode + prefill).
//!
//! ```text
//! cargo run --release -p decodrs-model --example muse_bench -- <gguf>
//! ```

use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::MuseGpu;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/data/gguf/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf".into());
    let t0 = Instant::now();
    let mut be = NvBackend::new().expect("NvBackend");
    be.set_pass_replay(true).unwrap();
    let mut m = MuseGpu::load(&path, be, 4096).expect("load");
    eprintln!(
        "loaded in {:.2}s, weights={} MiB, kv={} MiB",
        t0.elapsed().as_secs_f64(),
        m.weight_bytes() >> 20,
        m.kv_bytes() >> 20,
    );

    // 1. Steady-state decode at depth 100
    let p100: Vec<u32> = (0..100).map(|i| 1000 + (i * 17) % 50000).collect();
    m.eval_k(&p100, 16).unwrap();
    for i in 0..5 {
        m.eval_k(&[2000 + i], 16).unwrap();
    }
    let l0 = m.backend().launch_count();
    let td = Instant::now();
    let reps = 20;
    for i in 0..reps {
        m.eval_k(&[3000 + i as u32], 16).unwrap();
    }
    let dt_d = td.elapsed().as_secs_f64();
    let launches = (m.backend().launch_count() - l0) / reps as u64;
    println!(
        "decode (depth ~115): {:.2} ms/tok ({:.2} tok/s), {} launches/tok",
        dt_d / reps as f64 * 1e3,
        reps as f64 / dt_d,
        launches,
    );

    // 2. Per-kernel profile of 1 decode pass
    m.backend().set_pass_replay(false).unwrap();
    m.backend().set_kernel_prof(true);
    let tw = Instant::now();
    m.eval_k(&[4000], 16).unwrap();
    let wall_ms = tw.elapsed().as_secs_f64() * 1e3;
    let prof = m.backend().take_kernel_prof();
    m.backend().set_kernel_prof(false);
    print_prof("DECODE depth ~125", wall_ms, &prof);

    // 3. Prefill 2048 tokens
    m.reset();
    let p2048: Vec<u32> = (0..2048).map(|i| 1000 + (i * 31) % 50000).collect();
    let tp = Instant::now();
    m.eval_k(&p2048, 16).unwrap();
    let dt_p = tp.elapsed().as_secs_f64();
    println!("\nprefill 2048 tok: {:.1} ms ({:.1} tok/s)", dt_p * 1e3, 2048.0 / dt_p);

    // 4. Per-kernel profile of 1 256-tok prefill chunk
    m.reset();
    m.backend().set_kernel_prof(true);
    let tw2 = Instant::now();
    m.eval_k(&p2048[..256], 16).unwrap();
    let wall_ms2 = tw2.elapsed().as_secs_f64() * 1e3;
    let prof2 = m.backend().take_kernel_prof();
    m.backend().set_kernel_prof(false);
    print_prof("PREFILL 256 tok", wall_ms2, &prof2);
}

fn print_prof(title: &str, wall_ms: f64, prof: &[(&'static str, u64, u64)]) {
    let tot: f64 = prof.iter().map(|p| p.1).sum::<u64>() as f64 / 1e6;
    println!("\n=== {title}: SUM={tot:.2}ms (sync-wall={wall_ms:.2}ms) ===");
    println!("{:<32} {:>9} {:>6} {:>8}", "kernel", "total_ms", "calls", "us/call");
    for &(k, ns, n) in prof.iter().take(20) {
        println!("{:<32} {:>9.3} {:>6} {:>8.1}", k, ns as f64 / 1e6, n, ns as f64 / 1e3 / n as f64);
    }
}
