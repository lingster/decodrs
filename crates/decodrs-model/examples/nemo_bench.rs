//! Real-model 2x3090 profiler & microbenchmark for NemoChonk-Nano-95B-A7B.
//!
//! ```text
//! cargo run --release -p decodrs-model --example nemo_bench -- <gguf>
//! ```

use std::collections::HashMap;
use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_model::NemoChonkGpu;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/data/gguf/nemochonk-95b/NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf".into());
    let t0 = Instant::now();
    let mut be = Nv2Backend::new().expect("Nv2Backend");
    let replay = !std::env::var("DECODRS_NEMO_REPLAY").is_ok_and(|v| v == "0");
    be.set_pass_replay(replay).unwrap();
    let mut m = NemoChonkGpu::load(&path, be, 4096).expect("load");
    eprintln!(
        "loaded in {:.2}s (replay={replay}), alloc={:?} MiB",
        t0.elapsed().as_secs_f64(),
        m.backend().allocated_bytes().map(|b| b >> 20)
    );

    // 1. Steady-state decode at depth 100 (dense MQA, n_kv <= 2048)
    let p100: Vec<u32> = (0..100).map(|i| 1000 + (i * 17) % 50000).collect();
    m.eval_k(&p100, 16).unwrap();
    // warmup 5 tokens
    for i in 0..5 {
        m.eval_k(&[2000 + i], 16).unwrap();
    }
    let l0 = m.backend().launch_count();
    let t_d = Instant::now();
    let reps = 40;
    for i in 0..reps {
        m.eval_k(&[3000 + i as u32], 16).unwrap();
    }
    let dt_d = t_d.elapsed().as_secs_f64();
    let launches = (m.backend().launch_count() - l0) / reps as u64;
    let stats = m.backend().take_stats();
    println!(
        "decode (depth ~120, n_kv<=2048): {:.2} ms/tok ({:.1} tok/s), {} launches/tok, peer_copies/tok={:.1}, peer_host_us/tok={:.1}",
        dt_d / reps as f64 * 1e3,
        reps as f64 / dt_d,
        launches,
        stats.peer_copies as f64 / reps as f64,
        stats.peer_host_ns as f64 / 1e3 / reps as f64,
    );

    // 2. Per-kernel profile of 1 decode pass at depth ~150 (replay off during sync prof)
    m.backend().set_pass_replay(false).unwrap();
    m.backend().device_mut(0).set_kernel_prof(true);
    m.backend().device_mut(1).set_kernel_prof(true);
    let tw = Instant::now();
    m.eval_k(&[4000], 16).unwrap();
    let wall_ms = tw.elapsed().as_secs_f64() * 1e3;
    let p0 = m.backend().device_mut(0).take_kernel_prof();
    let p1 = m.backend().device_mut(1).take_kernel_prof();
    m.backend().device_mut(0).set_kernel_prof(false);
    m.backend().device_mut(1).set_kernel_prof(false);
    print_prof("DECODE depth ~150 (n_kv <= 2048)", wall_ms, &p0, &p1);

    // 3. Prefill 2048 tokens (also gets us to depth > 2048 for sparse MQA!)
    m.reset();
    m.backend().set_pass_replay(replay).unwrap();
    let p2500: Vec<u32> = (0..2500).map(|i| 1000 + (i * 31) % 50000).collect();
    let tp = Instant::now();
    m.eval_k(&p2500, 16).unwrap();
    let dt_p = tp.elapsed().as_secs_f64();
    println!(
        "\nprefill 2500 tok: {:.1} ms ({:.1} tok/s)",
        dt_p * 1e3,
        2500.0 / dt_p
    );

    // 4. Steady-state decode at depth 2500 (sparse MQA, n_kv > 2048)
    for i in 0..5 {
        m.eval_k(&[5000 + i], 16).unwrap();
    }
    let l0 = m.backend().launch_count();
    let t_d2 = Instant::now();
    for i in 0..reps {
        m.eval_k(&[6000 + i as u32], 16).unwrap();
    }
    let dt_d2 = t_d2.elapsed().as_secs_f64();
    let launches2 = (m.backend().launch_count() - l0) / reps as u64;
    println!(
        "decode (depth ~2520, sparse MQA): {:.2} ms/tok ({:.1} tok/s), {} launches/tok",
        dt_d2 / reps as f64 * 1e3,
        reps as f64 / dt_d2,
        launches2,
    );

    // 5. Per-kernel profile of 1 sparse decode pass
    m.backend().set_pass_replay(false).unwrap();
    m.backend().device_mut(0).set_kernel_prof(true);
    m.backend().device_mut(1).set_kernel_prof(true);
    let tw2 = Instant::now();
    m.eval_k(&[7000], 16).unwrap();
    let wall_ms2 = tw2.elapsed().as_secs_f64() * 1e3;
    let p0 = m.backend().device_mut(0).take_kernel_prof();
    let p1 = m.backend().device_mut(1).take_kernel_prof();
    m.backend().device_mut(0).set_kernel_prof(false);
    m.backend().device_mut(1).set_kernel_prof(false);
    print_prof("DECODE depth ~2550 (sparse MQA)", wall_ms2, &p0, &p1);
}

fn print_prof(
    title: &str,
    wall_ms: f64,
    p0: &[(&'static str, u64, u64)],
    p1: &[(&'static str, u64, u64)],
) {
    let mut agg: HashMap<&'static str, (u64, u64, u64, u64)> = HashMap::new();
    let mut s0 = 0u64;
    let mut s1 = 0u64;
    for &(k, ns, n) in p0 {
        s0 += ns;
        let e = agg.entry(k).or_default();
        e.0 += ns;
        e.1 += n;
    }
    for &(k, ns, n) in p1 {
        s1 += ns;
        let e = agg.entry(k).or_default();
        e.2 += ns;
        e.3 += n;
    }
    let mut rows: Vec<_> = agg.into_iter().collect();
    rows.sort_by(|a, b| (b.1 .0 + b.1 .2).cmp(&(a.1 .0 + a.1 .2)));
    let tot = (s0 + s1) as f64 / 1e6;
    println!(
        "\n=== {title}: GPU0={:.2}ms GPU1={:.2}ms SUM={tot:.2}ms (sync-wall={wall_ms:.2}ms) ===",
        s0 as f64 / 1e6,
        s1 as f64 / 1e6
    );
    println!(
        "{:<34} {:>8} {:>6} {:>7} {:>8} {:>8}",
        "kernel", "total_ms", "calls", "us/call", "gpu0_ms", "gpu1_ms"
    );
    for (k, (ns0, n0, ns1, n1)) in rows.into_iter().take(28) {
        let tot_ns = ns0 + ns1;
        let n = n0 + n1;
        println!(
            "{:<34} {:>8.3} {:>6} {:>7.1} {:>8.3} {:>8.3}",
            k,
            tot_ns as f64 / 1e6,
            n,
            tot_ns as f64 / 1e3 / n as f64,
            ns0 as f64 / 1e6,
            ns1 as f64 / 1e6,
        );
    }
}
