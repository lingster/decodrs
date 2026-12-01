//! Micro-benchmark of the NVIDIA backend on the model's real matrix shapes.
//!
//!   cargo run --release -p bonsai-gpu --example bench            # summary
//!   cargo run --release -p bonsai-gpu --example bench -- sweep   # mat-vec geometry sweep
//!
//! Reports µs per PTQ1_0 mat-vec (n_tok = 1), ms per 256-token batch, and what
//! the linear layers alone imply for a full 64-layer token.

use std::time::Instant;

use bonsai_gpu::host::Rng;
use bonsai_gpu::nv::linear::MatvecTune;
use bonsai_gpu::nv::{NvBackend, NvOptions, PtqLayout};
use bonsai_gpu::{ptq, Backend, PtqMat};

/// (name, rows, cols, uses per GDN layer, uses per attention layer, uses per token)
const SHAPES: &[(&str, usize, usize, usize, usize, usize)] = &[
    ("ffn_up/gate 5120->17408", 17408, 5120, 2, 2, 0),
    ("ffn_down 17408->5120", 5120, 17408, 1, 1, 0),
    ("attn_qkv 5120->10240", 10240, 5120, 1, 0, 0),
    ("attn_gate 5120->6144", 6144, 5120, 1, 0, 0),
    ("ssm_out/attn_out 6144->5120", 5120, 6144, 1, 1, 0),
    ("attn_q 5120->12288", 12288, 5120, 0, 1, 0),
    ("attn_k/v 5120->1024", 1024, 5120, 0, 2, 0),
    ("lm_head 5120->248320", 248320, 5120, 0, 0, 1),
];
const N_GDN: usize = 48;
const N_ATTN: usize = 16;

struct Loaded {
    w: PtqMat,
    x: bonsai_gpu::Buf,
    y: bonsai_gpu::Buf,
    bytes: usize,
}

fn load(nv: &mut NvBackend, rows: usize, cols: usize, max_tok: usize) -> Loaded {
    let mut rng = Rng(rows as u64 * 31 + cols as u64);
    let data = ptq::random_matrix_fast(&mut rng, rows, cols);
    let w = nv.load_ptq1_0(&data, rows, cols).unwrap();
    let xv = rng.normals(max_tok * cols, 1.0);
    let x = nv.alloc_f32(&xv).unwrap();
    let y = nv.alloc(max_tok * rows * 4).unwrap();
    Loaded { w, x, y, bytes: data.len() }
}

fn unload(nv: &mut NvBackend, l: Loaded) {
    nv.free(l.w.buf).unwrap();
    nv.free(l.x).unwrap();
    nv.free(l.y).unwrap();
}

/// Seconds per call of `linear_ptq1_0` with `n_tok` tokens (back-to-back
/// launches, one sync at the end).
fn time_linear(nv: &mut NvBackend, l: &Loaded, n_tok: usize, reps: usize) -> f64 {
    // The card idles in a low power state; give it ~0.2 s of this workload
    // before timing so clocks have ramped, then take the best of 5 batches.
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < 0.2 {
        for _ in 0..10 {
            nv.linear_ptq1_0(&l.w, l.x.into(), l.y.into(), n_tok).unwrap();
        }
        nv.sync().unwrap();
    }
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..reps {
            nv.linear_ptq1_0(&l.w, l.x.into(), l.y.into(), n_tok).unwrap();
        }
        nv.sync().unwrap();
        best = best.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    best
}

fn sweep(layout: PtqLayout) {
    let mut o = NvOptions::default();
    o.ptq_layout = layout;
    let mut nv = NvBackend::with_options(o).expect("NVIDIA backend");
    println!("== mat-vec geometry sweep, layout {:?} ==", layout);
    for &(name, rows, cols, ..) in &SHAPES[..3] {
        let l = load(&mut nv, rows, cols, 1);
        println!("{} ({:.1} MB)", name, l.bytes as f64 / 1e6);
        let mut best = (f64::MAX, MatvecTune::default());
        for threads in [256u32, 512, 768] {
            for nj in [2u32, 4, 5, 6, 7, 8] {
                let mut line = format!("  T={:4} nj={}:", threads, nj);
                for kc in [1u32, 2, 3, 4, 6, 8] {
                    if kc as usize > cols / 128 {
                        continue;
                    }
                    let tune = MatvecTune { threads, nj, kc, skip: 0 };
                    nv.set_matvec_tune(tune);
                    let s = time_linear(&mut nv, &l, 1, 50);
                    line += &format!(" kc{}={:.0}", kc, s * 1e6);
                    if s < best.0 {
                        best = (s, tune);
                    }
                }
                println!("{}", line);
            }
        }
        println!("  best {:.1} us = {:.0} GB/s with {:?}", best.0 * 1e6, l.bytes as f64 / best.0 / 1e9, best.1);
        nv.set_matvec_tune(MatvecTune::default());
        unload(&mut nv, l);
    }
}

/// Raw read ceiling: threads stream 28-byte records with 7 u32 loads each.
fn ceiling() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let bytes = 512usize << 20;
    let buf = nv.alloc(bytes).unwrap();
    let n_rec = bytes / 28;
    for (threads, rpt) in [(256u32, 1u32), (256, 4), (512, 4), (512, 16), (1024, 16), (256, 64), (512, 64), (1024, 64), (1024, 256)] {
        let n_thr = n_rec / rpt as usize;
        let out = nv.alloc(n_thr * 4 + 4096).unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            nv.bench_read(buf, n_rec, out, threads, rpt).unwrap();
            nv.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("read ceiling: {} threads/CTA, {} records/thread: {:.0} GB/s", threads, rpt, bytes as f64 / best / 1e9);
        nv.free(out).unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "parts") {
        let mut nv = NvBackend::new().expect("NVIDIA backend");
        for &(name, rows, cols, ..) in &SHAPES[..2] {
            let l = load(&mut nv, rows, cols, 1);
            for (threads, nj, kc) in [(512u32, 6u32, 4u32), (512, 4, 3), (256, 8, 3), (512, 7, 1), (512, 7, 8)] {
                let mut t = [0f64; 3];
                for skip in 0..3 {
                    nv.set_matvec_tune(MatvecTune { threads, nj, kc, skip });
                    t[skip as usize] = (0..3).map(|_| time_linear(&mut nv, &l, 1, 300)).fold(f64::MAX, f64::min) * 1e6;
                }
                println!("{} T={} nj={} kc={}: both {:.1} us, reduce only {:.1}, matvec only {:.1}", name, threads, nj, kc, t[0], t[1], t[2]);
            }
            unload(&mut nv, l);
        }
        return;
    }
    if args.iter().any(|a| a == "ceiling") {
        ceiling();
        return;
    }
    if args.iter().any(|a| a == "sweep") {
        sweep(PtqLayout::BlockMajor);
        if args.iter().any(|a| a == "row") {
            sweep(PtqLayout::RowMajor);
        }
        return;
    }
    let mut nv = match NvBackend::new() {
        Ok(nv) => nv,
        Err(e) => {
            eprintln!("no NVIDIA backend: {}", e);
            return;
        }
    };
    let info = nv.info().clone();
    println!(
        "device: {} (sm_{}{}, {} SMs, {:.1} GiB), driver API {}, kernels: {}",
        info.name,
        info.cc_major,
        info.cc_minor,
        info.sm_count,
        info.total_mem as f64 / (1u64 << 30) as f64,
        info.driver_version,
        if info.precompiled { "ptxas SASS" } else { "driver-JIT PTX" }
    );
    println!("ptq layout: {:?}, mma from n_tok >= {}", nv.options().ptq_layout, nv.options().mma_min_tokens);
    println!();
    const NB: usize = 256;
    println!(
        "{:<30} {:>8} {:>10} {:>7} {:>11} {:>12} {:>10}",
        "matrix", "MB", "us/matvec", "GB/s", "plan", "ms/256tok", "TMAC/s"
    );
    let mut tok_us = 0.0;
    let mut tok_bytes = 0usize;
    let mut batch_ms = 0.0;
    for &(name, rows, cols, per_gdn, per_attn, per_tok) in SHAPES {
        // the LM head only ever sees the last token
        let nb = if per_tok > 0 { 1 } else { NB };
        let l = load(&mut nv, rows, cols, nb);
        let reps = if rows > 100000 { 20 } else { 200 };
        let s = time_linear(&mut nv, &l, 1, reps);
        let plan = nv.plan_matvec(rows, cols / 128);
        let uses = per_gdn * N_GDN + per_attn * N_ATTN + per_tok;
        tok_us += s * 1e6 * uses as f64;
        tok_bytes += l.bytes * uses;
        let (bs, tmac) = if nb > 1 {
            let bs = time_linear(&mut nv, &l, nb, 3);
            batch_ms += bs * 1e3 * uses as f64;
            (format!("{:.2}", bs * 1e3), format!("{:.1}", (rows * cols * nb) as f64 / bs / 1e12))
        } else {
            batch_ms += s * 1e3;
            ("-".into(), "-".into())
        };
        println!(
            "{:<30} {:>8.1} {:>10.1} {:>7.0} {:>11} {:>12} {:>10}",
            name,
            l.bytes as f64 / 1e6,
            s * 1e6,
            l.bytes as f64 / s / 1e9,
            format!("{}x{}x{}", plan.threads, plan.nj, plan.kc),
            bs,
            tmac
        );
        unload(&mut nv, l);
    }
    println!();
    println!(
        "decode (n_tok = 1): all PTQ1_0 linears of one token = {:.2} ms ({:.2} GB of weights, {:.0} GB/s) -> {:.0} tok/s upper bound from linears alone",
        tok_us / 1e3,
        tok_bytes as f64 / 1e9,
        tok_bytes as f64 / (tok_us * 1e-6) / 1e9,
        1e6 / tok_us
    );
    println!(
        "prefill (n_tok = {}): all PTQ1_0 linears of one {}-token batch = {:.1} ms -> {:.0} tok/s upper bound from linears alone",
        NB,
        NB,
        batch_ms,
        NB as f64 / (batch_ms / 1e3)
    );
}
