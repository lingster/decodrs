//! Tuning probes for the batched (prompt prefill) kernels.
//!
//! ```text
//! cargo run --release -p decodrs-gpu --example prefill_tune -- mma-ceiling
//! ```

use std::time::Instant;

use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{ptq, AttnArgs, Backend, DType, GdnArgs, NormKind};

/// Best-of-5 seconds per call of `f` (queued `reps` times, one sync).
fn time(nv: &mut NvBackend, reps: usize, mut f: impl FnMut(&mut NvBackend)) -> f64 {
    // the card idles at 210 MHz: bring the clocks up first
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < 0.25 {
        for _ in 0..4 {
            f(nv);
        }
        nv.sync().unwrap();
    }
    let mut best = f64::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..reps {
            f(nv);
        }
        nv.sync().unwrap();
        best = best.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    best
}

/// The model's batched linears: TMAC/s per kernel variant and CTA size.
/// `args`: optional n_tok (default 256).
fn linears(args: &[String]) {
    let n_tok: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(256);
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    // (name, rows, cols, calls per token)
    let shapes = [
        ("ffn gate+up 5120->34816", 34816usize, 5120usize, 64usize),
        ("ffn_down 17408->5120", 5120, 17408, 64),
        ("gdn qkv+gate 5120->16384", 16384, 5120, 48),
        ("ssm_out/attn_out 6144->5120", 5120, 6144, 64),
        ("attn q+k+v 5120->14336", 14336, 5120, 16),
    ];
    let variants: Vec<(u32, usize)> = vec![(0, 0), (4, 0), (4, 16), (4, 19), (3, 0), (3, 16), (3, 19)];
    print!("{:<30}", format!("ms per call, n_tok {n_tok}"));
    for (p, w) in &variants {
        print!(" {:>9}", if *p == 0 { "f16".to_string() } else { format!("p{p}/w{w}") });
    }
    println!();
    let mut total = vec![0f64; variants.len()];
    for (name, rows, cols, calls) in shapes {
        let mut rng = Rng(rows as u64 * 31 + cols as u64);
        let data = ptq::random_matrix_fast(&mut rng, rows, cols);
        let w = nv.load_ptq1_0(&data, rows, cols).unwrap();
        let x = nv.alloc_f32(&rng.normals(n_tok * cols, 1.0)).unwrap();
        let y = nv.alloc(n_tok * rows * 4).unwrap();
        print!("{name:<30}");
        let mut line2 = format!("{:<30}", "  TMAC/s");
        for (i, (p, wp)) in variants.iter().enumerate() {
            nv.options_mut().act_planes = *p;
            nv.set_s4_warps(*wp);
            let s = time(&mut nv, 3, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), n_tok).unwrap());
            total[i] += s * calls as f64;
            print!(" {:>9.3}", s * 1e3);
            line2.push_str(&format!(" {:>9.1}", (rows * cols * n_tok) as f64 / s / 1e12));
        }
        println!("\n{line2}");
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    print!("{:<30}", "all linears, ms per pass");
    for t in &total {
        print!(" {:>9.1}", t * 1e3);
    }
    println!();
}

/// Raw tensor-core throughput: register-only mma loops at several
/// occupancies (CTAs of 256 threads per SM).
fn mma_ceiling() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let sms = nv.info().sm_count;
    let out = nv.alloc(68 * 16 * 1024).unwrap();
    for (kind, name, mac) in [(0u32, "f16 m16n8k16", 2048f64), (1, "s8  m16n8k32", 4096.0), (2, "s4  m16n8k64", 8192.0)] {
        for per_sm in [1u32, 2, 4] {
            let ctas = sms * per_sm;
            let iters = 4000u32;
            let mut best = f64::MAX;
            for _ in 0..4 {
                let t = Instant::now();
                nv.bench_mma(kind, ctas, iters, out).unwrap();
                nv.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            let n_mma = ctas as f64 * 8.0 * iters as f64 * 8.0;
            println!("{name}: {per_sm} CTA x 8 warps per SM: {:.1} G mma/s = {:.1} TMAC/s", n_mma / best / 1e9, n_mma * mac / best / 1e12);
        }
    }
}

/// mma latency: G mma/s per SM-warp count with 1, 2, 4, 8 independent
/// accumulators per warp (a dependent mma must wait for the previous result).
fn mma_latency() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let sms = nv.info().sm_count;
    let out = nv.alloc(68 * 64 * 128).unwrap();
    println!("G mma/s (ceiling 29); rows: warps per SM, columns: independent accumulators per warp");
    for s4 in [false, true] {
        for warps in [1u32, 2, 4, 8, 16, 32] {
            let mut row = format!("{} {warps:>2} warps/SM:", if s4 { "s4 " } else { "f16" });
            for chains in [1u32, 2, 4, 8] {
                if s4 && chains == 4 {
                    continue;
                }
                let iters = 2000u32;
                let mut best = f64::MAX;
                for _ in 0..4 {
                    let t = Instant::now();
                    nv.bench_mma_chain(s4, chains, sms, warps, iters, out).unwrap();
                    nv.sync().unwrap();
                    best = best.min(t.elapsed().as_secs_f64());
                }
                let n_mma = sms as f64 * warps as f64 * iters as f64 * 8.0;
                row.push_str(&format!("  x{chains} {:>5.2}", n_mma / best / 1e9));
            }
            println!("{row}");
        }
    }
}

/// What the instructions around an mma cost: warp-instructions per cycle
/// and SM (at 1.9 GHz) for shared loads of several address patterns, FMA,
/// shuffles and integer work, at several occupancies.
fn ins_cost() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let sms = nv.info().sm_count;
    let out = nv.alloc(68 * 48 * 128).unwrap();
    let names = [
        "LDS.32  32 consecutive words",
        "LDS.32  one address, all lanes",
        "LDS.128 128 consecutive words",
        "LDS.128 one address, all lanes",
        "LDS.128 8 addresses x 4 lanes",
        "LDS.64  64 consecutive words",
        "FFMA (4 chains)",
        "SHFL + FADD (1 chain)",
        "IMUL (4 chains)",
        "STS.32  32 consecutive words",
    ];
    println!("G warp-instructions/s (whole card); columns: warps per SM");
    for (pat, name) in names.iter().enumerate() {
        let mut row = format!("{name:<32}");
        for warps in [1u32, 4, 8, 16, 32] {
            let iters = 4000u32;
            let mut best = f64::MAX;
            for _ in 0..4 {
                let t = Instant::now();
                nv.bench_ins(pat as u32, sms, warps, iters, out).unwrap();
                nv.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            let n = sms as f64 * warps as f64 * iters as f64 * 16.0;
            row.push_str(&format!("  {warps:>2}w {:>6.1}", n / best / 1e9));
        }
        println!("{row}");
    }
}

/// How much per-mma overhead (shared loads, integer work) the tensor cores
/// tolerate before throughput drops.
fn mma_overhead() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let sms = nv.info().sm_count;
    let out = nv.alloc(68 * 16 * 1024).unwrap();
    println!("G mma/s (ceiling 29.0), 8-warp CTAs; columns: integer instructions per mma");
    for s4 in [false, true] {
        for per_sm in [1u32, 2, 3, 4, 6] {
            for lds in 0..3u32 {
                let mut row = format!("{} {per_sm} CTA/SM, {lds} LDS/mma:", if s4 { "s4 " } else { "f16" });
                for alu in [0u32, 4, 8, 12] {
                    let ctas = sms * per_sm;
                    let iters = 3000u32;
                    let mut best = f64::MAX;
                    for _ in 0..3 {
                        let t = Instant::now();
                        nv.bench_mma_overhead(s4, lds, alu, ctas, iters, out).unwrap();
                        nv.sync().unwrap();
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    let n_mma = ctas as f64 * 8.0 * iters as f64 * 8.0;
                    row.push_str(&format!("  alu{alu:<2} {:>5.1}", n_mma / best / 1e9));
                }
                println!("{row}");
            }
        }
    }
}

/// Tensor-core attention at the model's geometry: ms per call and TMAC/s
/// (2 * n_tok * heads * keys * hd products) per depth and CTA size.
fn attn() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let mut rng = Rng(77);
    let (nh, nkv, hd) = (24usize, 4usize, 256usize);
    let max_kv = 16384usize;
    let kv = nv.alloc_f32(&rng.normals(max_kv * nkv * hd, 1.0)).unwrap();
    let kc = nv.alloc(max_kv * nkv * hd * 2).unwrap();
    let vc = nv.alloc(max_kv * nkv * hd * 2).unwrap();
    nv.store_f16(kv.into(), kc.into(), max_kv * nkv * hd).unwrap();
    nv.store_f16(kv.into(), vc.into(), max_kv * nkv * hd).unwrap();
    let q = nv.alloc_f32(&rng.normals(256 * nh * hd, 1.0)).unwrap();
    let out = nv.alloc(256 * nh * hd * 4).unwrap();
    println!("{:>6} {:>7} {:>6} {:>10} {:>8}", "n_tok", "n_kv", "warps", "ms/call", "TMAC/s");
    for (n_tok, n_kv) in [(256usize, 256usize), (256, 2048), (256, 8192), (256, 16384), (64, 8192), (16, 8192)] {
        for warps in [0usize, 3, 6] {
            nv.set_attn_mma_warps(warps);
            let args = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / 16.0 };
            let s = time(&mut nv, 4, |nv| nv.attention(&args).unwrap());
            // causal: query t sees n_kv - n_tok + t + 1 keys
            let keys = (n_kv - n_tok) as f64 + (n_tok as f64 + 1.0) / 2.0;
            println!("{:>6} {:>7} {:>6} {:>10.3} {:>8.1}", n_tok, n_kv, warps, s * 1e3, 2.0 * (n_tok * nh * hd) as f64 * keys / s / 1e12);
        }
    }
}

/// The gated-delta-net recurrence at the model's geometry (16 q/k heads,
/// 48 v heads, head dim 128): ms per call for both kernels.
fn gdn() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let mut rng = Rng(9);
    let (hk, hv, s, n) = (16usize, 48usize, 128usize, 256usize);
    let w = 2 * hk * s + hv * s;
    let qkv = nv.alloc_f32(&rng.normals(n * w, 1.0)).unwrap();
    let alpha = nv.alloc_f32(&rng.normals(n * hv, 3.0)).unwrap();
    let beta = nv.alloc_f32(&rng.normals(n * hv, 2.0)).unwrap();
    let dt = nv.alloc_f32(&rng.normals(hv, 1.0)).unwrap();
    let a = nv.alloc_f32(&(0..hv).map(|_| -0.05 - 0.3 * rng.uniform()).collect::<Vec<f32>>()).unwrap();
    let state = nv.alloc_f32(&rng.normals(hv * s * s, 0.2)).unwrap();
    let out = nv.alloc(n * hv * s * 4).unwrap();
    println!("{:>6} {:>12} {:>12}", "n_tok", "gdn_delta ms", "gdn_rows ms");
    for n_tok in [1usize, 4, 8, 16, 64, 256] {
        let args = GdnArgs { qkv: qkv.into(), alpha: alpha.into(), beta: beta.into(), dt_bias: dt.into(), a: a.into(), state: state.into(), out: out.into(), n_tok, hk, hv, s, eps: 1e-6 };
        let mut t = [0f64; 2];
        for (i, min) in [usize::MAX, 1].into_iter().enumerate() {
            nv.options_mut().gdn_rows_min_tokens = min;
            t[i] = time(&mut nv, 8, |nv| nv.gdn_delta(&args).unwrap());
        }
        println!("{:>6} {:>12.4} {:>12.4}", n_tok, t[0] * 1e3, t[1] * 1e3);
    }
}

/// The glue ops of a 256-token pass at the model's sizes, batch kernels
/// against the one-token kernels looped by the old paths: us per call.
fn glue() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let mut rng = Rng(3);
    let n = 256usize;
    let x = nv.alloc_f32(&rng.normals(n * 17408, 1.0)).unwrap();
    let g = nv.alloc_f32(&rng.normals(n * 17408, 1.0)).unwrap();
    let y = nv.alloc(n * 17408 * 4).unwrap();
    let y2 = nv.alloc(n * 17408 * 4).unwrap();
    let wn = nv.alloc_f32(&rng.normals(17408, 1.0)).unwrap();
    let signs = nv.alloc_f32(&(0..17408).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect::<Vec<f32>>()).unwrap();
    let wd = nv.alloc(48 * 5120 * 2).unwrap();
    let st = nv.alloc(10240 * 3 * 4).unwrap();
    let ck = nv.alloc_f32(&rng.normals(10240 * 4, 0.5)).unwrap();
    println!("{:<34} {:>10} {:>10}", "us per call, 256 tokens", "one-token", "batch");
    let mut run = |name: &str, f: &mut dyn FnMut(&mut NvBackend)| {
        let mut t = [0f64; 2];
        for (i, min) in [usize::MAX, 16].into_iter().enumerate() {
            nv.options_mut().glue_batch_min_tokens = min;
            t[i] = time(&mut nv, 8, |nv| f(nv));
        }
        println!("{:<34} {:>10.1} {:>10.1}", name, t[0] * 1e6, t[1] * 1e6);
    };
    run("linear_dense bf16 48x5120", &mut |nv| nv.linear_dense(wd.into(), DType::BF16, 48, 5120, x.into(), y.into(), n).unwrap());
    run("conv_silu 10240x4", &mut |nv| nv.conv_silu(x.into(), st.into(), ck.into(), y.into(), n, 10240, 4).unwrap());
    run("norm_hadamard 5120 (+ normed)", &mut |nv| nv.norm_hadamard(x.into(), Some(y2.into()), y.into(), n, 5120, Some(wn.into()), 1e-6, 1024, Some(signs.into())).unwrap());
    run("norm_hadamard 5120", &mut |nv| nv.norm_hadamard(x.into(), None, y.into(), n, 5120, Some(wn.into()), 1e-6, 1024, Some(signs.into())).unwrap());
    run("gated_fold ffn 17408", &mut |nv| nv.gated_fold(x.into(), Some(g.into()), y.into(), n, 17408, 1024, Some(signs.into()), None, None).unwrap());
    run("gated_fold gdn 6144 norm+regroup", &mut |nv| nv.gated_fold(x.into(), Some(g.into()), y.into(), n, 6144, 1024, Some(signs.into()), Some((wn.into(), 128, 1e-6)), Some((128, 16, 3))).unwrap());
    run("hadamard 6144", &mut |nv| nv.hadamard(x.into(), y.into(), n, 6144, 1024, Some(signs.into()), false).unwrap());
    run("norm heads 24x256 (stride 512)", &mut |nv| nv.norm(NormKind::Rms, x.into(), 512, y.into(), n * 24, 256, Some(wn.into()), 1e-6).unwrap());
    run("sigmoid_mul 6144", &mut |nv| nv.sigmoid_mul(g.into(), 512, x.into(), y.into(), n * 24, 256).unwrap());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("mma-ceiling") => mma_ceiling(),
        Some("mma-overhead") => mma_overhead(),
        Some("mma-latency") => mma_latency(),
        Some("ins-cost") => ins_cost(),
        Some("linears") => linears(&args[1..]),
        Some("attn") => attn(),
        Some("gdn") => gdn(),
        Some("glue") => glue(),
        _ => eprintln!("usage: prefill_tune mma-ceiling | mma-overhead | linears [n_tok]"),
    }
}
