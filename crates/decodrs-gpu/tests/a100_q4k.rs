//! A100 (`sm_80`, 164 KiB shared memory/SM) 4-stage `cp.async` Q4_K `128x128`
//! bit-exactness and throughput benchmark (`q4k_mma_128x128_s4` /
//! `q4k_mma_128x128_glu_s4` vs 2-stage `q4k_mma_128x128`).
mod common;
use common::qfmt::x_for;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::{NvBackend, CUDA_ARCH};
use decodrs_gpu::qmat::{arith, random_matrix, QFmt};
use decodrs_gpu::Backend;
use std::time::Instant;

#[test]
fn a100_q4k_s4_bit_exact_and_bench() {
    if CUDA_ARCH != "sm_80" {
        eprintln!("skipping a100_q4k test (built for {CUDA_ARCH})");
        return;
    }
    let Some(mut nv) = NvBackend::try_new() else { return };
    if nv.info().max_smem_optin < 122_880 {
        eprintln!("skipping a100_q4k test (max_smem_optin={})", nv.info().max_smem_optin);
        return;
    }
    nv.set_q_kernels(QKernels::Mma);
    let mut rng = Rng(80);

    // Verify 100% bit-exactness for ng = 1, 2, 3, 4, 5, 32 (all ring edge cases!)
    for &(rows, cols, n) in &[
        (128usize, 128usize, 128usize), // ng = 1
        (256, 256, 128),                // ng = 2
        (256, 384, 128),                // ng = 3
        (256, 512, 128),                // ng = 4
        (384, 640, 140),                // ng = 5, non-multiple of 128 tokens
        (6656, 4096, 256),              // Muse-Glimmer / real shape
    ] {
        let w = random_matrix(QFmt::Q4K, &mut rng, rows, cols, 1);
        let m = nv.load_qmat(QFmt::Q4K, &w, rows, cols, 1, None).unwrap();
        let x = x_for(&mut rng, n, cols);
        let bx = nv.alloc_f32(&x).unwrap();
        let by2 = nv.alloc_f32(&vec![0.0; n * rows]).unwrap();
        let by4 = nv.alloc_f32(&vec![0.0; n * rows]).unwrap();

        std::env::set_var("DECODRS_A100_Q4K_S4", "0");
        nv.linear_q(&m, bx.into(), by2.into(), n).unwrap();
        let y2 = nv.download_f32(by2.into(), n * rows).unwrap();

        std::env::set_var("DECODRS_A100_Q4K_S4", "1");
        nv.linear_q(&m, bx.into(), by4.into(), n).unwrap();
        let y4 = nv.download_f32(by4.into(), n * rows).unwrap();

        assert_eq!(y2.len(), y4.len());
        let mut max_diff = 0.0f32;
        for (i, (&a, &b)) in y2.iter().zip(&y4).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch at {i} for {rows}x{cols} n={n}: 2-stage={a} vs 4-stage={b}");
            max_diff = max_diff.max((a - b).abs());
        }
        if rows <= 384 {
            let pairs: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
            let want = arith::reference(QFmt::Q4K, &w, rows, cols, None, &x, &pairs);
            let max_ref = y4.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_ref < 1e-3, "ref mismatch {max_ref} on {rows}x{cols} n={n}");
        }
        eprintln!("A100 Q4K 4-stage bit-exact {rows}x{cols} n={n}: max_diff={max_diff}");

        // Also test fused GLU (rows % 256 == 0)
        if rows % 256 == 0 && rows <= 512 {
            let nff = rows / 2;
            let bg2 = nv.alloc_f32(&vec![0.0; n * nff]).unwrap();
            let bg4 = nv.alloc_f32(&vec![0.0; n * nff]).unwrap();
            std::env::set_var("DECODRS_A100_Q4K_S4", "0");
            nv.linear_q_glu(&m, bx.into(), bg2.into(), n).unwrap();
            let g2 = nv.download_f32(bg2.into(), n * nff).unwrap();
            std::env::set_var("DECODRS_A100_Q4K_S4", "1");
            nv.linear_q_glu(&m, bx.into(), bg4.into(), n).unwrap();
            let g4 = nv.download_f32(bg4.into(), n * nff).unwrap();
            for (i, (&a, &b)) in g2.iter().zip(&g4).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "GLU bit mismatch at {i} for {rows}x{cols} n={n}: {a} vs {b}");
            }
            nv.free(bg2).unwrap();
            nv.free(bg4).unwrap();
        }
        nv.free(bx).unwrap();
        nv.free(by2).unwrap();
        nv.free(by4).unwrap();
        nv.free(m.buf).unwrap();
    }

    // Throughput comparison: 2-stage vs 4-stage on Muse-Glimmer / 30B dense shapes
    for &(rows, cols, n, glu) in &[
        (6656usize, 6656usize, 512usize, false),
        (26624, 6656, 512, true),
        (6656, 13312, 512, false),
    ] {
        let w = random_matrix(QFmt::Q4K, &mut rng, rows, cols, 1);
        let m = nv.load_qmat(QFmt::Q4K, &w, rows, cols, 1, None).unwrap();
        let x = x_for(&mut rng, n, cols);
        let bx = nv.alloc_f32(&x).unwrap();
        let out_rows = if glu { rows / 2 } else { rows };
        let by = nv.alloc_f32(&vec![0.0; n * out_rows]).unwrap();
        let flops = 2.0 * rows as f64 * cols as f64 * n as f64;
        for &(label, env_val) in &[("2-stage (60 KiB)", "0"), ("4-stage (121 KiB)", "1")] {
            std::env::set_var("DECODRS_A100_Q4K_S4", env_val);
            for _ in 0..3 {
                if glu {
                    nv.linear_q_glu(&m, bx.into(), by.into(), n).unwrap();
                } else {
                    nv.linear_q(&m, bx.into(), by.into(), n).unwrap();
                }
            }
            nv.sync().unwrap();
            let t0 = Instant::now();
            let iters = 20;
            for _ in 0..iters {
                if glu {
                    nv.linear_q_glu(&m, bx.into(), by.into(), n).unwrap();
                } else {
                    nv.linear_q(&m, bx.into(), by.into(), n).unwrap();
                }
            }
            nv.sync().unwrap();
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            eprintln!("bench Q4K {} {}x{} n={} {:20}: {:.3} ms ({:.1} TFLOPS)", if glu { "GLU" } else { "lin" }, rows, cols, n, label, dt * 1e3, flops / dt / 1e12);
        }
        nv.free(bx).unwrap();
        nv.free(by).unwrap();
        nv.free(m.buf).unwrap();
    }
    std::env::remove_var("DECODRS_A100_Q4K_S4");
}
