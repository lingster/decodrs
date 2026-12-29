//! Ada Lovelace (`sm_89`: L4 / L40 / L40S / RTX 4090) native FP8 (`E4M3`)
//! Tensor Core (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`)
//! correctness and throughput verification for `NVFP4` and `MXFP4` (both dense
//! and grouped MoE expert calls). Skips cleanly on non-`sm_89` GPUs.
mod common;
use common::qfmt::{route, x_for};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::{NvBackend, CUDA_ARCH};
use decodrs_gpu::qmat::{arith, random_matrix, QFmt};
use decodrs_gpu::Backend;
use std::time::Instant;

fn rel_l2(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let (mut err2, mut ref2, mut max_abs) = (0.0f64, 0.0f64, 0.0f32);
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output {g} (want {w})");
        let d = (g - w).abs();
        max_abs = max_abs.max(d);
        err2 += (d as f64) * (d as f64);
        ref2 += (w as f64) * (w as f64);
    }
    ((err2 / ref2.max(1e-12)).sqrt() as f32, max_abs)
}

#[test]
fn sm89_fp8_dense_and_experts() {
    if CUDA_ARCH != "sm_89" {
        eprintln!("skipping sm89_fp8 test (built for {CUDA_ARCH})");
        return;
    }
    let Some(mut nv) = NvBackend::try_new() else { return };
    if (nv.info().cc_major, nv.info().cc_minor) < (8, 9) {
        eprintln!("skipping sm89_fp8 test (GPU cc {}.{})", nv.info().cc_major, nv.info().cc_minor);
        return;
    }
    std::env::set_var("DECODRS_SM89_FP8", "all");
    nv.set_q_kernels(QKernels::Mma);
    let mut rng = Rng(89);

    for fmt in [QFmt::Nvfp4, QFmt::Mxfp4] {
        // Dense shapes (including awkward row & token counts)
        for &(rows, cols, n) in &[(64usize, 256usize, 32usize), (192, 512, 40), (256, 1024, 64)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, 1);
            let m = nv.load_qmat(fmt, &w, rows, cols, 1, None).unwrap();
            let x = x_for(&mut rng, n, cols);
            let bx = nv.alloc_f32(&x).unwrap();
            let by = nv.alloc_f32(&vec![0.0; n * rows]).unwrap();
            nv.linear_q(&m, bx.into(), by.into(), n).unwrap();
            let got = nv.download_f32(by.into(), n * rows).unwrap();
            let pairs: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
            let want = arith::reference(fmt, &w, rows, cols, None, &x, &pairs);
            let (rl2, max_abs) = rel_l2(&got, &want);
            eprintln!("sm89 FP8 dense {fmt:?} {rows}x{cols} n={n}: rel_l2={rl2:.4} max_abs={max_abs:.4}");
            // E4M3 activation quantisation has ~1-2% rel L2 noise vs Q8_0
            assert!(rl2 < 0.04, "{fmt:?} dense {rows}x{cols} n={n}: rel_l2={rl2} too high");
            nv.free(bx).unwrap();
            nv.free(by).unwrap();
            nv.free(m.buf).unwrap();
        }

        // Grouped MoE experts
        let (rows, cols, n_mat, n, k) = (128usize, 512usize, 8usize, 48usize, 2usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        let scales: Vec<f32> = (0..n_mat).map(|i| 0.5 + 0.1 * i as f32).collect();
        let m = nv.load_qmat(fmt, &w, rows, cols, n_mat, Some(&scales)).unwrap();
        let x = x_for(&mut rng, n, cols);
        let ids = route(&mut rng, n, k, n_mat);
        let bx = nv.alloc_f32(&x).unwrap();
        let bi = nv.alloc(ids.len() * 4).unwrap();
        nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let by = nv.alloc_f32(&vec![0.0; n * k * rows]).unwrap();
        nv.linear_q_experts(&m, bx.into(), false, bi.into(), k, by.into(), n).unwrap();
        let got = nv.download_f32(by.into(), n * k * rows).unwrap();
        let pairs: Vec<(usize, usize)> = ids.iter().enumerate().map(|(p, &e)| (p / k, e as usize)).collect();
        let want = arith::reference(fmt, &w, rows, cols, Some(&scales), &x, &pairs);
        let (rl2, max_abs) = rel_l2(&got, &want);
        eprintln!("sm89 FP8 experts {fmt:?} {rows}x{cols}x{n_mat} n={n} k={k}: rel_l2={rl2:.4} max_abs={max_abs:.4}");
        assert!(rl2 < 0.04, "{fmt:?} experts: rel_l2={rl2} too high");
        nv.free(bx).unwrap();
        nv.free(bi).unwrap();
        nv.free(by).unwrap();
        nv.free(m.buf).unwrap();
        if let Some(sb) = m.scale {
            nv.free(sb).unwrap();
        }
    }

    // Throughput comparison: Ada FP8 (E4M3 m16n8k32) vs INT8 q_mma on 4096x4096
    // across token counts (decides where `DECODRS_SM89_FP8=1` turns FP8 on)
    for (fmt, n) in [QFmt::Nvfp4, QFmt::Mxfp4].into_iter().flat_map(|f| [64usize, 128, 256, 512, 1024].map(|n| (f, n))) {
        let (rows, cols) = (4096usize, 4096usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, 1);
        let m = nv.load_qmat(fmt, &w, rows, cols, 1, None).unwrap();
        let x = x_for(&mut rng, n, cols);
        let bx = nv.alloc_f32(&x).unwrap();
        let by = nv.alloc_f32(&vec![0.0; n * rows]).unwrap();
        let flops = 2.0 * rows as f64 * cols as f64 * n as f64;
        for &(label, env_val) in &[("q_mma (INT8)", "0"), ("FP8 E4M3 (sm_89)", "all")] {
            std::env::set_var("DECODRS_SM89_FP8", env_val);
            for _ in 0..3 {
                nv.linear_q(&m, bx.into(), by.into(), n).unwrap();
            }
            nv.sync().unwrap();
            let t0 = Instant::now();
            let iters = 20;
            for _ in 0..iters {
                nv.linear_q(&m, bx.into(), by.into(), n).unwrap();
            }
            nv.sync().unwrap();
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            eprintln!("bench {fmt:?} 4096x4096 n={n:<4} {label:22}: {:.3} ms ({:.1} TFLOPS)", dt * 1e3, flops / dt / 1e12);
        }
        nv.free(bx).unwrap();
        nv.free(by).unwrap();
        nv.free(m.buf).unwrap();
    }
    std::env::remove_var("DECODRS_SM89_FP8");
}
