//! PTQ1_0 / dense linear ops: NVIDIA kernels vs the scalar CPU oracle.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::linear::MatvecTune;
use decodrs_gpu::nv::{NvBackend, NvOptions, PtqLayout};
#[allow(unused_imports)]
use decodrs_gpu::{ptq, Backend};
#[allow(unused_imports)]
use common::*;

/// y = W x for random genuine-format PTQ1_0 W; returns (cpu, gpu).
fn run_linear(nv: &mut NvBackend, rows: usize, cols: usize, n_tok: usize, seed: u64) -> (Vec<f32>, Vec<f32>, f32) {
    let mut cpu = decodrs_gpu::cpu::CpuBackend::new();
    let mut rng = Rng(seed);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    let x = rng.normals(n_tok * cols, 2.0);
    let (c, g) = both(&mut cpu, nv, |be| {
        let w = be.load_ptq1_0(&wq, rows, cols).unwrap();
        let bx = be.alloc_f32(&x).unwrap();
        let by = be.alloc(n_tok * rows * 4).unwrap();
        be.linear_ptq1_0(&w, bx.into(), by.into(), n_tok).unwrap();
        let y = be.download_f32(by.into(), n_tok * rows).unwrap();
        be.free(w.buf).unwrap();
        be.free(bx).unwrap();
        be.free(by).unwrap();
        y
    });
    let scale = rms(&c);
    (c, g, scale)
}

/// Exact-regime tolerance. Every term w*x is exact in f32 (w = ±d), so the
/// only error is f32 summation rounding: the kernel adds 5-term table
/// entries, 26 entries per block, then blocks, then chunk partials, each a
/// rounding of relative size 2^-24 on a partial sum. A generous bound is
/// n_adds * 2^-24 * rms(y) ~ (cols/5) * 6e-8 * rms(y); we allow 2e-5 * rms(y)
/// absolute plus 2e-5 relative, ~10x above what is observed.
fn check_exact(what: &str, c: &[f32], g: &[f32], scale: f32) {
    assert_close(what, g, c, 2e-5, 2e-5 * scale);
}

#[test]
fn matvec_small_shapes_both_layouts() {
    for layout in [PtqLayout::BlockMajor, PtqLayout::RowMajor] {
        let mut o = NvOptions::default();
        o.ptq_layout = layout;
        let Some(mut nv) = NvBackend::try_with_options(o) else { return };
        for (i, (rows, cols)) in [(1usize, 128usize), (3, 128), (48, 256), (700, 384), (513, 1280), (2049, 640), (5000, 256)].iter().enumerate() {
            let (c, g, s) = run_linear(&mut nv, *rows, *cols, 1, 100 + i as u64);
            check_exact(&format!("{:?} {}x{}", layout, rows, cols), &c, &g, s);
        }
    }
}

#[test]
fn matvec_geometry_sweep() {
    let Some((_, mut nv)) = backends() else { return };
    let (rows, cols) = (3000usize, 1536usize); // 12 k-blocks; several row chunks at small T*nj
    for threads in [256u32, 512, 768, 1024] {
        for nj in [1u32, 3, 4, 7, 8] {
            for kc in [1u32, 5, 12] {
                nv.set_matvec_tune(MatvecTune { threads, nj, kc, skip: 0 });
                let (c, g, s) = run_linear(&mut nv, rows, cols, 1, 7);
                check_exact(&format!("T={} nj={} kc={}", threads, nj, kc), &c, &g, s);
            }
        }
    }
}

#[test]
fn matvec_multi_token_and_offsets() {
    let Some((_, mut nv)) = backends() else { return };
    let (c, g, s) = run_linear(&mut nv, 1024, 512, 3, 21);
    check_exact("3 tokens", &c, &g, s);
}

#[test]
fn matvec_model_shapes() {
    let Some((_, mut nv)) = backends() else { return };
    // real qwen35 shapes: ffn_up (5120 -> 17408), ffn_down (17408 -> 5120), ssm_out (6144 -> 5120)
    for (rows, cols) in [(17408usize, 5120usize), (5120, 17408), (5120, 6144)] {
        let (c, g, s) = run_linear(&mut nv, rows, cols, 1, 5);
        check_exact(&format!("{}x{}", rows, cols), &c, &g, s);
    }
}

/// Batched (tensor-core) regime tolerance. Activations are rounded to f16:
/// each term d*x_i picks up a relative error uniform in +-2^-12 (half an ulp
/// of an 11-bit significand), i.e. sigma = 2^-12/sqrt(3) = 1.4e-4 per term.
/// With random signs the output is itself a sum of the same terms, so the
/// error of y is ~1.4e-4 * rms(y) (1 sigma), plus the tensor core's f32
/// accumulation. We allow 1.5e-3 * rms(y) absolute + 1.5e-3 relative, about
/// 10 sigma (the max over ~1e5..1e6 outputs sits near 5 sigma).
fn check_f16(what: &str, c: &[f32], g: &[f32], scale: f32) {
    assert_close(what, g, c, 1.5e-3, 1.5e-3 * scale);
    // and the typical error must really be at the f16 level
    let err: Vec<f32> = c.iter().zip(g).map(|(a, b)| a - b).collect();
    assert!(rms(&err) < 4e-4 * scale, "{}: rms error {:.3e} vs scale {:.3e}", what, rms(&err), scale);
}

#[test]
fn mma_batches_both_layouts() {
    for layout in [PtqLayout::BlockMajor, PtqLayout::RowMajor] {
        let mut o = NvOptions::default();
        o.ptq_layout = layout;
        o.mma_min_tokens = 1; // force the tensor-core path for every n_tok
        let Some(mut nv) = NvBackend::try_with_options(o) else { return };
        for (i, (rows, cols, n_tok)) in
            [(16usize, 128usize, 8usize), (1, 128, 1), (130, 256, 5), (257, 384, 17), (1000, 1280, 64), (300, 640, 67), (129, 256, 200)].iter().enumerate()
        {
            let (c, g, s) = run_linear(&mut nv, *rows, *cols, *n_tok, 300 + i as u64);
            check_f16(&format!("{:?} {}x{} n_tok={}", layout, rows, cols, n_tok), &c, &g, s);
        }
    }
}

/// The integer tensor-core kernel at both precisions, every CTA size, odd
/// shapes; and the error level each precision promises. Activations are
/// quantised per (token, 128-column block) to 4P bits with step
/// `max|x| / (2^(4P-1) - 1)`, i.e. uniform rounding noise of sigma =
/// step / sqrt(12) per term. For the Gaussian inputs here max|x| over a
/// block is ~2.8 sigma_x, so the relative output error is
/// 2.8 / (32767 sqrt 12) = 2.5e-5 for P = 4 and 2.8 / (2047 sqrt 12) = 3.9e-4
/// for P = 3; the product itself is exact integer arithmetic.
#[test]
fn s4_planes_precision_and_geometry() {
    let Some((_, mut nv)) = backends() else { return };
    nv.options_mut().mma_min_tokens = 1;
    for (planes, lo, hi) in [(4u32, 1.0e-5f32, 6.0e-5f32), (3, 2.0e-4, 8.0e-4)] {
        nv.options_mut().act_planes = planes;
        for warps in [0usize, 1, 3, 8, 13, 22] {
            nv.set_s4_warps(warps);
            for (i, (rows, cols, n_tok)) in [(700usize, 1280usize, 64usize), (300, 640, 67), (129, 256, 200), (33, 128, 9)].iter().enumerate() {
                let (c, g, s) = run_linear(&mut nv, *rows, *cols, *n_tok, 900 + i as u64);
                let what = format!("P={planes} warps={warps} {rows}x{cols} n_tok={n_tok}");
                let err: Vec<f32> = c.iter().zip(&g).map(|(a, b)| a - b).collect();
                let e = rms(&err) / s;
                assert!(e < hi, "{what}: rms error {e:.3e} x rms(y)");
                assert!(e > lo, "{what}: rms error {e:.3e} x rms(y) is below what {planes} planes can give: wrong kernel?");
                assert_close(&what, &g, &c, 10.0 * hi, 10.0 * hi * s);
            }
        }
    }
    nv.set_s4_warps(0);
}

/// The older f16 tensor-core kernel stays selectable (`act_planes = 0`).
#[test]
fn f16_kernel_still_works() {
    let Some((_, mut nv)) = backends() else { return };
    nv.options_mut().mma_min_tokens = 1;
    nv.options_mut().act_planes = 0;
    let (c, g, s) = run_linear(&mut nv, 300, 640, 67, 77);
    check_f16("f16 kernel 300x640 n_tok=67", &c, &g, s);
}

#[test]
fn mma_model_shape() {
    let Some((_, mut nv)) = backends() else { return };
    let (c, g, s) = run_linear(&mut nv, 5120, 6144, 32, 9);
    check_f16("5120x6144 n_tok=32", &c, &g, s);
}

#[test]
fn mma_saturates_instead_of_nan() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    nv.options_mut().mma_min_tokens = 1;
    let mut rng = Rng(77);
    let (rows, cols, n_tok) = (64usize, 256usize, 8usize);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.5);
    let mut x = rng.normals(n_tok * cols, 1.0);
    x[3] = 3.0e5; // beyond f16 range: must saturate to 65504, not become inf (inf * 0 = NaN)
    let w = nv.load_ptq1_0(&wq, rows, cols).unwrap();
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(n_tok * rows * 4).unwrap();
    nv.linear_ptq1_0(&w, bx.into(), by.into(), n_tok).unwrap();
    let y = nv.download_f32(by.into(), n_tok * rows).unwrap();
    assert!(y.iter().all(|v| v.is_finite()));
    // tokens 1.. are unaffected by the outlier in token 0
    x[3] = 0.0;
    let wc = cpu.load_ptq1_0(&wq, rows, cols).unwrap();
    let cx = cpu.alloc_f32(&x).unwrap();
    let cy = cpu.alloc(n_tok * rows * 4).unwrap();
    cpu.linear_ptq1_0(&wc, cx.into(), cy.into(), n_tok).unwrap();
    let yc = cpu.download_f32(cy.into(), n_tok * rows).unwrap();
    check_f16("rows of other tokens", &yc[rows..], &y[rows..], rms(&yc));
}

#[test]
fn stacked_matrix_split_outputs() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(55);
    // three projections of the same input, concatenated row-wise on disk order
    let (ra, rb, rc, cols) = (700usize, 130usize, 65usize, 640usize);
    let wa = ptq::random_matrix(&mut rng, ra, cols, 0.3);
    let wb = ptq::random_matrix(&mut rng, rb, cols, 0.3);
    let wc = ptq::random_matrix(&mut rng, rc, cols, 0.3);
    let stacked: Vec<u8> = [wa.clone(), wb.clone(), wc.clone()].concat();
    for n_tok in [1usize, 3, 4, 40] {
        // 1 and 3 use the exact mat-vec, 4 and 40 the tensor-core kernel
        let x = rng.normals(n_tok * cols, 2.0);
        for nseg in [3usize, 2] {
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let w = be.load_ptq1_0(&stacked, ra + rb + rc, cols).unwrap();
                let bx = be.alloc_f32(&x).unwrap();
                let ya = be.alloc(n_tok * ra * 4 + 8).unwrap();
                let yb = be.alloc(n_tok * (rb + rc) * 4 + 8).unwrap();
                let yc = be.alloc(n_tok * rc * 4 + 8).unwrap();
                if nseg == 3 {
                    be.linear_ptq1_0_split(&w, bx.into(), &[(ra, ya.into()), (rb, yb.into()), (rc, yc.into())], n_tok).unwrap();
                } else {
                    be.linear_ptq1_0_split(&w, bx.into(), &[(ra, ya.into()), (rb + rc, yb.into())], n_tok).unwrap();
                }
                // the separate matrices must give the same segments
                let sa = be.load_ptq1_0(&wa, ra, cols).unwrap();
                let ref_a = be.alloc(n_tok * ra * 4).unwrap();
                be.linear_ptq1_0(&sa, bx.into(), ref_a.into(), n_tok).unwrap();
                (
                    be.download_f32(ya.into(), n_tok * ra + 2).unwrap(),
                    be.download_f32(yb.into(), n_tok * (rb + rc) + 2).unwrap(),
                    be.download_f32(yc.into(), n_tok * rc + 2).unwrap(),
                    be.download_f32(ref_a.into(), n_tok * ra).unwrap(),
                )
            });
            let s = rms(&c.0);
            let what = format!("split n_tok={} nseg={}", n_tok, nseg);
            if n_tok < 4 {
                check_exact(&what, &c.0, &g.0, s);
                check_exact(&what, &c.1, &g.1, s);
                check_exact(&what, &c.2, &g.2, s);
            } else {
                check_f16(&what, &c.0, &g.0, s);
                check_f16(&what, &c.1, &g.1, s);
                check_f16(&what, &c.2, &g.2, s);
            }
            // nothing written past any segment
            assert_eq!(&g.0[n_tok * ra..], &[0.0, 0.0]);
            assert_eq!(&g.1[n_tok * if nseg == 3 { rb } else { rb + rc }..n_tok * (rb + rc) + 2].iter().filter(|v| **v != 0.0).count(), &0);
            // CPU: stacked == separate, exactly
            assert_eq!(&c.0[..n_tok * ra], &c.3[..]);
        }
    }
}

/// Matrices carved from a reserved pool behave like individually allocated
/// ones, the pool overflows into one shared slab, and freeing the last
/// pooled matrix returns the pool's (and the slab's) memory.
#[test]
fn reserved_weight_pool() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = decodrs_gpu::cpu::CpuBackend::new();
    let mut rng = Rng(909);
    // 40 matrices of ~0.46 MiB: 18 MiB in all. The driver would round each
    // up to 2 MiB (80 MiB); the pool is sized for 30 of them.
    let (rows, cols, n_mat) = (2048usize, 1024usize, 40usize);
    let bytes = ptq::mat_bytes(rows, cols);
    let x = rng.normals(cols, 2.0);
    // one product first: the backend keeps its partial-sum scratch buffer
    let _ = run_linear(&mut nv, rows, cols, 1, 908);
    let held0 = nv.allocated_bytes();
    nv.reserve_weights(30 * bytes).unwrap();
    cpu.reserve_weights(30 * bytes).unwrap(); // a no-op by default
    let datas: Vec<Vec<u8>> = (0..n_mat).map(|_| ptq::random_matrix(&mut rng, rows, cols, 0.3)).collect();
    let mats: Vec<_> = datas.iter().map(|d| nv.load_ptq1_0(d, rows, cols).unwrap()).collect();
    // one allocation for the first 30 (+ slack); the 10 that overflow share one
    // 32 MiB slab (`alloc_weights`) instead of taking a 2 MiB driver allocation each
    let used = nv.allocated_bytes() - held0;
    let (pool, slab) = (30 * bytes + (2 << 20), 32 << 20);
    assert!(used >= n_mat * bytes && used < pool + slab, "{} KiB held for {} KiB of matrices", used >> 10, (n_mat * bytes) >> 10);
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(rows * 4).unwrap();
    let cx = cpu.alloc_f32(&x).unwrap();
    let cy = cpu.alloc(rows * 4).unwrap();
    // first, a middle one, the last pooled, the first overflow, the last
    for i in [0usize, 13, 29, 30, 39] {
        nv.linear_ptq1_0(&mats[i], bx.into(), by.into(), 1).unwrap();
        let g = nv.download_f32(by.into(), rows).unwrap();
        let cw = cpu.load_ptq1_0(&datas[i], rows, cols).unwrap();
        cpu.linear_ptq1_0(&cw, cx.into(), cy.into(), 1).unwrap();
        let c = cpu.download_f32(cy.into(), rows).unwrap();
        check_exact(&format!("pooled matrix {i}"), &c, &g, rms(&c));
    }
    // free in an arbitrary order; a new reserve + load works in between
    for i in (0..n_mat).filter(|i| i % 2 == 0) {
        nv.free(mats[i].buf).unwrap();
    }
    nv.reserve_weights(2 * bytes).unwrap();
    let again = nv.load_ptq1_0(&datas[5], rows, cols).unwrap();
    nv.linear_ptq1_0(&mats[5], bx.into(), by.into(), 1).unwrap();
    let a = nv.download_f32(by.into(), rows).unwrap();
    nv.linear_ptq1_0(&again, bx.into(), by.into(), 1).unwrap();
    assert_eq!(a, nv.download_f32(by.into(), rows).unwrap(), "same matrix from two pools");
    for i in (0..n_mat).filter(|i| i % 2 == 1) {
        nv.free(mats[i].buf).unwrap();
    }
    for b in [again.buf, bx, by] {
        nv.free(b).unwrap();
    }
    assert_eq!(nv.allocated_bytes(), held0, "pool memory not returned");
}
