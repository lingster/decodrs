//! PTQ1_0 / dense linear ops: NVIDIA kernels vs the scalar CPU oracle.
mod common;
use bonsai_gpu::host::Rng;
use bonsai_gpu::nv::linear::MatvecTune;
use bonsai_gpu::nv::{NvBackend, NvOptions, PtqLayout};
use bonsai_gpu::{ptq, Backend};
use common::*;

/// y = W x for random genuine-format PTQ1_0 W; returns (cpu, gpu).
fn run_linear(nv: &mut NvBackend, rows: usize, cols: usize, n_tok: usize, seed: u64) -> (Vec<f32>, Vec<f32>, f32) {
    let mut cpu = bonsai_gpu::cpu::CpuBackend::new();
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
        let Ok(mut nv) = NvBackend::with_options(o) else { return };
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
