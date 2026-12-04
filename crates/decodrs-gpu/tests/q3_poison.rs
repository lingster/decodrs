//! The 16-bit `q3_linear` kernels against stale state: before every device
//! call the registers of every SM hold NaN (`poison_registers_for_tests`),
//! inputs sit between NaN guards and the output starts as NaN (or a guarded
//! residual). A kernel that reads a register, a byte past its input or
//! leaves an output element unwritten produces NaN here. Every tile variant
//! (`DECODRS_Q3_GEMM`), with and without the fused input path
//! (`DECODRS_Q3_FUSE`) and the split over CTAs (`DECODRS_Q3_SPLIT`),
//! ragged rows and columns.

mod common;

use common::{backends, rms};
use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::q3::{Q3Linear, Q3Mat, Qwen3Ops};
use decodrs_gpu::{Backend, DType};

const GUARD: usize = 256;

fn guarded<B: Backend>(be: &mut B, v: &[f32]) -> decodrs_gpu::View {
    let mut all = vec![f32::NAN; v.len() + 2 * GUARD];
    all[GUARD..GUARD + v.len()].copy_from_slice(v);
    be.alloc_f32(&all).unwrap().at_f32(GUARD)
}

#[allow(clippy::too_many_arguments)]
fn run<B: Qwen3Ops>(be: &mut B, poison: &dyn Fn(&mut B), w: &[u8], rows: usize, cols: usize, glu: bool, x: &[f32], nw: Option<&[f32]>, res: Option<&[f32]>, m: usize) -> Vec<f32> {
    let parts: Vec<&[u8]> = if glu { vec![&w[..w.len() / 2], &w[w.len() / 2..]] } else { vec![w] };
    let mat = Q3Mat::Half(be.q3_load_half(DType::BF16, &parts, cols, glu).unwrap());
    let n = mat.out();
    let xv = guarded(be, x);
    let nv = nw.map(|v| guarded(be, v));
    let y = match res {
        Some(r) => guarded(be, r),
        None => guarded(be, &vec![f32::NAN; m * n]),
    };
    let tmp = be.alloc(mat.tmp_floats(m, nw.is_some(), res.is_some()).max(4) * 4).unwrap();
    let a = Q3Linear { w: &mat, x: xv, n_rows: m, norm: nv, eps: 1e-6, add: res.is_some(), y, tmp: tmp.into(), y_carried: false, x_carried: false };
    poison(be);
    be.q3_linear(&a).unwrap();
    be.download_f32(y, m * n).unwrap()
}

#[test]
fn q3_linear_poisoned() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(77);
    for (rows, cols, glu, norm, add) in [(200usize, 1024usize, false, true, false), (136, 2048, true, true, true), (520, 1024, false, false, true), (72, 3072, true, false, false), (100, 3072, false, false, true), (40, 2048, false, true, false)] {
        let parts = if glu { 2 } else { 1 };
        let w: Vec<u8> = rng.normals(parts * rows * cols, 0.05).iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        for m in [1usize, 13, 37, 150] {
            let n = rows;
            let x = rng.normals(m * cols, 1.5);
            let nw: Vec<f32> = rng.normals(cols, 0.2).iter().map(|v| 1.0 + v).collect();
            let res = rng.normals(m * n, 1.0);
            let (nwo, reso) = (norm.then_some(&nw[..]), add.then_some(&res[..]));
            let want = run(&mut cpu, &|_| {}, &w, rows, cols, glu, &x, nwo, reso, m);
            for (v, fuse, split) in ["t", "s", "n", "w", "m", "l", "t2", "t3", "n2", "n3"].iter().flat_map(|v| [(v, "0", "0"), (v, "1", "0"), (v, "0", "1")]) {
                std::env::set_var("DECODRS_Q3_GEMM", v);
                std::env::set_var("DECODRS_Q3_FUSE", fuse);
                std::env::set_var("DECODRS_Q3_SPLIT", split);
                let got = run(&mut nv, &|be: &mut decodrs_gpu::nv::NvBackend| be.poison_registers_for_tests().unwrap(), &w, rows, cols, glu, &x, nwo, reso, m);
                std::env::remove_var("DECODRS_Q3_GEMM");
                std::env::remove_var("DECODRS_Q3_FUSE");
                std::env::remove_var("DECODRS_Q3_SPLIT");
                let scale = rms(&want);
                for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                    assert!((g - e).abs() <= 3e-3 * scale + 1e-5 * e.abs(), "variant {v} fuse {fuse} split {split} {rows}x{cols} glu {glu} rows {m}: element {i}: got {g} want {e}");
                }
            }
        }
    }
}
