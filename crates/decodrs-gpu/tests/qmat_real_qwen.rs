//! The qwen4exp formats on the real files (`DECODRS_QWEN4_MODEL`: the
//! general build's first shard, `DECODRS_QWEN4_CODER_MODEL`: the coder's;
//! each skipped when unset or without a device): for every quantized
//! format in the file, its smallest matrix and its expert stacks, the
//! device kernels (few rows and tensor cores) give the host definition's
//! bits on real weights. Also prints how far the int8 activation rounding
//! moves a product from the exact f32 one on real weights (for the report).
mod common;
use common::qfmt::x_for;
use common::qmat::Case;
use decodrs_gguf::{GgufFile, TensorInfo};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{arith, dequantize_row, QFmt};
use std::collections::BTreeMap;
use std::path::Path;

fn open(var: &str) -> Option<GgufFile> {
    let p = std::env::var(var).ok()?;
    Path::new(&p).exists().then(|| GgufFile::open(Path::new(&p)).unwrap())
}

/// Per format: the smallest 2-D matrix and every expert-stack kind (one
/// stack of each name pattern).
fn picks(f: &GgufFile) -> Vec<&TensorInfo> {
    let mut small: BTreeMap<u32, &TensorInfo> = BTreeMap::new();
    let mut stacks: BTreeMap<(u32, String), &TensorInfo> = BTreeMap::new();
    for t in f.tensors() {
        let Some(fmt) = QFmt::from_ggml(t.ggml_type) else { continue };
        if t.dims.len() < 2 || t.dims[0] as usize % fmt.col_multiple() != 0 || t.name.contains("token_embd") {
            continue;
        }
        if t.dims.len() == 3 {
            let kind = t.name.split('.').nth(2).unwrap_or("").to_string();
            stacks.entry((t.ggml_type, kind)).or_insert(t);
        } else {
            let e = small.entry(t.ggml_type).or_insert(t);
            if t.dims[1] < e.dims[1] {
                *e = t;
            }
        }
    }
    small.into_values().chain(stacks.into_values()).collect()
}

fn device_bits(var: &str) {
    let Some(f) = open(var) else { return };
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(71);
    for t in picks(&f) {
        let fmt = QFmt::from_ggml(t.ggml_type).unwrap();
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let n_mat = t.dims.get(2).copied().unwrap_or(1) as usize;
        let per_slot = t.name.contains("down");
        let w = f.tensor_bytes(t);
        for (n_rows, kk) in [(1usize, QKernels::Auto), (3, QKernels::Mv), (40, QKernels::Mma)] {
            let k = if n_mat > 1 { 10 } else { 1 };
            let ids: Vec<u32> = (0..n_rows * k).map(|i| ((i * 37 + 11) % n_mat) as u32).collect();
            let x = x_for(&mut rng, if per_slot && n_mat > 1 { n_rows * k } else { n_rows }, cols);
            let experts = (n_mat > 1).then_some((&ids[..], k, per_slot));
            let c = Case { fmt, w, rows, cols, n_mat, scale: None, x: &x, n_rows, experts };
            nv.set_q_kernels(kk);
            c.check_bits(&format!("{} {kk:?} n={n_rows}", t.name), &c.run(&mut nv));
        }
        nv.set_q_kernels(QKernels::Auto);
        eprintln!("{}: {fmt:?} {rows} x {cols} x {n_mat}: device == host definition (1, 3, 40 rows)", t.name);
    }
}

#[test]
fn general_build_on_the_device() {
    device_bits("DECODRS_QWEN4_MODEL");
}

#[test]
fn coder_build_on_the_device() {
    device_bits("DECODRS_QWEN4_CODER_MODEL");
}

/// Relative L2 error of the device arithmetic (int8 activations) against
/// the exact f32 product, per format, on the first 512 rows of each pick.
#[test]
fn activation_rounding_error_on_real_weights() {
    for var in ["DECODRS_QWEN4_MODEL", "DECODRS_QWEN4_CODER_MODEL"] {
        let Some(f) = open(var) else { continue };
        let mut rng = Rng(72);
        for t in picks(&f) {
            let fmt = QFmt::from_ggml(t.ggml_type).unwrap();
            let (cols, rows) = (t.dims[0] as usize, (t.dims[1] as usize).min(512));
            let rb = fmt.row_bytes(cols);
            let w = &f.tensor_bytes(t)[..rows * rb];
            let x = rng.normals(4 * cols, 1.0);
            let act = arith::quantize_act(&x, cols);
            let (mut e2, mut y2) = (0f64, 0f64);
            let mut wf = vec![0f32; cols];
            for r in 0..rows {
                let row = &w[r * rb..(r + 1) * rb];
                dequantize_row(fmt, row, &mut wf);
                for tok in 0..4 {
                    let exact: f64 = wf.iter().zip(&x[tok * cols..(tok + 1) * cols]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let dev = arith::dot_row(fmt, row, &act, tok) as f64;
                    e2 += (dev - exact).powi(2);
                    y2 += exact * exact;
                }
            }
            let rel = (e2 / y2).sqrt();
            eprintln!("{var} {}: {fmt:?} relative L2 error of int8 activations {rel:.2e}", t.name);
            assert!(rel < 2e-2, "{}: rounding error {rel}", t.name);
        }
    }
}
