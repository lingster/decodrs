//! Q8_0 / NVFP4 on the real Inkling-2-Mini GGUF (skipped when the file or
//! the device is missing): the host decoder against decodrs-gguf's
//! dequantisers, and the device kernels against the host definition on
//! real weights, real per-expert scales and real shapes.
mod common;
use decodrs_gguf::{nvfp4, quant, GgufFile};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{dequantize_row, QFmt};
use common::qmat::*;
use std::path::Path;

const GGUF: &str = "/data/cache/bonsai/inkling-gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf";

fn open() -> Option<GgufFile> {
    let p = std::env::var("INKLING_GGUF").unwrap_or_else(|_| GGUF.into());
    Path::new(&p).exists().then(|| GgufFile::open(Path::new(&p)).unwrap())
}

fn fmt_of(t: u32) -> QFmt {
    match t {
        8 => QFmt::Q8_0,
        40 => QFmt::Nvfp4,
        _ => panic!("type {t}"),
    }
}

#[test]
fn host_decoder_matches_decodrs_gguf() {
    let Some(f) = open() else { return };
    for name in ["blk.0.attn_k.weight", "output.weight", "blk.3.ffn_gate_up_exps.weight", "blk.21.ffn_down_exps.weight", "blk.19.ffn_down_exps.weight"] {
        let t = f.tensor(name).unwrap();
        let fmt = fmt_of(t.ggml_type);
        let cols = t.dims[0] as usize;
        let rb = fmt.row_bytes(cols);
        let bytes = f.tensor_bytes(t);
        let n_rows = bytes.len() / rb;
        for r in [0, 1, n_rows / 2, n_rows - 1] {
            let row = &bytes[r * rb..(r + 1) * rb];
            let mut want = vec![0f32; cols];
            match fmt {
                QFmt::Q8_0 => quant::dequantize_q8_0(row, &mut want),
                QFmt::Nvfp4 => nvfp4::dequantize_nvfp4(row, &mut want),
                f => unreachable!("{f:?} is not in the Inkling file"),
            }
            let mut got = vec![0f32; cols];
            dequantize_row(fmt, row, &mut got);
            same_bits(&format!("{name} row {r}"), &got, &want);
        }
    }
}

#[test]
fn real_weights_on_the_device() {
    let Some(f) = open() else { return };
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(7);
    // attention projection, two NVFP4 stacks with scales, one Q8_0 stack
    for (name, per_slot) in [("blk.5.attn_q.weight", false), ("blk.7.ffn_gate_up_exps.weight", false), ("blk.7.ffn_down_exps.weight", true), ("blk.22.ffn_gate_up_exps.weight", false)] {
        let t = f.tensor(name).unwrap();
        let fmt = fmt_of(t.ggml_type);
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let n_mat = t.dims.get(2).copied().unwrap_or(1) as usize;
        let scale = f.tensor(&name.replace(".weight", ".scale")).map(|s| f.dequantize_f32(s).unwrap());
        let w = f.tensor_bytes(t);
        let n_rows = 3;
        let k = if n_mat > 1 { 8 } else { 1 };
        let ids: Vec<u32> = (0..n_rows * k).map(|i| ((i * 37 + 11) % n_mat) as u32).collect();
        let x = rng.normals(if per_slot { n_rows * k } else { n_rows } * cols, 0.5);
        let experts = (n_mat > 1).then_some((&ids[..], k, per_slot));
        let c = Case { fmt, w, rows, cols, n_mat, scale: scale.as_deref(), x: &x, n_rows, experts };
        c.check_bits(name, &c.run(&mut nv));
        eprintln!("{name}: {fmt:?} {rows} x {cols} x {n_mat}, scale {:?}: device == host definition", scale.as_ref().map(|s| s[..3].to_vec()));
    }
}

/// Heavy-tailed activations: a normal times a log-normal scale (kurtosis
/// far above a Gaussian's), with four outlier channels 30x the rest, the
/// shape of a normed residual stream with outlier features.
fn heavy_tailed(rng: &mut Rng, n: usize, cols: usize) -> Vec<f32> {
    let mut x: Vec<f32> = (0..n * cols).map(|_| rng.normal() * (0.8 * rng.normal()).exp()).collect();
    for t in 0..n {
        for c in [7usize, 300, 1001, 2000] {
            if c < cols {
                x[t * cols + c] *= 30.0;
            }
        }
    }
    x
}

/// How far the int8 activation rounding moves the products from the exact
/// f32 definition (CPU backend) on real weights: relative L2 error per
/// output vector, and the worst |error| / rms of the exact output. Printed
/// for the report; the assertion only catches a broken rounding.
#[test]
fn activation_rounding_error_on_real_weights() {
    let Some(f) = open() else { return };
    let mut rng = Rng(31);
    for (name, m) in [("blk.5.attn_q.weight", 0usize), ("blk.5.attn_output.weight", 0), ("output.weight", 0), ("blk.7.ffn_gate_up_exps.weight", 3), ("blk.7.ffn_down_exps.weight", 3), ("blk.22.ffn_gate_up_exps.weight", 3), ("blk.22.ffn_down_exps.weight", 3)] {
        let t = f.tensor(name).unwrap();
        let fmt = fmt_of(t.ggml_type);
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let rb = fmt.row_bytes(cols);
        let use_rows = rows.min(1024);
        let w = &f.tensor_bytes(t)[m * rows * rb..][..use_rows * rb];
        for (dist, x) in [("normal", rng.normals(8 * cols, 1.0)), ("heavy", heavy_tailed(&mut rng, 8, cols))] {
            let act = decodrs_gpu::qmat::arith::quantize_act(&x, cols);
            let (mut worst_l2, mut worst_max) = (0f64, 0f64);
            let mut wf = vec![0f32; cols];
            for tok in 0..8 {
                let (mut e2, mut y2, mut emax) = (0f64, 0f64, 0f64);
                let mut errs = Vec::new();
                for r in 0..use_rows {
                    let row = &w[r * rb..(r + 1) * rb];
                    dequantize_row(fmt, row, &mut wf);
                    let exact: f64 = wf.iter().zip(&x[tok * cols..(tok + 1) * cols]).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let dev = decodrs_gpu::qmat::arith::dot_row(fmt, row, &act, tok) as f64;
                    e2 += (dev - exact).powi(2);
                    y2 += exact * exact;
                    errs.push((dev - exact).abs());
                }
                let rms = (y2 / use_rows as f64).sqrt();
                for e in errs {
                    emax = emax.max(e / rms);
                }
                worst_l2 = worst_l2.max((e2 / y2).sqrt());
                worst_max = worst_max.max(emax);
            }
            eprintln!("rounding error {name:<32} {fmt:?} {dist:<6}: rel L2 {worst_l2:.2e}, max |err|/rms {worst_max:.2e} (worst of 8 rows, {use_rows} outputs)");
            assert!(worst_l2 < 3e-2, "{name} {dist}: relative error {worst_l2}");
        }
    }
}
