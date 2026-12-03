//! Q8_0 / NVFP4 on the real Inkling-2-Mini GGUF (skipped when the file or
//! the device is missing): the host decoder against bonsai-gguf's
//! dequantisers, and the device kernels against the host definition on
//! real weights, real per-expert scales and real shapes.
mod common;
use bonsai_gguf::{nvfp4, quant, GgufFile};
use bonsai_gpu::host::Rng;
use bonsai_gpu::nv::NvBackend;
use bonsai_gpu::qmat::{dequantize_row, QFmt};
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
fn host_decoder_matches_bonsai_gguf() {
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
        let want = c.reference();
        same_bits(name, &c.run(&mut nv), &want);
        eprintln!("{name}: {fmt:?} {rows} x {cols} x {n_mat}, scale {:?}: device == host definition", scale.as_ref().map(|s| s[..3].to_vec()));
    }
}
