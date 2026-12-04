//! Debug aid: one prompt through the CPU reference (`Qwen3Model`) and the
//! batch pass on a chosen backend; prints the largest logit difference.
//!
//! `cargo run --release -p decodrs-model --example q3_check -- MODEL.gguf [cpu|nv] [ids...]`

use decodrs_api::Logits;
use decodrs_gpu::q3::Qwen3Ops;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Q3Entry, Qwen3Batch};
use decodrs_model::qwen3::Qwen3Model;

fn batch<B: Qwen3Ops>(path: &str, be: B, toks: &[u32]) -> Vec<f32> {
    let o = Q3BatchOptions { n_ctx: 2048, page_rows: 16, max_rows: 256, max_seqs: 4, budget_bytes: 256 << 20, keep_free: 0 };
    let mut b = Qwen3Batch::load(path, be, &o).unwrap();
    b.seq_open(0, 0).unwrap();
    let pages: Vec<u32> = (0..toks.len().div_ceil(16) as u32).collect();
    let r = b.eval(&[Q3Entry { seq: 0, pos: 0, tokens: toks, pages: &pages, logits: Some(0), decode: false }]).unwrap();
    match r.into_iter().next().unwrap().unwrap() {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => unreachable!(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let path = &a[1];
    let toks: Vec<u32> = if a.len() > 3 { a[3..].iter().map(|s| s.parse().unwrap()).collect() } else { vec![785] };
    let m = Qwen3Model::load(path).unwrap();
    let want = m.eval(&mut m.new_state(), &toks);
    let got = match a.get(2).map(|s| s.as_str()) {
        Some("cpu") => batch(path, decodrs_gpu::cpu::CpuBackend::new(), &toks),
        _ => batch(path, decodrs_gpu::nv::NvBackend::new().unwrap(), &toks),
    };
    let (mut w, mut wi) = (0f32, 0);
    for (i, (x, y)) in got.iter().zip(&want).enumerate() {
        if (x - y).abs() > w {
            (w, wi) = ((x - y).abs(), i);
        }
    }
    let am = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
    println!("max |d| {w} at {wi} (got {} want {}); argmax got {} want {}", got[wi], want[wi], am(&got), am(&want));
}
