//! K-quant (Q4_K, Q5_K, Q6_K) linears and embedding gather: NVIDIA kernels
//! vs the scalar CPU oracle, on synthetic matrices in the genuine format, on
//! the Gemma 4 12B shapes, and on tensors of the real file when it is there
//! (`BONSAI_GEMMA_GGUF`, default /home/ling/workarea/models/gemma-4-12B-it-Q4_K_M.gguf).
mod common;
use bonsai_gpu::cpu::CpuBackend;
use bonsai_gpu::host::Rng;
use bonsai_gpu::kq::{self, KqFormat};
use bonsai_gpu::nv::kquant::KqTune;
use bonsai_gpu::nv::NvBackend;
use bonsai_gpu::Backend;
use common::*;

fn linear(be: &mut dyn Backend, fmt: KqFormat, wq: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize) -> Vec<f32> {
    let w = be.load_kquant(wq, fmt.ggml_type(), rows, cols).unwrap();
    let bx = be.alloc_f32(x).unwrap();
    let by = be.alloc(n_tok * rows * 4).unwrap();
    be.linear_kquant(&w, bx.into(), by.into(), n_tok).unwrap();
    let y = be.download_f32(by.into(), n_tok * rows).unwrap();
    for b in [w.buf, bx, by] {
        be.free(b).unwrap();
    }
    y
}

/// sum_c |w[r,c] x[t,c]| rms over outputs: the scale rounding errors are relative to.
fn abs_scale(fmt: KqFormat, wq: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize) -> f32 {
    let mut w = vec![0f32; cols];
    let rb = kq::mat_bytes(fmt, 1, cols);
    let mut acc = 0f64;
    let step = (rows / 64).max(1);
    let mut n = 0;
    for r in (0..rows).step_by(step) {
        kq::dequantize(fmt, &wq[r * rb..(r + 1) * rb], &mut w);
        for t in 0..n_tok.min(2) {
            let s: f64 = w.iter().zip(&x[t * cols..(t + 1) * cols]).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
            acc += s * s;
            n += 1;
        }
    }
    (acc / n as f64).sqrt() as f32
}

/// Exact-regime check. The codes are integers, so `q*x` is exact up to one
/// f32 rounding per product and per add; the kernel sums 32 (Q6_K: 16)
/// products per group, scales the group sum once, and for Q4_K / Q5_K
/// subtracts `dmin*m*S`. Every step is a relative rounding of 6e-8 on a
/// partial sum bounded by `A = sum |w x|` (plus `|dmin m| sum |x|`, of the
/// same size), and a few hundred of them accumulate like a random walk:
/// ~1e-6 * A observed. The bound is 2e-5 * A absolute.
fn check_exact(what: &str, c: &[f32], g: &[f32], a: f32) {
    assert_close(what, g, c, 0.0, 2e-5 * a);
}

fn run(nv: &mut NvBackend, fmt: KqFormat, rows: usize, cols: usize, n_tok: usize, seed: u64, what: &str) {
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(seed);
    let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
    // a non-zero mean makes the minimum term of Q4_K / Q5_K matter
    let x: Vec<f32> = rng.normals(n_tok * cols, 1.5).iter().map(|v| v + 0.4).collect();
    let c = linear(&mut cpu, fmt, &wq, rows, cols, &x, n_tok);
    let g = linear(nv, fmt, &wq, rows, cols, &x, n_tok);
    let a = abs_scale(fmt, &wq, rows, cols, &x, n_tok);
    check_exact(&format!("{} {:?} {}x{} n_tok={}", what, fmt, rows, cols, n_tok), &c, &g, a);
}

fn exact(nv: &mut NvBackend) {
    nv.options_mut().kq_mma_min_tokens = usize::MAX;
}

#[test]
fn matvec_small_and_odd_shapes() {
    let Some((_, mut nv)) = backends() else { return };
    exact(&mut nv);
    for fmt in KqFormat::ALL {
        for (i, (rows, cols)) in [(1usize, 256usize), (3, 256), (31, 512), (32, 256), (33, 512), (70, 768), (513, 1280), (2049, 512), (5000, 256)].iter().enumerate() {
            for n_tok in [1usize, 2, 7] {
                run(&mut nv, fmt, *rows, *cols, n_tok, 100 + i as u64, "small");
            }
        }
    }
}

#[test]
fn matvec_geometry_sweep() {
    let Some((_, mut nv)) = backends() else { return };
    exact(&mut nv);
    let (rows, cols) = (1000usize, 1536usize); // 6 k-blocks, 32 row chunks (the last partial)
    for fmt in KqFormat::ALL {
        for threads in [32u32, 64, 96, 160, 256] {
            for kc in [1u32, 2, 4, 6] {
                nv.set_kq_tune(KqTune { threads, kc, probe: 0 });
                for n_tok in [1usize, 2, 9] {
                    run(&mut nv, fmt, rows, cols, n_tok, 7, &format!("T={threads} kc={kc}"));
                }
            }
        }
    }
    nv.set_kq_tune(KqTune::default());
}

#[test]
fn matvec_many_tokens_exact_path() {
    let Some((_, mut nv)) = backends() else { return };
    exact(&mut nv);
    for fmt in KqFormat::ALL {
        for n_tok in [8usize, 19, 256] {
            run(&mut nv, fmt, 300, 768, n_tok, 31, "exact batch");
        }
    }
}

/// (name, format, rows, cols) of every matrix kind in Gemma 4 12B Q4_K_M.
pub const GEMMA: &[(&str, KqFormat, usize, usize)] = &[
    ("attn_q swa", KqFormat::Q4K, 4096, 3840),
    ("attn_q swa", KqFormat::Q6K, 4096, 3840),
    ("attn_q full", KqFormat::Q6K, 8192, 3840),
    ("attn_k swa", KqFormat::Q5K, 2048, 3840),
    ("attn_k full", KqFormat::Q5K, 512, 3840),
    ("attn_v", KqFormat::Q4K, 2048, 3840),
    ("attn_v", KqFormat::Q6K, 2048, 3840),
    ("attn_output swa", KqFormat::Q5K, 3840, 4096),
    ("attn_output full", KqFormat::Q5K, 3840, 8192),
    ("ffn_gate/up", KqFormat::Q4K, 15360, 3840),
    ("ffn_down", KqFormat::Q4K, 3840, 15360),
    ("ffn_down", KqFormat::Q6K, 3840, 15360),
];

#[test]
fn matvec_gemma_shapes() {
    let Some((_, mut nv)) = backends() else { return };
    exact(&mut nv);
    for (i, (name, fmt, rows, cols)) in GEMMA.iter().enumerate() {
        for n_tok in [1usize, 2] {
            run(&mut nv, *fmt, *rows, *cols, n_tok, 500 + i as u64, name);
        }
    }
    // 7 tokens on the two largest kinds (the CPU oracle is the slow part)
    run(&mut nv, KqFormat::Q4K, 15360, 3840, 7, 77, "ffn_gate/up");
    run(&mut nv, KqFormat::Q6K, 3840, 15360, 7, 78, "ffn_down");
}

/// The tied output head: one upload of token_embd (262144 x 3840, Q6_K)
/// serves the logits mat-vec and the embedding gather.
#[test]
fn tied_head_and_gather_share_one_upload() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    exact(&mut nv);
    let (fmt, rows, cols) = (KqFormat::Q6K, 262144usize, 3840usize);
    let mut rng = Rng(900);
    let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
    let x = rng.normals(cols, 1.0);
    let ids = [0u32, 1, 31, 32, 2, 262143, 131072, 99999, 2];
    let w = nv.load_kquant(&wq, fmt.ggml_type(), rows, cols).unwrap();
    assert!(nv.size_of(w.buf).unwrap() <= wq.len() + wq.len() / 100, "device copy must stay within 1% of the on-disk size");
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(rows * 4).unwrap();
    let be = nv.alloc(ids.len() * cols * 4).unwrap();
    nv.linear_kquant(&w, bx.into(), by.into(), 1).unwrap();
    nv.embed_kquant(&w, &ids, be.into()).unwrap();
    let g = nv.download_f32(by.into(), rows).unwrap();
    let ge = nv.download_f32(be.into(), ids.len() * cols).unwrap();
    // oracle: logits for a spread of rows (the full product takes the scalar oracle ~10 s; do it all)
    let c = linear(&mut cpu, fmt, &wq, rows, cols, &x, 1);
    let a = abs_scale(fmt, &wq, rows, cols, &x, 1);
    check_exact("tied head 262144x3840", &c, &g, a);
    let rb = kq::mat_bytes(fmt, 1, cols);
    for (t, id) in ids.iter().enumerate() {
        let mut want = vec![0f32; cols];
        kq::dequantize(fmt, &wq[*id as usize * rb..][..rb], &mut want);
        assert!(ge[t * cols..(t + 1) * cols].iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "gather row {id}");
    }
    assert!(nv.embed_kquant(&w, &[rows as u32], be.into()).is_err());
}

#[test]
fn embed_is_bit_identical_to_the_dequantiser() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(77);
    for fmt in KqFormat::ALL {
        for (rows, cols) in [(1usize, 256usize), (70, 768), (1000, 3840)] {
            let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
            for n in [1usize, 2, 7, 256] {
                let ids: Vec<u32> = (0..n).map(|i| if i == 0 { rows as u32 - 1 } else { (rng.next_u64() % rows as u64) as u32 }).collect();
                let (c, g) = both(&mut cpu, &mut nv, |be| {
                    let w = be.load_kquant(&wq, fmt.ggml_type(), rows, cols).unwrap();
                    let by = be.alloc(n * cols * 4).unwrap();
                    be.embed_kquant(&w, &ids, by.into()).unwrap();
                    let y = be.download_f32(by.into(), n * cols).unwrap();
                    be.free(w.buf).unwrap();
                    be.free(by).unwrap();
                    y
                });
                let bad = c.iter().zip(&g).position(|(a, b)| a.to_bits() != b.to_bits());
                assert!(bad.is_none(), "{:?} {}x{} n={}: element {:?} differs", fmt, rows, cols, n, bad);
            }
        }
    }
}

/// The dequantisers of this crate against the ones in `bonsai-gguf` (which
/// are verified against llama.cpp's gguf-py on the Gemma file).
#[test]
fn dequantisers_agree_with_bonsai_gguf() {
    let mut rng = Rng(5);
    for fmt in KqFormat::ALL {
        let data = kq::random_matrix(&mut rng, fmt, 9, 1024);
        let mut ours = vec![0f32; 9 * 1024];
        kq::dequantize(fmt, &data, &mut ours);
        let mut theirs = vec![0f32; 9 * 1024];
        match fmt {
            KqFormat::Q4K => bonsai_gguf::quant::dequantize_q4_k(&data, &mut theirs),
            KqFormat::Q5K => bonsai_gguf::quant::dequantize_q5_k(&data, &mut theirs),
            KqFormat::Q6K => bonsai_gguf::quant::dequantize_q6_k(&data, &mut theirs),
        }
        assert!(ours.iter().zip(&theirs).all(|(a, b)| a.to_bits() == b.to_bits()), "{:?}", fmt);
    }
}

/// Real tensors of the model file, one per (kind, format): the mat-vec
/// against the oracle on the real weight statistics, and the gather.
#[test]
fn real_gemma_tensors() {
    let path = std::env::var("BONSAI_GEMMA_GGUF").unwrap_or_else(|_| "/home/ling/workarea/models/gemma-4-12B-it-Q4_K_M.gguf".into());
    let Ok(f) = bonsai_gguf::GgufFile::open(std::path::Path::new(&path)) else {
        eprintln!("real_gemma_tensors skipped: {} not readable", path);
        return;
    };
    let Some((mut cpu, mut nv)) = backends() else { return };
    exact(&mut nv);
    let mut rng = Rng(3);
    let mut seen = std::collections::HashSet::new();
    let mut n = 0;
    for t in f.tensors() {
        let Some(fmt) = KqFormat::from_ggml(t.ggml_type) else { continue };
        if t.dims.len() != 2 || t.name == "token_embd.weight" {
            continue;
        }
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        if !seen.insert((fmt, rows, cols)) {
            continue;
        }
        let wq = f.tensor_bytes(t);
        for n_tok in [1usize, 2] {
            let x = rng.normals(n_tok * cols, 1.0);
            let c = linear(&mut cpu, fmt, wq, rows, cols, &x, n_tok);
            let g = linear(&mut nv, fmt, wq, rows, cols, &x, n_tok);
            let a = abs_scale(fmt, wq, rows, cols, &x, n_tok);
            check_exact(&format!("{} {:?} {}x{} n_tok={}", t.name, fmt, rows, cols, n_tok), &c, &g, a);
        }
        n += 1;
    }
    assert!(n >= 10, "expected the Gemma matrix kinds, found {n}");
    // the embedding table: gather of real rows, and a few logits
    let t = f.tensor("token_embd.weight").expect("token_embd");
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    let fmt = KqFormat::from_ggml(t.ggml_type).expect("K-quant token_embd");
    let wq = f.tensor_bytes(t);
    let w = nv.load_kquant(wq, t.ggml_type, rows, cols).unwrap();
    let ids = [2u32, 106, 1000, 236764, 262143];
    let be = nv.alloc(ids.len() * cols * 4).unwrap();
    nv.embed_kquant(&w, &ids, be.into()).unwrap();
    let ge = nv.download_f32(be.into(), ids.len() * cols).unwrap();
    let rb = kq::mat_bytes(fmt, 1, cols);
    let x = rng.normals(cols, 1.0);
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(rows * 4).unwrap();
    nv.linear_kquant(&w, bx.into(), by.into(), 1).unwrap();
    let logits = nv.download_f32(by.into(), rows).unwrap();
    let mut want = vec![0f32; cols];
    for (i, id) in ids.iter().enumerate() {
        kq::dequantize(fmt, &wq[*id as usize * rb..][..rb], &mut want);
        assert!(ge[i * cols..(i + 1) * cols].iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "real gather row {id}");
        let (dot, abs) = want.iter().zip(&x).fold((0f64, 0f64), |(d, a), (w, x)| (d + *w as f64 * *x as f64, a + (*w as f64 * *x as f64).abs()));
        assert!((logits[*id as usize] as f64 - dot).abs() <= 2e-5 * abs, "real logit {id}: {} vs {}", logits[*id as usize], dot);
    }
    let _ = &mut cpu;
}

// ------------------------------------------------- tensor-core batch path

/// rms over (a sample of) outputs of sqrt(sum_c (w x)^2): what the f16
/// rounding errors of the batch kernel are relative to.
fn rss_scale(fmt: KqFormat, wq: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize) -> f32 {
    let mut w = vec![0f32; cols];
    let rb = kq::mat_bytes(fmt, 1, cols);
    let (mut acc, mut n) = (0f64, 0usize);
    for r in (0..rows).step_by((rows / 48).max(1)) {
        kq::dequantize(fmt, &wq[r * rb..(r + 1) * rb], &mut w);
        for t in (0..n_tok).step_by((n_tok / 4).max(1)) {
            acc += w.iter().zip(&x[t * cols..(t + 1) * cols]).map(|(a, b)| (*a as f64 * *b as f64).powi(2)).sum::<f64>();
            n += 1;
        }
    }
    (acc / n as f64).sqrt() as f32
}

/// The batch kernel rounds every weight (computed in f32) and every
/// activation to f16 (11 significant bits): an absolute error uniform in
/// +-2^-11 of the value's power of two, i.e. a relative error of at most
/// 2^-11 and 2^-11/sqrt(3) * sqrt(E[1/m^2]) = 2.0e-4 rms over mantissas m,
/// independent between the terms of a row. An output is then off by
/// sigma = sqrt(2) * 2.0e-4 * R = 2.9e-4 * R, R = sqrt(sum (w x)^2).
/// Required: rms error below 1.3 sigma over at least 1024 outputs (below
/// 1.8 sigma over 64: with n outputs the rms itself scatters by
/// sigma/sqrt(2n), and the few distinct codes of a short row do not round
/// uniformly), every output within 12 sigma.
fn check_f16(what: &str, want: &[f32], got: &[f32], r: f32) {
    let sigma = 2.9e-4 * r;
    let err: Vec<f32> = want.iter().zip(got).map(|(a, b)| a - b).collect();
    let e = rms(&err);
    let lim = if want.len() >= 1024 { 1.3 } else { 1.8 };
    assert!(want.len() < 64 || e < lim * sigma, "{what}: rms error {e:.3e} vs sigma {sigma:.3e}");
    assert!(want.len() < 2048 || e > 0.3 * sigma, "{what}: rms error {e:.3e} is implausibly small for f16 operands (sigma {sigma:.3e}): is this the tensor-core path?");
    assert_close(what, got, want, 0.0, 12.0 * sigma);
}

fn mma(nv: &mut NvBackend, on: bool) {
    nv.options_mut().mma_min_tokens = if on { 1 } else { 4 };
    nv.options_mut().kq_mma_min_tokens = if on { 1 } else { usize::MAX };
}

#[test]
fn tensor_core_batch_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(61);
    for fmt in KqFormat::ALL {
        for (rows, cols) in [(1usize, 256usize), (3, 512), (17, 256), (33, 768), (129, 512), (300, 1280), (2048, 3840)] {
            for n_tok in [1usize, 2, 7, 8, 9, 63, 64, 65, 256] {
                if rows * cols * n_tok > 300_000_000 {
                    continue; // the scalar oracle's patience
                }
                let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
                let x: Vec<f32> = rng.normals(n_tok * cols, 1.5).iter().map(|v| v + 0.4).collect();
                let c = linear(&mut cpu, fmt, &wq, rows, cols, &x, n_tok);
                mma(&mut nv, true);
                let g = linear(&mut nv, fmt, &wq, rows, cols, &x, n_tok);
                mma(&mut nv, false);
                check_f16(&format!("mma {:?} {}x{} n_tok={}", fmt, rows, cols, n_tok), &c, &g, rss_scale(fmt, &wq, rows, cols, &x, n_tok));
            }
        }
    }
}

/// Every Gemma matrix kind at 256 tokens (and 7): the tensor-core kernel
/// against the exact mat-vec path, which the tests above tie to the oracle.
#[test]
fn tensor_core_batch_gemma_shapes() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(62);
    for (name, fmt, rows, cols) in GEMMA {
        for n_tok in [7usize, 256] {
            let wq = kq::random_matrix(&mut rng, *fmt, *rows, *cols);
            let x = rng.normals(n_tok * cols, 1.0);
            mma(&mut nv, false);
            let e = linear(&mut nv, *fmt, &wq, *rows, *cols, &x, n_tok);
            mma(&mut nv, true);
            let g = linear(&mut nv, *fmt, &wq, *rows, *cols, &x, n_tok);
            mma(&mut nv, false);
            check_f16(&format!("mma {} {:?} {}x{} n_tok={}", name, fmt, rows, cols, n_tok), &e, &g, rss_scale(*fmt, &wq, *rows, *cols, &x, n_tok));
        }
    }
}

/// Saturation: an activation beyond the f16 range is clamped, not turned
/// into inf (which would poison every output of its token).
#[test]
fn tensor_core_batch_saturates_activations() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(63);
    let (fmt, rows, cols, n_tok) = (KqFormat::Q4K, 64usize, 256usize, 8usize);
    let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
    let mut x = rng.normals(n_tok * cols, 1.0);
    x[3 * cols + 5] = 1.0e9;
    mma(&mut nv, true);
    let g = linear(&mut nv, fmt, &wq, rows, cols, &x, n_tok);
    assert!(g.iter().all(|v| v.is_finite()));
}

// ------------------------------------- integer tensor-core path (round_q8)

use bonsai_gpu::nv::kquant::KqI8Tune;

/// Activations for the rounded path, per (token, block of 32): mostly a
/// shifted normal, and the corner cases of the 8-bit rounding: all-zero
/// blocks, blocks saturated at +-amax with one sign (every code +-127, the
/// largest |I| and |S|) or alternating signs, a single spike (everything
/// else rounds to zero), and blocks of very small or very large magnitude.
fn q8_acts(rng: &mut Rng, n_tok: usize, cols: usize) -> Vec<f32> {
    let mut x: Vec<f32> = rng.normals(n_tok * cols, 1.5).iter().map(|v| v + 0.4).collect();
    for b in x.chunks_mut(32) {
        let r = rng.next_u64();
        let amp = 0.5 + 3.0 * ((r >> 32) & 0xFFFF) as f32 / 65536.0;
        match r % 20 {
            0 | 1 => b.fill(0.0),
            2 => b.fill(amp),
            3 => b.fill(-amp),
            4 => b.iter_mut().enumerate().for_each(|(i, v)| *v = if i % 2 == 0 { amp } else { -amp }),
            5 => {
                b.iter_mut().for_each(|v| *v *= 1e-3);
                b[(r >> 8) as usize % 32] = if r & 64 == 0 { 40.0 } else { -40.0 };
            }
            6 => b.iter_mut().for_each(|v| *v *= 1e-12),
            7 => b.iter_mut().for_each(|v| *v *= 1e9),
            _ => {}
        }
    }
    x
}

/// What the two-f16 split of the minimum term of Q4_K / Q5_K may cost one
/// output (row bytes `row`, rounded activations `xr` of its token), beyond
/// f32 rounding: `2^-39 |dmin| m_j max_j |xs_j S_j|` per sub-block
/// (`kernels/kq_i8.ptx`, `kq8_act`), here with a factor 2. It is zero for
/// Q6_K and far below f32 rounding unless a sub-block's activations are
/// more than 2^16 times smaller than the largest of their block.
fn min_split_slack(fmt: KqFormat, row: &[u8], xr: &[f32]) -> f64 {
    if fmt == KqFormat::Q6K {
        return 0.0;
    }
    let mut slack = 0f64;
    for (blk, xb) in row.chunks_exact(fmt.block_bytes()).zip(xr.chunks_exact(256)) {
        let dmin = bonsai_gpu::host::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])).abs() as f64;
        let big = xb.chunks_exact(32).map(|sb| sb.iter().map(|v| *v as f64).sum::<f64>().abs()).fold(0f64, f64::max);
        let msum: f64 = (0..8).map(|j| kq::scale_min(&blk[4..16], j).1 as f64).sum();
        slack += dmin * msum * big;
    }
    slack * (0.5f64).powi(38)
}

/// The integer kernel against the definition (`round_q8(32)`, then the
/// exact dot product), three ways:
///  * the rounded activations (written back to `x` on request) are
///    bit-identical to the oracle's `round_q8`;
///  * for a subset of the tokens (tile and fragment edges), every row
///    against `CpuBackend::linear_kquant_q8`;
///  * for every token, a sample of rows against an f64 dot product of the
///    dequantised row with the oracle's rounded activations.
///
/// The bound. With c the 8-bit codes, q the weight codes, the kernel
/// computes `xs * ((d sc) * I - (dmin m) * S)` per sub-block (Q6_K:
/// `(d xs) * (sc0 I0 + sc1 I1)`) with I, S and the Q6_K sum exact integers,
/// and adds the sub-blocks in f32. The oracle rounds every weight
/// (`d sc q - dmin m`, three roundings) and every rounded activation
/// (`c * xs`) to f32 and sums in f64. Either way an output carries a few
/// f32 roundings (6e-8 relative) per term on terms whose magnitudes sum to
/// about `A = sum_c |w x'|` (for Q4_K / Q5_K the two parts `d sc q` and
/// `dmin m` of a weight are rounded separately; their sum of magnitudes is
/// a small multiple of A), and K/32 (<= 480) f32 additions of partial sums
/// below A: independent errors that add like a random walk, a few 1e-7 * A
/// observed (the test prints the worst). Asserted: 2e-5 * A, the bound of
/// the exact mat-vec path (per output where A is computed per output, with
/// the rms of A over a sample of the token's outputs for the full-row
/// comparison), plus [`min_split_slack`] for Q4_K / Q5_K: the one place
/// where the kernel is not exact integer arithmetic followed by f32
/// scaling. `q8_acts` puts blocks of 1e9 and 1e-12 times the usual
/// magnitude next to ordinary ones, so that term is exercised (it reaches
/// 1e-2 of an output where a 1e9 sub-block meets all-zero weights).
fn q8_case(nv: &mut NvBackend, fmt: KqFormat, rows: usize, cols: usize, n_tok: usize, seed: u64, what: &str) -> f64 {
    let what = format!("{} {:?} {}x{} n_tok={}", what, fmt, rows, cols, n_tok);
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(seed);
    let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
    let x = q8_acts(&mut rng, n_tok, cols);
    // device: once as used (x is not written), once with the rounded
    // activations written back; the outputs must not depend on it
    let w = nv.load_kquant(&wq, fmt.ggml_type(), rows, cols).unwrap();
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(n_tok * rows * 4).unwrap();
    let tune = nv.kq_i8_tune();
    nv.linear_kquant_q8(&w, bx.into(), by.into(), n_tok, 32).unwrap();
    let g0 = nv.download_f32(by.into(), n_tok * rows).unwrap();
    nv.upload_f32(by.into(), &vec![f32::NAN; n_tok * rows]).unwrap();
    nv.set_kq_i8_tune(KqI8Tune { write_back: true, ..tune });
    nv.linear_kquant_q8(&w, bx.into(), by.into(), n_tok, 32).unwrap();
    nv.set_kq_i8_tune(tune);
    let g = nv.download_f32(by.into(), n_tok * rows).unwrap();
    let gx = nv.download_f32(bx.into(), n_tok * cols).unwrap();
    assert!(g.iter().zip(&g0).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: outputs differ with the rounded activations written back");
    for b in [w.buf, bx, by] {
        nv.free(b).unwrap();
    }
    // the oracle's rounding of every activation
    let cx = cpu.alloc_f32(&x).unwrap();
    cpu.round_q8(cx.into(), n_tok * cols, 32).unwrap();
    let xr = cpu.download_f32(cx.into(), n_tok * cols).unwrap();
    cpu.free(cx).unwrap();
    let bad = gx.iter().zip(&xr).position(|(a, b)| a.to_bits() != b.to_bits());
    assert!(bad.is_none(), "{what}: rounded activation {:?} differs: {:?}", bad, bad.map(|i| (x[i], gx[i], xr[i])));
    assert!(g.iter().all(|v| v.is_finite()), "{what}: non-finite output");
    // a subset of tokens, every row, through the oracle's linear_kquant_q8
    let mut toks: Vec<usize> = [0usize, 1, 7, 8, 31, 32, 63, 64, 65, 127, 128, 191, 192, 254, 255, 256, n_tok / 2, n_tok.saturating_sub(2), n_tok - 1].into_iter().filter(|t| *t < n_tok).collect();
    toks.sort();
    toks.dedup();
    if rows * cols * toks.len() > 400_000_000 {
        // the scalar oracle's patience: first, last and three edges
        toks = vec![0, n_tok / 2, n_tok - 1];
        toks.dedup();
    }
    let xs: Vec<f32> = toks.iter().flat_map(|t| x[t * cols..(t + 1) * cols].iter().copied()).collect();
    let cw = cpu.load_kquant(&wq, fmt.ggml_type(), rows, cols).unwrap();
    let cx = cpu.alloc_f32(&xs).unwrap();
    let cy = cpu.alloc(toks.len() * rows * 4).unwrap();
    cpu.linear_kquant_q8(&cw, cx.into(), cy.into(), toks.len(), 32).unwrap();
    let c = cpu.download_f32(cy.into(), toks.len() * rows).unwrap();
    let rb = kq::mat_bytes(fmt, 1, cols);
    for (i, t) in toks.iter().enumerate() {
        // the scale of this token's outputs (the magnitudes differ by token)
        let xt = &xr[t * cols..(t + 1) * cols];
        let a = abs_scale(fmt, &wq, rows, cols, xt, 1) as f64;
        for r in 0..rows {
            let (got, want) = (g[t * rows + r] as f64, c[i * rows + r] as f64);
            let tol = 2e-5 * a + min_split_slack(fmt, &wq[r * rb..(r + 1) * rb], xt);
            assert!((got - want).abs() <= tol, "{what} token {t} row {r}: {got} vs {want} (err {:.3e}, tolerance {tol:.3e})", (got - want).abs());
        }
    }
    // every token, a sample of rows, f64
    let mut rs: Vec<usize> = (0..rows).step_by((rows / 24).max(1)).chain([1, 15, 16, 17, 31, 32, rows.saturating_sub(17), rows.saturating_sub(2), rows - 1]).filter(|r| *r < rows).collect();
    rs.sort();
    rs.dedup();
    let mut wr = vec![0f32; cols];
    let mut worst = 0f64;
    for r in rs {
        kq::dequantize(fmt, &wq[r * rb..(r + 1) * rb], &mut wr);
        for t in 0..n_tok {
            let xt = &xr[t * cols..(t + 1) * cols];
            let (dot, abs) = wr.iter().zip(xt).fold((0f64, 0f64), |(d, a), (w, x)| (d + *w as f64 * *x as f64, a + (*w as f64 * *x as f64).abs()));
            let got = g[t * rows + r] as f64;
            let slack = min_split_slack(fmt, &wq[r * rb..(r + 1) * rb], xt);
            let err = (got - dot).abs();
            assert!(err <= 2e-5 * abs + slack + 1e-30, "{what}: row {r} token {t}: {got} vs {dot} (err {err:.3e}, sum |w x| {abs:.3e}, split slack {slack:.3e})");
            // the f32 part alone, where the split cannot matter
            if abs > 0.0 && slack < 1e-9 * abs {
                worst = worst.max(err / abs);
            }
        }
    }
    worst
}

#[test]
fn i8_batch_small_and_odd_shapes() {
    let Some((_, mut nv)) = backends() else { return };
    nv.options_mut().kq_i8_min_tokens = 1;
    let mut worst = 0f64;
    for fmt in KqFormat::ALL {
        for (i, (rows, cols)) in [(1usize, 256usize), (3, 512), (17, 256), (33, 768), (70, 768), (129, 512), (513, 1280), (2049, 512)].iter().enumerate() {
            for n_tok in [1usize, 2, 7, 8, 9, 33, 63, 64, 65, 130] {
                worst = worst.max(q8_case(&mut nv, fmt, *rows, *cols, n_tok, 700 + i as u64, "i8 small"));
            }
        }
    }
    eprintln!("i8 small shapes: worst |err| / sum |w x| = {worst:.3e}");
}

#[test]
fn i8_batch_geometry_sweep() {
    let Some((_, mut nv)) = backends() else { return };
    nv.options_mut().kq_i8_min_tokens = 1;
    let (rows, cols) = (1000usize, 1536usize);
    for fmt in KqFormat::ALL {
        for warps in [1usize, 2, 3, 5, 8, 13, 16] {
            for nfrag in [1usize, 2, 3, 5, 8] {
                nv.set_kq_i8_tune(KqI8Tune { warps, nfrag, ..Default::default() });
                for n_tok in [9usize, 100] {
                    q8_case(&mut nv, fmt, rows, cols, n_tok, 9, &format!("i8 W={warps} nfrag={nfrag}"));
                }
            }
        }
    }
    nv.set_kq_i8_tune(KqI8Tune::default());
}

/// Every Gemma matrix kind at the batch sizes around the tile edges.
#[test]
fn i8_batch_gemma_shapes() {
    let Some((_, mut nv)) = backends() else { return };
    let mut worst = 0f64;
    for (i, (name, fmt, rows, cols)) in GEMMA.iter().enumerate() {
        for n_tok in [32usize, 33, 255, 256, 300] {
            worst = worst.max(q8_case(&mut nv, *fmt, *rows, *cols, n_tok, 800 + i as u64, name));
        }
    }
    eprintln!("i8 gemma shapes: worst |err| / sum |w x| = {worst:.3e}");
}

/// Below the threshold and for other block sizes the method is its
/// definition: `round_q8`, then `linear_kquant`.
#[test]
fn q8_linear_below_threshold_and_other_blocks() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    exact(&mut nv);
    nv.options_mut().kq_i8_min_tokens = usize::MAX;
    let mut rng = Rng(41);
    for fmt in KqFormat::ALL {
        let (rows, cols) = (300usize, 768usize);
        let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
        for (n_tok, block) in [(1usize, 32usize), (2, 32), (9, 32), (31, 32), (40, 256), (3, 256), (40, 64)] {
            let x = q8_acts(&mut rng, n_tok, cols);
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let w = be.load_kquant(&wq, fmt.ggml_type(), rows, cols).unwrap();
                let bx = be.alloc_f32(&x).unwrap();
                let by = be.alloc(n_tok * rows * 4).unwrap();
                be.linear_kquant_q8(&w, bx.into(), by.into(), n_tok, block).unwrap();
                let y = be.download_f32(by.into(), n_tok * rows).unwrap();
                let xr = be.download_f32(bx.into(), n_tok * cols).unwrap();
                for b in [w.buf, bx, by] {
                    be.free(b).unwrap();
                }
                (y, xr)
            });
            assert!(c.1.iter().zip(&g.1).all(|(a, b)| a.to_bits() == b.to_bits()), "{:?} n_tok={} block={}: rounded activations differ", fmt, n_tok, block);
            for t in 0..n_tok {
                // per token: the magnitudes of q8_acts differ by token
                let a = abs_scale(fmt, &wq, rows, cols, &c.1[t * cols..(t + 1) * cols], 1);
                check_exact(&format!("q8 {:?} n_tok={} block={} token {}", fmt, n_tok, block, t), &c.0[t * rows..(t + 1) * rows], &g.0[t * rows..(t + 1) * rows], a);
            }
        }
    }
}

