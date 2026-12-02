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
                nv.set_kq_tune(KqTune { threads, kc, probe: 0, rows_kc: u32::MAX });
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

// ---------------------------------------------------------------------------
// The 8-bit activation rounding folded into the kernels' activation staging
// ---------------------------------------------------------------------------

/// `(round_q8 then linear_kquant, linear_kquant_q8, x after the folded call)`
fn q8_pair(be: &mut dyn Backend, fmt: KqFormat, wq: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize, block: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = be.load_kquant(wq, fmt.ggml_type(), rows, cols).unwrap();
    let bx = be.alloc_f32(x).unwrap();
    let br = be.alloc_f32(x).unwrap();
    let by = be.alloc(n_tok * rows * 4).unwrap();
    be.round_q8(br.into(), n_tok * cols, block).unwrap();
    be.linear_kquant(&w, br.into(), by.into(), n_tok).unwrap();
    let two_step = be.download_f32(by.into(), n_tok * rows).unwrap();
    be.upload_f32(by.into(), &vec![f32::NAN; n_tok * rows]).unwrap();
    be.linear_kquant_q8(&w, bx.into(), by.into(), n_tok, block).unwrap();
    let folded = be.download_f32(by.into(), n_tok * rows).unwrap();
    let x_after = be.download_f32(bx.into(), n_tok * cols).unwrap();
    for b in [w.buf, bx, br, by] {
        be.free(b).unwrap();
    }
    (two_step, folded, x_after)
}

/// Activations with what the rounding has to get right: a block of zeros, a
/// block whose values are all below half a step of its largest, ties.
fn q8_input(rng: &mut Rng, n: usize) -> Vec<f32> {
    let mut x: Vec<f32> = rng.normals(n, 1.5).iter().map(|v| v + 0.4).collect();
    for (b, blk) in x.chunks_mut(32).enumerate() {
        match b % 7 {
            1 => blk.fill(0.0),
            3 => {
                blk.iter_mut().for_each(|v| *v *= 1e-4);
                blk[5] = 9.0;
            }
            5 => {
                // exact multiples of half a step: ties to even
                blk.iter_mut().enumerate().for_each(|(i, v)| *v = (i as f32 - 15.5) * 0.5);
                blk[0] = 127.0;
            }
            _ => {}
        }
    }
    x
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// The one-token product of 8-bit integer activations as `kq.rs` defines it
/// (`matvec_q8_reference`), for every row of a matrix.
fn q8_reference(fmt: KqFormat, wq: &[u8], rows: usize, cols: usize, x: &[f32], kc: usize) -> Vec<f32> {
    let rb = kq::mat_bytes(fmt, 1, cols);
    (0..rows).map(|r| kq::matvec_q8_reference(fmt, &wq[r * rb..(r + 1) * rb], x, kc)).collect()
}

/// `round_q8(x; 32)` on the host.
fn q8_rounded(x: &[f32]) -> Vec<f32> {
    let mut xr = x.to_vec();
    for b in xr.chunks_mut(32) {
        let amax = b.iter().fold(0f32, |m, f| m.max(f.abs()));
        if amax > 0.0 {
            b.iter_mut().for_each(|f| *f = (*f * (127.0 / amax)).round_ties_even() * (amax / 127.0));
        }
    }
    xr
}

/// The equivalence the folded rounding is defined by: `linear_kquant_q8`
/// with block 32 returns, bit for bit, what `round_q8` followed by
/// `linear_kquant` returns, at every column count of the column-chunk
/// kernels (1, 2, 8 and their mixes), over launch geometries, and leaves
/// `x` alone. The one-token `kq_rows` kernel multiplies the 8-bit integers
/// instead: bit for bit `kq::matvec_q8_reference`, and within the exact
/// regime's bound of the two-step result.
#[test]
fn q8_folded_matches_round_then_matvec() {
    let Some((_, mut nv)) = backends() else { return };
    exact(&mut nv);
    let mut rng = Rng(900);
    for fmt in KqFormat::ALL {
        for (rows, cols) in [(1usize, 256usize), (33, 512), (70, 768), (513, 1280), (1000, 1536)] {
            // column-chunk kernels (+ reduce) over their geometries, and the
            // one-token kq_rows kernel over its k-splits
            const OFF: u32 = u32::MAX;
            for (threads, kc, rows_kc) in [(0u32, 0u32, OFF), (32, 1, OFF), (96, 2, OFF), (160, 4, OFF), (256, 6, OFF), (0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 6)] {
                nv.set_kq_tune(KqTune { threads, kc, probe: 0, rows_kc });
                for n_tok in [1usize, 2, 3, 8, 11] {
                    if rows_kc != OFF && n_tok > 1 {
                        continue;
                    }
                    let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
                    let x = q8_input(&mut rng, n_tok * cols);
                    let (two, folded, xa) = q8_pair(&mut nv, fmt, &wq, rows, cols, &x, n_tok, 32);
                    let what = format!("{fmt:?} {rows}x{cols} n_tok={n_tok} T={threads} kc={kc} rows_kc={rows_kc}");
                    assert!(folded.iter().all(|v| v.is_finite()), "{what}: non-finite output");
                    if rows_kc == OFF {
                        assert_eq!(bits(&two), bits(&folded), "{what}: folded rounding differs from round_q8 + linear_kquant");
                    } else {
                        let kc = nv.plan_kq_rows(cols / 256, rows.div_ceil(32), false).kc as usize;
                        assert_eq!(bits(&q8_reference(fmt, &wq, rows, cols, &x, kc)), bits(&folded), "{what}: kq_rows differs from kq::matvec_q8_reference");
                        check_exact(&what, &two, &folded, abs_scale(fmt, &wq, rows, cols, &q8_rounded(&x), 1));
                    }
                    assert_eq!(bits(&xa), bits(&x), "{what}: x was modified");
                }
            }
        }
    }
    nv.set_kq_tune(KqTune::default());
}

/// The same on the Gemma shapes at one and two tokens, and against the CPU
/// backend's definition (copy, round, exact product) within the exact
/// regime's bound.
#[test]
fn q8_folded_gemma_shapes() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    exact(&mut nv);
    let mut rng = Rng(901);
    for (name, fmt, rows, cols) in GEMMA {
        for n_tok in [1usize, 2] {
            let wq = kq::random_matrix(&mut rng, *fmt, *rows, *cols);
            let x = q8_input(&mut rng, n_tok * cols);
            let (two, folded, _) = q8_pair(&mut nv, *fmt, &wq, *rows, *cols, &x, n_tok, 32);
            let what = format!("{name} {fmt:?} {rows}x{cols} n_tok={n_tok}");
            if n_tok == 1 {
                // the integer kernel: its definition bit for bit, the two-step
                // result and the CPU backend's within the exact regime's bound
                let kc = nv.plan_kq_rows(cols / 256, rows.div_ceil(32), false).kc as usize;
                assert_eq!(bits(&q8_reference(*fmt, &wq, *rows, *cols, &x, kc)), bits(&folded), "{what}: kq_rows differs from kq::matvec_q8_reference");
                let a = abs_scale(*fmt, &wq, *rows, *cols, &q8_rounded(&x), n_tok);
                check_exact(&what, &two, &folded, a);
                let (c, cf, _) = q8_pair(&mut cpu, *fmt, &wq, *rows, *cols, &x, n_tok, 32);
                assert_eq!(bits(&c), bits(&cf), "{what}: CPU default body");
                check_exact(&what, &c, &folded, a);
            } else {
                assert_eq!(bits(&two), bits(&folded), "{what}: folded rounding differs from round_q8 + linear_kquant");
            }
        }
    }
}

/// The tensor-core path: `g4_xh_prepare_q8` + `kq*_mma` equals `round_q8`
/// + `xh_prepare` + `kq*_mma` bit for bit (the f16 activations are the
/// same bits, the batch kernel is the same kernel), including activations
/// beyond the f16 range. Other block sizes take the separate rounding
/// kernel on a copy.
#[test]
fn q8_folded_tensor_core_and_other_blocks() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(902);
    for fmt in KqFormat::ALL {
        for (rows, cols) in [(17usize, 256usize), (300, 1280), (2048, 3840)] {
            for n_tok in [7usize, 9, 64, 65] {
                let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
                let mut x = q8_input(&mut rng, n_tok * cols);
                x[cols + 5] = 1.0e9;
                mma(&mut nv, true);
                let (two, folded, xa) = q8_pair(&mut nv, fmt, &wq, rows, cols, &x, n_tok, 32);
                mma(&mut nv, false);
                let what = format!("mma {fmt:?} {rows}x{cols} n_tok={n_tok}");
                assert!(folded.iter().all(|v| v.is_finite()), "{what}: non-finite output");
                assert_eq!(bits(&two), bits(&folded), "{what}: folded rounding differs from round_q8 + linear_kquant");
                assert_eq!(bits(&xa), bits(&x), "{what}: x was modified");
            }
        }
        exact(&mut nv);
        for block in [64usize, 256] {
            let (rows, cols, n_tok) = (70usize, 768usize, 3usize);
            let wq = kq::random_matrix(&mut rng, fmt, rows, cols);
            let x = q8_input(&mut rng, n_tok * cols);
            let (two, folded, xa) = q8_pair(&mut nv, fmt, &wq, rows, cols, &x, n_tok, block);
            assert_eq!(bits(&two), bits(&folded), "{fmt:?} block {block}");
            assert_eq!(bits(&xa), bits(&x), "{fmt:?} block {block}: x was modified");
        }
        mma(&mut nv, false);
    }
}

// ---------------------------------------------------------------------------
// kq_rows: one-token products that finish their rows inside the CTA
// ---------------------------------------------------------------------------

/// Every k-split of `kq_rows` against the CPU oracle, on shapes with a
/// partial last row chunk, more warps than blocks and one block.
#[test]
fn rows_kernel_geometry_sweep() {
    let Some((_, mut nv)) = backends() else { return };
    exact(&mut nv);
    for fmt in KqFormat::ALL {
        for (rows, cols) in [(1usize, 256usize), (33, 512), (1000, 1536), (513, 8448)] {
            for rows_kc in [0u32, 1, 2, 3, 5, 33] {
                nv.set_kq_tune(KqTune { rows_kc, ..Default::default() });
                run(&mut nv, fmt, rows, cols, 1, 40 + rows_kc as u64, &format!("kq_rows kc={rows_kc}"));
            }
        }
    }
    nv.set_kq_tune(KqTune::default());
}

/// `linear_kquant_multi` (up to three matrices of different formats and
/// row counts in one launch) returns, bit for bit, what the single
/// products return at the same k-split (here the automatic split is one
/// block per warp for every launch; at another split the partial sums of a
/// row are grouped differently), with and without the rounding; four
/// matrices and batches take the loop. With the rounding, a launch of the
/// model's q, k, v shapes is checked against `kq::matvec_q8_reference`.
#[test]
fn multi_matches_single_products() {
    let Some((_, mut nv)) = backends() else { return };
    exact(&mut nv);
    let mut rng = Rng(910);
    let cols = 1280usize;
    let shapes = [(KqFormat::Q4K, 4096usize), (KqFormat::Q5K, 513), (KqFormat::Q6K, 2048), (KqFormat::Q4K, 31)];
    let mats: Vec<_> = shapes.iter().map(|(fmt, rows)| nv.load_kquant(&kq::random_matrix(&mut rng, *fmt, *rows, cols), fmt.ggml_type(), *rows, cols).unwrap()).collect();
    for n_tok in [1usize, 3] {
        let x = q8_input(&mut rng, n_tok * cols);
        let bx = nv.alloc_f32(&x).unwrap();
        for q8 in [None, Some(32), Some(64)] {
            for count in 1..=4usize {
                for rows_kc in [0u32, 1, 4] {
                    nv.set_kq_tune(KqTune { rows_kc, ..Default::default() });
                    let ys: Vec<_> = mats[..count].iter().map(|w| nv.alloc(n_tok * w.rows * 4).unwrap()).collect();
                    let pairs: Vec<_> = mats[..count].iter().zip(&ys).map(|(w, y)| (w, bonsai_gpu::View::from(*y))).collect();
                    nv.linear_kquant_multi(&pairs, bx.into(), n_tok, q8).unwrap();
                    for (w, y) in &pairs {
                        let got = nv.download_f32(*y, n_tok * w.rows).unwrap();
                        let single = nv.alloc(n_tok * w.rows * 4).unwrap();
                        match q8 {
                            Some(b) => nv.linear_kquant_q8(w, bx.into(), single.into(), n_tok, b).unwrap(),
                            None => nv.linear_kquant(w, bx.into(), single.into(), n_tok).unwrap(),
                        }
                        let want = nv.download_f32(single.into(), n_tok * w.rows).unwrap();
                        assert_eq!(bits(&got), bits(&want), "multi {count} matrices, {:?} {} rows, n_tok={n_tok} q8={q8:?} kc={rows_kc}", w.fmt, w.rows);
                        nv.free(single).unwrap();
                    }
                    assert_eq!(bits(&nv.download_f32(bx.into(), n_tok * cols).unwrap()), bits(&x), "x was modified");
                    for y in ys {
                        nv.free(y).unwrap();
                    }
                }
            }
        }
        nv.free(bx).unwrap();
    }
    nv.set_kq_tune(KqTune::default());
    // Gemma's sliding-window q, k, v in one launch, automatic geometry
    let cols = 3840usize;
    let shapes = [(KqFormat::Q4K, 4096usize), (KqFormat::Q5K, 2048), (KqFormat::Q6K, 2048)];
    let data: Vec<_> = shapes.iter().map(|(fmt, rows)| kq::random_matrix(&mut rng, *fmt, *rows, cols)).collect();
    let mats: Vec<_> = shapes.iter().zip(&data).map(|((fmt, rows), d)| nv.load_kquant(d, fmt.ggml_type(), *rows, cols).unwrap()).collect();
    let x = q8_input(&mut rng, cols);
    let bx = nv.alloc_f32(&x).unwrap();
    let ys: Vec<_> = mats.iter().map(|w| nv.alloc(w.rows * 4).unwrap()).collect();
    let pairs: Vec<_> = mats.iter().zip(&ys).map(|(w, y)| (w, bonsai_gpu::View::from(*y))).collect();
    nv.linear_kquant_multi(&pairs, bx.into(), 1, Some(32)).unwrap();
    let kc = nv.plan_kq_rows(cols / 256, shapes.iter().map(|s| s.1.div_ceil(32)).sum(), false).kc as usize;
    for (((fmt, rows), d), y) in shapes.iter().zip(&data).zip(&ys) {
        let got = nv.download_f32((*y).into(), *rows).unwrap();
        assert_eq!(bits(&q8_reference(*fmt, d, *rows, cols, &x, kc)), bits(&got), "q+k+v launch, {fmt:?} {rows} rows, kc {kc}: differs from kq::matvec_q8_reference");
    }
}

/// `ffn_geglu_kquant` (gate and up rows in one CTA, GEGLU in the tail)
/// returns, bit for bit, the product followed by `geglu_rows`, and matches
/// the CPU backend's definition within the exact regime's bound.
#[test]
fn ffn_geglu_matches_product_then_geglu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    exact(&mut nv);
    let mut rng = Rng(911);
    for fmt in KqFormat::ALL {
        for (dim, cols) in [(32usize, 256usize), (96, 768), (2048, 1280), (15360, 3840), (48, 512)] {
            if dim == 15360 && fmt != KqFormat::Q4K {
                continue;
            }
            let wq = kq::random_matrix(&mut rng, fmt, 2 * dim, cols);
            for n_tok in [1usize, 2] {
                let x = q8_input(&mut rng, n_tok * cols);
                for q8 in [None, Some(32)] {
                    let mut out = Vec::new();
                    for be in [&mut nv as &mut dyn Backend, &mut cpu as &mut dyn Backend] {
                        let w = be.load_kquant(&wq, fmt.ggml_type(), 2 * dim, cols).unwrap();
                        let bx = be.alloc_f32(&x).unwrap();
                        let tmp = be.alloc(n_tok * 2 * dim * 4).unwrap();
                        let (a1, a2) = (be.alloc(n_tok * dim * 4).unwrap(), be.alloc(n_tok * dim * 4).unwrap());
                        be.ffn_geglu_kquant(&w, bx.into(), tmp.into(), a1.into(), n_tok, q8).unwrap();
                        match q8 {
                            Some(b) => be.linear_kquant_q8(&w, bx.into(), tmp.into(), n_tok, b).unwrap(),
                            None => be.linear_kquant(&w, bx.into(), tmp.into(), n_tok).unwrap(),
                        }
                        be.geglu_rows(tmp.into(), a2.into(), n_tok, dim).unwrap();
                        let (fused, seq) = (be.download_f32(a1.into(), n_tok * dim).unwrap(), be.download_f32(a2.into(), n_tok * dim).unwrap());
                        assert_eq!(bits(&fused), bits(&seq), "{} {fmt:?} dim {dim} cols {cols} n_tok={n_tok} q8={q8:?}: fused differs from product + geglu_rows", be.name());
                        assert_eq!(bits(&be.download_f32(bx.into(), n_tok * cols).unwrap()), bits(&x), "x was modified");
                        let gu = be.download_f32(tmp.into(), n_tok * 2 * dim).unwrap();
                        out.push((fused, gu));
                        for b in [w.buf, bx, tmp, a1, a2] {
                            be.free(b).unwrap();
                        }
                    }
                    // device vs CPU: d(gelu(g) u) <= |u| dg + |g| du with dg, du the product's bound
                    if dim <= 2048 {
                        let (g, c) = (&out[0], &out[1]);
                        let a = abs_scale(fmt, &wq, 2 * dim, cols, &x, n_tok);
                        let scale = c.1.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
                        assert_close(&format!("geglu {fmt:?} dim {dim} n_tok={n_tok} q8={q8:?}"), &g.0, &c.0, 0.0, 2.0 * 2e-5 * a * scale);
                    }
                }
            }
        }
    }
}
