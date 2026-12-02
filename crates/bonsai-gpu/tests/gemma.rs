//! The glue ops of the gemma4 forward pass (GELU gate, scale, the norms and
//! RoPE at Gemma's sizes) and attention at Gemma's two geometries (sliding
//! window with head dim 256, full with one KV head of dim 512): NVIDIA
//! kernels vs the scalar CPU oracle.
mod common;
use bonsai_gpu::host::{self, Rng};
use bonsai_gpu::{AttnArgs, Backend, NormKind};
use common::*;

#[test]
fn gelu_mul_matches_cpu_and_ggml_formula() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(1);
    for n in [1usize, 2, 7, 255, 15360, 7 * 15360 + 3] {
        let mut g = rng.normals(n, 3.0);
        // the tails and the exact points
        for (i, v) in [0.0f32, -0.0, 1e-20, -1e-20, 12.0, -12.0, 40.0, -40.0, 1e4, -1e4, -3.0, -5.5].iter().enumerate() {
            if i < n {
                g[i] = *v;
            }
        }
        let x = rng.normals(n, 2.0);
        let (c, d) = both(&mut cpu, &mut nv, |be| {
            let bg = be.alloc_f32(&g).unwrap();
            let bx = be.alloc_f32(&x).unwrap();
            let by = be.alloc(n * 4).unwrap();
            be.gelu_mul(bg.into(), bx.into(), by.into(), n).unwrap();
            let y = be.download_f32(by.into(), n).unwrap();
            // in place on x
            be.gelu_mul(bg.into(), bx.into(), bx.into(), n).unwrap();
            assert_eq!(be.download_f32(bx.into(), n).unwrap(), y);
            y
        });
        // ex2.approx is within 2 ulp of a product rounded once more (its
        // argument 2z*log2(e) carries a relative 1e-7, i.e. up to 1e-7 * |2z|
        // on the exponential where the tail is tiny), the divide is exact:
        // 2e-5 relative, and nothing below the smallest normal f32
        assert_close(&format!("gelu_mul n={n}"), &d, &c, 2e-5, 1e-37);
        // the oracle is ggml's f32 formula up to that formula's own
        // cancellation error (|g| * 2^-24 absolute)
        for i in 0..n.min(4096) {
            let gi = g[i];
            let ggml = 0.5 * gi * (1.0 + (0.797_884_56_f32 * gi * (1.0 + 0.044715 * gi * gi)).tanh()) * x[i];
            assert!((ggml - c[i]).abs() <= 2e-7 * gi.abs() * x[i].abs() + 1e-6 * c[i].abs(), "ggml formula at g={gi}: {ggml} vs {}", c[i]);
        }
    }
}

#[test]
fn scale_matches_cpu_exactly() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(2);
    for (n, s) in [(1usize, 61.967_73f32), (3840, 61.967_73), (7 * 3840, 0.37), (256 * 3840 + 5, -1.5)] {
        let x = rng.normals(n, 2.0);
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let bx = be.alloc_f32(&x).unwrap();
            be.scale(bx.into(), bx.into(), n, s).unwrap();
            be.download_f32(bx.into(), n).unwrap()
        });
        assert!(c.iter().zip(&g).all(|(a, b)| a.to_bits() == b.to_bits()), "scale n={n}");
    }
}

/// `norm` at Gemma's sizes: the 3840-wide layer norms, the per-head q/k
/// norms with a `[head_dim]` weight, and the weightless V norm, eps 1e-6.
#[test]
fn rms_norms_at_gemma_sizes() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(3);
    // (groups, dim, weight)
    for (groups, dim, weighted) in [(1usize, 3840usize, true), (7, 3840, true), (256, 3840, true), (16, 256, true), (2 * 8, 256, false), (7 * 16, 512, true), (2, 512, false), (256 * 16, 256, true)] {
        let x = rng.normals(groups * dim, 3.0);
        let w = rng.normals(dim, 1.0);
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let bx = be.alloc_f32(&x).unwrap();
            let bw = be.alloc_f32(&w).unwrap();
            be.norm(NormKind::Rms, bx.into(), dim, bx.into(), groups, dim, weighted.then_some(bw.into()), 1e-6).unwrap();
            be.download_f32(bx.into(), groups * dim).unwrap()
        });
        assert_close(&format!("rms norm {groups}x{dim} weight={weighted}"), &g, &c, 1e-5, 1e-6);
    }
}

/// RoPE with Gemma's two parameter sets through the existing `rope` op and
/// the host table: base 1e4 over 256 dims (sliding-window layers), base 1e6
/// with frequency factors over 512 dims (full layers).
#[test]
fn rope_with_gemma_tables() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(4);
    let ff: Vec<f32> = (0..256).map(|i| if i < 64 { 1.0 } else { 1.0 + 0.01 * i as f32 }).collect();
    for (n_tok, nh, hd, base, factors, first) in [(1usize, 16usize, 256usize, 1e4f32, false, 0i32), (7, 8, 256, 1e4, false, 1021), (2, 16, 512, 1e6, true, 5000), (256, 1, 512, 1e6, true, 130000), (3, 16, 512, 1e6, false, 77)] {
        let pos: Vec<i32> = (0..n_tok as i32).map(|t| first + t).collect();
        let cs = host::rope_table(&pos, hd, base, factors.then_some(&ff[..]));
        assert_eq!(cs.len(), n_tok * hd);
        // spot-check the table against the closed form
        let (t, i) = (n_tok - 1, hd / 2 - 1);
        let theta = pos[t] as f64 * (base as f64).powf(-2.0 * i as f64 / hd as f64) / if factors { ff[i] as f64 } else { 1.0 };
        // f32 running product over hd/2 steps: ~1e-5 relative on theta
        assert!(((cs[(t * hd / 2 + i) * 2] as f64).acos() - (theta.cos()).acos()).abs() < 2e-4 * theta.abs().max(1.0), "rope table");
        let x = rng.normals(n_tok * nh * hd, 1.0);
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let bx = be.alloc_f32(&x).unwrap();
            let bc = be.alloc_f32(&cs).unwrap();
            be.rope(bx.into(), bc.into(), n_tok, nh, hd, hd).unwrap();
            be.download_f32(bx.into(), n_tok * nh * hd).unwrap()
        });
        assert_close(&format!("rope {n_tok}x{nh}x{hd}"), &g, &c, 1e-6, 1e-6);
        // a rotation: norms of the pairs are kept
        let n0: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
        let n1: f64 = g.iter().map(|v| (*v as f64).powi(2)).sum();
        assert!((n0 - n1).abs() < 1e-4 * n0);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_attn(be: &mut dyn Backend, q: &[f32], k: &[f32], v: &[f32], n_tok: usize, n_kv: usize, nh: usize, nkv: usize, hd: usize, window: Option<usize>, scale: f32) -> Vec<f32> {
    let bq = be.alloc_f32(q).unwrap();
    let bk32 = be.alloc_f32(k).unwrap();
    let bv32 = be.alloc_f32(v).unwrap();
    let bk = be.alloc(k.len() * 2).unwrap();
    let bv = be.alloc(v.len() * 2).unwrap();
    be.store_f16(bk32.into(), bk.into(), k.len()).unwrap();
    be.store_f16(bv32.into(), bv.into(), v.len()).unwrap();
    let bo = be.alloc(n_tok * nh * hd * 4).unwrap();
    let a = AttnArgs { q: bq.into(), k_cache: bk.into(), v_cache: bv.into(), out: bo.into(), n_tok, n_kv, n_head: nh, n_head_kv: nkv, hd, scale };
    match window {
        Some(w) => be.attention_window(&a, w).unwrap(),
        None => be.attention(&a).unwrap(),
    }
    let y = be.download_f32(bo.into(), n_tok * nh * hd).unwrap();
    for b in [bq, bk32, bv32, bk, bv, bo] {
        be.free(b).unwrap();
    }
    y
}

/// Sliding-window attention straight from the definition, in f64 (the CPU
/// backend's `attention_window` is the per-query loop of the trait).
#[allow(clippy::too_many_arguments)]
fn window_reference(q: &[f32], k: &[f32], v: &[f32], n_tok: usize, n_kv: usize, nh: usize, nkv: usize, hd: usize, window: usize, scale: f32) -> Vec<f32> {
    let h16 = |x: f32| host::f16_to_f32(host::f32_to_f16(x)) as f64;
    let g = nh / nkv;
    let mut out = vec![0f32; n_tok * nh * hd];
    for t in 0..n_tok {
        let p = n_kv - n_tok + t;
        let first = if window == 0 { 0 } else { (p + 1).saturating_sub(window) };
        for h in 0..nh {
            let kvh = h / g;
            let qv = &q[(t * nh + h) * hd..][..hd];
            let scores: Vec<f64> = (first..=p).map(|j| scale as f64 * (0..hd).map(|i| qv[i] as f64 * h16(k[(j * nkv + kvh) * hd + i])).sum::<f64>()).collect();
            let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let den: f64 = scores.iter().map(|s| (s - mx).exp()).sum();
            for i in 0..hd {
                let num: f64 = scores.iter().enumerate().map(|(jj, s)| (s - mx).exp() * h16(v[((first + jj) * nkv + kvh) * hd + i])).sum();
                out[(t * nh + h) * hd + i] = (num / den) as f32;
            }
        }
    }
    out
}

/// Gemma's two attention geometries, scale 1.0 (q and k are RMS-normed):
/// sliding-window layers 16 heads / 8 KV heads / dim 256 / window 1024,
/// full layers 16 heads / 1 KV head / dim 512, at 1, 2, 7 and 256 queries,
/// plus odd sizes and tiny windows.
#[test]
fn attention_gemma_geometries() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(51);
    // (n_tok, n_kv, n_head, n_head_kv, hd, window)
    let cases: &[(usize, usize, usize, usize, usize, Option<usize>)] = &[
        // sliding window, cache shorter than / equal to / longer than the window
        (1, 1, 16, 8, 256, Some(1024)),
        (1, 700, 16, 8, 256, Some(1024)),
        (1, 1024, 16, 8, 256, Some(1024)),
        (1, 1025, 16, 8, 256, Some(1024)),
        (1, 3000, 16, 8, 256, Some(1024)),
        (2, 1500, 16, 8, 256, Some(1024)),
        (7, 1030, 16, 8, 256, Some(1024)),
        (7, 2000, 16, 8, 256, Some(1024)),
        (256, 256, 16, 8, 256, Some(1024)),
        (256, 1100, 16, 8, 256, Some(1024)),
        (256, 1536, 16, 8, 256, Some(1024)),
        // tiny and odd windows: every query in a batch has its own first key
        (9, 40, 4, 2, 64, Some(5)),
        (33, 100, 6, 3, 96, Some(17)),
        (5, 77, 8, 1, 64, Some(64)),
        (3, 50, 16, 8, 256, Some(1)),
        (12, 300, 10, 2, 256, Some(100)),
        // full attention, one KV head of dim 512
        (1, 1, 16, 1, 512, None),
        (1, 9, 16, 1, 512, None),
        (1, 1000, 16, 1, 512, None),
        (1, 4097, 16, 1, 512, None),
        (2, 300, 16, 1, 512, None),
        (7, 120, 16, 1, 512, None),
        (256, 256, 16, 1, 512, None),
        (33, 500, 16, 1, 512, None),
        // other head dims above 256, and a window on the 512 kernel
        (3, 70, 4, 2, 320, None),
        (5, 200, 16, 1, 512, Some(48)),
        (1, 200, 16, 1, 512, Some(48)),
    ];
    for &(n_tok, n_kv, nh, nkv, hd, window) in cases {
        // scale 1.0 as in Gemma (q and k are RMS-normed). q of unit rms and k
        // sized so that the scores have the standard deviation 3 that the
        // tolerances of tests/seq.rs were derived for (3/16 * sqrt(256))
        let q = rng.normals(n_tok * nh * hd, 1.0);
        let k = rng.normals(n_kv * nkv * hd, 3.0 / (hd as f32).sqrt());
        let v = rng.normals(n_kv * nkv * hd, 2.0);
        let what = format!("attn n_tok={n_tok} n_kv={n_kv} {nh}/{nkv}/{hd} window={window:?}");
        let c = run_attn(&mut cpu, &q, &k, &v, n_tok, n_kv, nh, nkv, hd, window, 1.0);
        // the trait's definition of the window (per-query shifted views) is the masked softmax
        if n_tok * n_kv * nh * hd <= 40_000_000 {
            let r = window_reference(&q, &k, &v, n_tok, n_kv, nh, nkv, hd, window.unwrap_or(0), 1.0);
            assert_close(&format!("{what} (cpu vs definition)"), &c, &r, 1e-4, 1e-4 * rms(&r));
        }
        for mma in [false, true] {
            nv.options_mut().attn_mma_min_tokens = if mma { 16 } else { usize::MAX };
            let g = run_attn(&mut nv, &q, &k, &v, n_tok, n_kv, nh, nkv, hd, window, 1.0);
            if mma && hd == 256 && n_tok >= 16 && window.map_or(true, |w| n_kv <= w) {
                // tensor-core kernel: f16 queries and softmax weights (bound as in tests/seq.rs)
                let err: Vec<f32> = c.iter().zip(&g).map(|(a, b)| a - b).collect();
                assert!(rms(&err) < 6e-4 * rms(&c), "{what} (mma): rms error {:.3e} vs {:.3e}", rms(&err), rms(&c));
                assert_close(&format!("{what} (mma)"), &g, &c, 0.0, 6.4e-3);
            } else {
                // f32 kernels: same bound as `attention_matches_cpu`
                assert_close(&what, &g, &c, 2e-4, 2e-4 * rms(&c));
            }
        }
    }
}

/// The window really hides old keys: a query that would collapse on a key
/// outside its window must not see it.
#[test]
fn window_hides_keys_before_it() {
    let Some((_, mut nv)) = backends() else { return };
    let (n, nh, hd, win) = (40usize, 2usize, 64usize, 8usize);
    let mut rng = Rng(42);
    let k = rng.normals(n * nh * hd, 1.0);
    let v = rng.normals(n * nh * hd, 1.0);
    // query t = 30 * key (t - 10): 10 positions back, outside a window of 8
    let mut q = vec![0f32; n * nh * hd];
    for t in 10..n {
        for i in 0..nh * hd {
            q[t * nh * hd + i] = 30.0 * k[(t - 10) * nh * hd + i];
        }
    }
    let vh: Vec<f32> = v.iter().map(|x| host::f16_to_f32(host::f32_to_f16(*x))).collect();
    let full = run_attn(&mut nv, &q, &k, &v, n, n, nh, nh, hd, None, 1.0);
    let win_y = run_attn(&mut nv, &q, &k, &v, n, n, nh, nh, hd, Some(win), 1.0);
    for t in 10..n {
        let (o, target) = (&full[t * nh * hd..][..nh * hd], &vh[(t - 10) * nh * hd..][..nh * hd]);
        assert_close("unwindowed query collapses on its key", o, target, 1e-3, 1e-3);
        let w = &win_y[t * nh * hd..][..nh * hd];
        let d: f32 = w.iter().zip(target).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d > 0.5, "token {t}: the windowed query still sees the key 10 back");
    }
}
