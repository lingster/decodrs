//! Batched attention on the tensor cores at Gemma 4's two geometries
//! against the scalar CPU oracle:
//!
//! * sliding-window layers (16 query heads, 8 KV heads, head dim 256, window
//!   1024): `attn_mma_win`, and `attn_mma` while the window hides nothing;
//! * full layers (16 query heads on ONE KV head, head dim 512): `attn_mma512`.
//!
//! # The bound
//!
//! The kernels round the scaled queries and the softmax weights to f16 (K
//! and V are f16 in the cache on both sides) and accumulate in f32, exactly
//! as the first model's `attn_mma` (tests/seq.rs, whose derivation this is):
//!
//! * a score is a sum of `hd` products q_i k_i, each q_i with a relative
//!   rounding error of 2^-12/sqrt(3) = 1.4e-4: an absolute error of
//!   1.4e-4 * rms(q) * rms(k) * scale * sqrt(hd) per score. The data below
//!   has rms(q) = 1, rms(k) = 3/sqrt(hd), scale = 1 (Gemma norms q and k and
//!   does not scale): 4.2e-4 per score at either head dim, which is the
//!   relative error of each softmax weight (the scores have sigma 3, as
//!   in tests/seq.rs);
//! * each weight is rounded to f16: another 1.4e-4 relative.
//!
//! So a weight carries sigma_w = 4.5e-4 relative noise and an output element
//! sum_j w_j v_j picks up sigma_w * sqrt(sum_j w_j^2 v_j^2): at most
//! 4.5e-4 * rms(V) / sqrt(2) = 6.4e-4 absolute where two keys share a query
//! (rms(V) = 2; one key alone is exact), less the more keys share it. The
//! check allows 10 sigma of that worst case on every element (6.4e-3
//! absolute) and requires the rms error over a case to be at the 1 sigma
//! level (< 6e-4 * rms(out)). A masking or tiling mistake puts a wrong key
//! in or leaves a visible one out, which moves outputs by O(rms(V)) = O(1).
//!
//! The oracle is `CpuBackend::attention` / `attention_window`, run on slices
//! of the query tokens in parallel threads (each slice is the same call the
//! whole batch would make: its queries are the last rows of a shorter cache).
mod common;
use bonsai_gpu::cpu::CpuBackend;
use bonsai_gpu::host::Rng;
use bonsai_gpu::nv::NvBackend;
use bonsai_gpu::{AttnArgs, Backend};
use common::*;

#[derive(Clone, Copy, Debug)]
struct Case {
    n_tok: usize,
    n_kv: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    /// 0: `attention`; otherwise `attention_window`
    window: usize,
}

const fn c(n_tok: usize, n_kv: usize, nh: usize, nkv: usize, hd: usize, window: usize) -> Case {
    Case { n_tok, n_kv, nh, nkv, hd, window }
}

struct Data {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn data(rng: &mut Rng, cs: &Case) -> Data {
    Data {
        q: rng.normals(cs.n_tok * cs.nh * cs.hd, 1.0),
        k: rng.normals(cs.n_kv * cs.nkv * cs.hd, 3.0 / (cs.hd as f32).sqrt()),
        v: rng.normals(cs.n_kv * cs.nkv * cs.hd, 2.0),
    }
}

/// Query tokens `t0..t1` of the case on `be`.
fn run<B: Backend>(be: &mut B, cs: &Case, d: &Data, t0: usize, t1: usize) -> Vec<f32> {
    run_counted(be, cs, d, t0, t1, |_| 0).0
}

/// ... and the difference of `count` across the attention call.
fn run_counted<B: Backend>(be: &mut B, cs: &Case, d: &Data, t0: usize, t1: usize, count: impl Fn(&B) -> u64) -> (Vec<f32>, u64) {
    let w = cs.nh * cs.hd;
    let n_kv = cs.n_kv - cs.n_tok + t1;
    let n = n_kv * cs.nkv * cs.hd;
    let bq = be.alloc_f32(&d.q[t0 * w..t1 * w]).unwrap();
    let bk32 = be.alloc_f32(&d.k[..n]).unwrap();
    let bv32 = be.alloc_f32(&d.v[..n]).unwrap();
    let bk = be.alloc(n * 2).unwrap();
    let bv = be.alloc(n * 2).unwrap();
    be.store_f16(bk32.into(), bk.into(), n).unwrap();
    be.store_f16(bv32.into(), bv.into(), n).unwrap();
    let bo = be.alloc((t1 - t0) * w * 4).unwrap();
    let a = AttnArgs { q: bq.into(), k_cache: bk.into(), v_cache: bv.into(), out: bo.into(), n_tok: t1 - t0, n_kv, n_head: cs.nh, n_head_kv: cs.nkv, hd: cs.hd, scale: 1.0 };
    let n0 = count(be);
    if cs.window != 0 {
        be.attention_window(&a, cs.window).unwrap();
    } else {
        be.attention(&a).unwrap();
    }
    let n = count(be) - n0;
    let y = be.download_f32(bo.into(), (t1 - t0) * w).unwrap();
    for b in [bq, bk32, bv32, bk, bv, bo] {
        be.free(b).unwrap();
    }
    (y, n)
}

/// The CPU oracle, query tokens split over threads.
fn oracle(cs: &Case, d: &Data) -> Vec<f32> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16).min(cs.n_tok);
    let per = cs.n_tok.div_ceil(threads);
    let mut out = Vec::with_capacity(cs.n_tok * cs.nh * cs.hd);
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..cs.n_tok)
            .step_by(per)
            .map(|t0| {
                let t1 = (t0 + per).min(cs.n_tok);
                s.spawn(move || run(&mut CpuBackend::new(), cs, d, t0, t1))
            })
            .collect();
        for h in hs {
            out.extend(h.join().unwrap());
        }
    });
    out
}

/// Which tensor-core kernel a case must run on (the test fails if the
/// launch logic sends it anywhere else: a fallback to the f32 kernels would
/// pass the bound without testing anything).
fn check(nv: &mut NvBackend, rng: &mut Rng, cs: &Case) {
    let d = data(rng, cs);
    let want = oracle(cs, &d);
    let s = rms(&want);
    let mut first: Option<Vec<f32>> = None;
    // every CTA size the kernel has (0 = the launch logic's choice)
    let sizes: &[usize] = if cs.hd == 512 { &[0, 2, 4] } else { &[0, 1, 3, 6] };
    for &warps in sizes {
        nv.set_attn_mma_warps(warps);
        // the per-query f32 kernels need a merge launch too
        let (g, launches) = run_counted(nv, cs, &d, 0, cs.n_tok, |nv| nv.launch_count());
        assert_eq!(launches, 1, "{cs:?}: not a single tensor-core launch");
        let err: Vec<f32> = want.iter().zip(&g).map(|(a, b)| a - b).collect();
        let e = rms(&err);
        if warps == 0 {
            println!("{cs:?}: rms error {:.2e} x rms(out), max {:.2e}", e / s, err.iter().fold(0f32, |a, b| a.max(b.abs())));
        }
        assert!(g.iter().all(|x| x.is_finite()), "{cs:?} warps={warps}: non-finite output");
        assert!(e < 6e-4 * s, "{cs:?} warps={warps}: rms error {e:.3e} vs rms(out) {s:.3e}");
        assert_close(&format!("{cs:?} warps={warps}"), &g, &want, 0.0, 6.4e-3);
        // A row's arithmetic does not depend on how rows are tiled into
        // CTAs: same blocks of 16 keys in the same order (a CTA that starts
        // earlier only adds blocks that are entirely masked for the row,
        // i.e. zeros)
        match &first {
            None => first = Some(g),
            Some(f) => assert!(f.iter().zip(&g).all(|(a, b)| a == b), "{cs:?}: results depend on the CTA size (warps={warps})"),
        }
    }
    nv.set_attn_mma_warps(0);
    // A window that hides nothing is plain attention, bit for bit (the
    // windowed entries only add masks that never fire and start the running
    // maximum at -1e30 instead of -inf)
    if cs.window != 0 && cs.n_kv <= cs.window {
        let plain = run(nv, &Case { window: 0, ..*cs }, &d, 0, cs.n_tok);
        assert!(plain.iter().zip(first.as_ref().unwrap()).all(|(a, b)| a.to_bits() == b.to_bits()), "{cs:?}: differs from plain attention");
    }
}

const W: usize = 1024;

/// Sliding-window layers: 16 / 8 / 256, window 1024.
#[test]
fn window_layers() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(71);
    for cs in [
        // the window hides nothing: cache shorter than / equal to the window
        c(16, 16, 16, 8, 256, W),
        c(64, 1000, 16, 8, 256, W),
        c(256, 1024, 16, 8, 256, W),
        // it starts hiding inside the batch (first query at position < 1024)
        c(16, 1030, 16, 8, 256, W),
        c(64, 1087, 16, 8, 256, W),
        c(255, 1100, 16, 8, 256, W),
        c(256, 1279, 16, 8, 256, W),
        // every query's window starts after key 0; n_kv - n_tok on and off a block boundary
        c(256, 1280, 16, 8, 256, W),
        c(256, 2048, 16, 8, 256, W),
        c(255, 2049, 16, 8, 256, W),
        c(64, 3001, 16, 8, 256, W),
        c(16, 4000, 16, 8, 256, W),
    ] {
        check(&mut nv, &mut rng, &cs);
    }
}

/// Windows that start inside the batch (shorter than it), at its first
/// token, one key wide, wider than the cache; other head groupings.
#[test]
fn window_edges() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(72);
    for cs in [
        // shorter than the batch: late queries see only keys of the batch
        c(256, 300, 16, 8, 256, 100),
        c(64, 64, 16, 8, 256, 16),
        c(255, 255, 16, 8, 256, 17),
        c(64, 500, 16, 8, 256, 64),
        // exactly the batch: the last query's window starts at the batch's first token
        c(64, 500, 16, 8, 256, 64 + 1),
        c(256, 1000, 16, 8, 256, 256),
        // the first query's window starts at the batch's first token (it sees itself only)
        c(16, 700, 16, 8, 256, 1),
        c(256, 256, 16, 8, 256, 1),
        c(64, 300, 16, 8, 256, 2),
        // wider than the cache
        c(256, 700, 16, 8, 256, 1024),
        c(64, 64, 16, 8, 256, 1_000_000),
        c(16, 2000, 16, 8, 256, usize::MAX >> 1),
        // other groupings: 1, 3, 5 and 6 query heads per KV head
        c(33, 100, 6, 3, 256, 17),
        c(16, 3000, 10, 2, 256, 1024),
        c(50, 1500, 8, 8, 256, 1024),
        c(37, 2500, 6, 1, 256, 1024),
        c(100, 1400, 24, 4, 256, 1024),
        c(17, 333, 3, 1, 256, 40),
        // a window on the 512-dim kernel
        c(64, 300, 16, 1, 512, 48),
        c(256, 600, 16, 1, 512, 300),
        c(16, 100, 16, 1, 512, 1000),
        c(255, 1300, 16, 1, 512, 1024),
        c(33, 200, 4, 2, 512, 7),
        c(64, 64, 16, 1, 512, 1),
    ] {
        check(&mut nv, &mut rng, &cs);
    }
}

/// Full layers: 16 query heads on one KV head of dim 512.
#[test]
fn full_layers() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(73);
    for cs in [
        c(16, 16, 16, 1, 512, 0),
        c(16, 17, 16, 1, 512, 0),
        c(17, 40, 16, 1, 512, 0),
        c(64, 64, 16, 1, 512, 0),
        c(64, 1000, 16, 1, 512, 0),
        c(255, 255, 16, 1, 512, 0),
        c(256, 256, 16, 1, 512, 0),
        c(256, 1024, 16, 1, 512, 0),
        c(255, 2048, 16, 1, 512, 0),
        // other groupings: the 16 rows of a warp pair span several tokens
        c(33, 200, 4, 2, 512, 0),
        c(20, 77, 6, 1, 512, 0),
        c(17, 300, 3, 3, 512, 0),
        c(40, 1111, 5, 1, 512, 0),
    ] {
        check(&mut nv, &mut rng, &cs);
    }
}

/// Both geometries over deep caches (to 8192 keys and past), at every batch
/// size of the brief.
#[test]
fn deep_caches() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(74);
    for cs in [
        c(256, 4099, 16, 1, 512, 0),
        c(16, 8200, 16, 1, 512, 0),
        c(64, 8192, 16, 1, 512, 0),
        c(255, 8191, 16, 1, 512, 0),
        c(256, 9000, 16, 1, 512, 0),
        c(256, 8192, 16, 8, 256, W),
        c(255, 8200, 16, 8, 256, W),
        c(64, 9001, 16, 8, 256, W),
        c(16, 8192, 16, 8, 256, W),
    ] {
        check(&mut nv, &mut rng, &cs);
    }
}

/// Below `attn_mma_min_tokens` and with the threshold out of reach (the
/// server's `--exact`) the same calls run on the f32 kernels and meet their
/// tighter bound (tests/gemma.rs, tests/seq.rs).
#[test]
fn exact_option_keeps_the_f32_kernels() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(75);
    for (cs, min_tokens) in [
        (c(15, 1500, 16, 8, 256, W), 16),
        (c(15, 700, 16, 1, 512, 0), 16),
        (c(64, 1500, 16, 8, 256, W), usize::MAX),
        (c(64, 700, 16, 1, 512, 0), usize::MAX),
    ] {
        nv.options_mut().attn_mma_min_tokens = min_tokens;
        let d = data(&mut rng, &cs);
        let want = oracle(&cs, &d);
        let (g, launches) = run_counted(&mut nv, &cs, &d, 0, cs.n_tok, |nv| nv.launch_count());
        assert_eq!(launches, 2, "{cs:?}: expected a per-query kernel and its merge");
        assert_close(&format!("{cs:?} (f32)"), &g, &want, 2e-4, 2e-4 * rms(&want));
    }
}

/// The window really hides old keys on the tensor-core path: a query that
/// would collapse on a key just outside its window must not see it, and one
/// that collapses on the oldest key inside it must.
#[test]
fn window_boundary_is_exact() {
    let Some((_, mut nv)) = backends() else { return };
    for (nh, nkv, hd) in [(16usize, 8usize, 256usize), (16, 1, 512)] {
        let (n_tok, n_kv, win) = (64usize, 400usize, 100usize);
        let g = nh / nkv;
        let mut rng = Rng(76);
        let k = rng.normals(n_kv * nkv * hd, 3.0 / (hd as f32).sqrt());
        let v = rng.normals(n_kv * nkv * hd, 2.0);
        let vh: Vec<f32> = v.iter().map(|x| bonsai_gpu::host::f16_to_f32(bonsai_gpu::host::f32_to_f16(*x))).collect();
        for back in [win - 1, win] {
            // query (t, h) = 8 * key (p - back) of its KV head: |k|^2 = 9, so
            // that key scores 72 against O(8 * 3) for the others
            let mut q = vec![0f32; n_tok * nh * hd];
            for t in 0..n_tok {
                let p = n_kv - n_tok + t;
                for h in 0..nh {
                    for i in 0..hd {
                        q[(t * nh + h) * hd + i] = 8.0 * k[((p - back) * nkv + h / g) * hd + i];
                    }
                }
            }
            let cs = c(n_tok, n_kv, nh, nkv, hd, win);
            let y = run(&mut nv, &cs, &Data { q, k: k.clone(), v: v.clone() }, 0, n_tok);
            for t in 0..n_tok {
                let p = n_kv - n_tok + t;
                for h in 0..nh {
                    let o = &y[(t * nh + h) * hd..][..hd];
                    let target = &vh[((p - back) * nkv + h / g) * hd..][..hd];
                    let dist = o.iter().zip(target).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    if back < win {
                        assert!(dist < 1e-2, "hd {hd} t {t} h {h}: the oldest key of the window is not seen ({dist})");
                    } else {
                        assert!(dist > 0.5, "hd {hd} t {t} h {h}: the key just before the window is seen");
                    }
                }
            }
        }
    }
}

/// The exact kernel that shares K/V rows between the query heads of a KV
/// head at head dims above 256 (`attention_g512`: the decode pass of the
/// full layers, batches below `attn_mma_min_tokens`, and every batch under
/// `--exact`), against the oracle and against the one-CTA-per-head kernel
/// it replaces (`attention_h512`).
///
/// Bound as `attention_matches_cpu` in tests/seq.rs: K and V are the same
/// f16 values on both sides; an f32 dot of up to 512 terms, `ex2.approx`
/// and f32 accumulation over the keys stay far below 2e-4 relative plus
/// 2e-4 * rms(out) absolute (measured: at most 3% of it, either kernel).
#[test]
fn shared_kv_exact_512() {
    let Some((_, mut nv)) = backends() else { return };
    nv.options_mut().attn_mma_min_tokens = usize::MAX;
    let mut rng = Rng(77);
    for cs in [
        // decode at depth: one query, 16 heads on one KV head
        c(1, 1, 16, 1, 512, 0),
        c(1, 2, 16, 1, 512, 0),
        c(1, 17, 16, 1, 512, 0),
        c(1, 63, 16, 1, 512, 0),
        c(1, 64, 16, 1, 512, 0),
        c(1, 1000, 16, 1, 512, 0),
        c(1, 1024, 16, 1, 512, 0),
        c(1, 2049, 16, 1, 512, 0),
        c(1, 4352, 16, 1, 512, 0),
        c(1, 8192, 16, 1, 512, 0),
        c(1, 8201, 16, 1, 512, 0),
        // small batches and an exact 64-token chunk
        c(2, 300, 16, 1, 512, 0),
        c(7, 120, 16, 1, 512, 0),
        c(15, 3000, 16, 1, 512, 0),
        c(64, 700, 16, 1, 512, 0),
        // windows
        c(1, 200, 16, 1, 512, 48),
        c(5, 200, 16, 1, 512, 48),
        c(3, 50, 16, 1, 512, 1),
        c(2, 2000, 16, 1, 512, 1024),
        // other groupings and head dims between 257 and 512
        c(3, 70, 4, 2, 320, 0),
        c(2, 500, 6, 6, 512, 0),
        c(4, 333, 10, 2, 384, 0),
        c(1, 900, 12, 4, 257, 0),
        c(2, 129, 5, 1, 500, 33),
    ] {
        let d = data(&mut rng, &cs);
        let want = oracle(&cs, &d);
        let (g, launches) = run_counted(&mut nv, &cs, &d, 0, cs.n_tok, |nv| nv.launch_count());
        // (the one or two queries of a windowed decode pass are a launch pair each)
        let calls = if cs.window != 0 && cs.n_kv > cs.window && cs.n_tok <= 2 { cs.n_tok as u64 } else { 1 };
        assert_eq!(launches, 2 * calls, "{cs:?}: expected one kernel and its merge");
        let tol = 2e-4 * rms(&want);
        let (worst_g, _) = worst(&g, &want, 2e-4, tol);
        assert_close(&format!("{cs:?} (K/V shared)"), &g, &want, 2e-4, tol);
        nv.set_attention_ungrouped(true);
        let h = run(&mut nv, &cs, &d, 0, cs.n_tok);
        nv.set_attention_ungrouped(false);
        let (worst_h, _) = worst(&h, &want, 2e-4, tol);
        println!("{cs:?}: worst error / tolerance: shared {worst_g:.3}, per head {worst_h:.3}");
        assert_close(&format!("{cs:?} (per head)"), &h, &want, 2e-4, tol);
    }
    // more than 16 query heads per KV head: the per-head kernel still serves them
    let cs = c(2, 90, 17, 1, 512, 0);
    let d = data(&mut rng, &cs);
    let want = oracle(&cs, &d);
    let g = run(&mut nv, &cs, &d, 0, cs.n_tok);
    assert_close(&format!("{cs:?}"), &g, &want, 2e-4, 2e-4 * rms(&want));
}
