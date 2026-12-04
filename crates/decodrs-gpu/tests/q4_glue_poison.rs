//! Qwen3.8-Flash-Next glue kernels against stale state: before every device
//! call the registers of every SM are filled with NaN
//! (`poison_registers_for_tests`), every input sits between NaN guards and
//! every output starts as NaN, so a register, shared word or byte read
//! before it is written, or an output element left unwritten, shows up as
//! NaN. Widths that leave lanes, warps and pairs without work; row counts
//! that reach every variant (1, 2, 3 .. 32, 33+ rows).
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::host::Rng;
use decodrs_gpu::DType;
use q4::{assert_rel, backends, bf, run_mix, run_ple, run_router, MixCase, OutIn, PleCall, PleW, RouterCase};

fn finite(what: &str, v: &[f32]) {
    assert!(v.iter().all(|x| x.is_finite()), "{what}: non-finite output");
}

#[test]
fn q4_mix_poisoned() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(401);
    for (n, rank, dtype) in [(16usize, 32usize, DType::BF16), (48, 32, DType::BF16), (112, 64, DType::BF16), (528, 96, DType::BF16), (48, 512, DType::BF16), (2560, 320, DType::BF16)] {
        let w = 4 * n;
        for r in [1usize, 3, 17, 33, 129] {
            for add in 0..3 {
                let round = |v: Vec<f32>| if dtype == DType::BF16 { bf(v) } else { v };
                let res = rng.normals(r * w, 1.0);
                let norm: Vec<f32> = rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect();
                let (down, up, inject) = (round(rng.normals(rank * w, 0.02)), round(rng.normals(w * rank, 0.1)), round(rng.normals(4 * w, 0.02)));
                let (src, wts, shared, sgate, inj) = (rng.normals(r * 3 * n, 0.5), rng.normals(r * 3, 0.3), rng.normals(r * n, 0.5), rng.normals(r, 0.3), rng.normals(r * 4, 1.0));
                let mk = || match add {
                    0 => None,
                    1 => Some((OutIn::Plain(&src[..r * n]), &inj[..])),
                    _ => Some((OutIn::Moe { src: &src, wts: &wts, k: 3, shared: &shared, sgate: &sgate }, &inj[..])),
                };
                let c1 = MixCase { n, rank, r, dtype, res: &res, add: mk(), norm: &norm, down: &down, up: &up, inject: (add != 1).then_some(&inject[..]), inj_in_place: add == 2 };
                let c2 = MixCase { add: mk(), ..c1 };
                let (want, got) = (run_mix(&mut cpu, &c1, true), run_mix(&mut nv, &c2, true));
                let what = format!("poisoned mix n={n} rank={rank} r={r} add={add}");
                // cur, inj: the f16-rounded operands (tests/q4_glue_mix.rs TOL)
                for (g, h, tol) in [(&got.0, &want.0, 1e-6f32), (&got.1, &want.1, q4::mix_tol()), (&got.2, &want.2, q4::mix_tol())] {
                    finite(&what, g);
                    assert_rel(&what, g, h, tol);
                }
            }
        }
    }
}

#[test]
fn q4_router_poisoned() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(402);
    for (ne, cols, k, dtype) in [(512usize, 2560usize, 10usize, DType::BF16), (37, 264, 32, DType::F32), (33, 8, 3, DType::BF16), (100, 36, 5, DType::F32)] {
        for r in [1usize, 2, 3, 17, 33] {
            let round = |v: Vec<f32>| if dtype == DType::BF16 { bf(v) } else { v };
            let (w, shared, x) = (round(rng.normals(ne * cols, 0.05)), round(rng.normals(cols, 0.05)), rng.normals(r * cols, 1.0));
            let c = RouterCase { r, cols, ne, k, dtype, x: &x, w: &w, shared: &shared };
            let (want, got) = (run_router(&mut cpu, &c, true), run_router(&mut nv, &c, true));
            let what = format!("poisoned router {ne}x{cols} top{k} r={r}");
            assert_eq!(got.0, want.0, "{what}: ids");
            finite(&what, &got.1);
            finite(&what, &got.2);
            assert_rel(&what, &got.1, &want.1, 2e-6);
            assert_rel(&what, &got.2, &want.2, 1e-6);
        }
    }
}

#[test]
fn q4_ple_poisoned() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(403);
    for n in [4usize, 36, 100, 2560] {
        let w = 4 * n;
        let norms: Vec<Vec<f32>> = (0..3).map(|_| rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect()).collect();
        let taps = rng.normals(w * 4, 0.5);
        let wt = PleW { n, norms: [&norms[0], &norms[1], &norms[2]], taps: &taps };
        let blocks = [1u32, 0, 2];
        let init = rng.normals(3 * q4::ple_block_floats(n), 1.0);
        for seqs in [vec![(0usize, 4usize, 1usize)], vec![(2, 0, 3), (0, 7, 1), (1, 9, 17)]] {
            let r: usize = seqs.iter().map(|s| s.2).sum();
            let (kr, v, res) = (rng.normals(r * w, 1.5), rng.normals(r * n, 1.0), rng.normals(r * w, 1.0));
            let (out, inj) = (rng.normals(r * n, 0.5), rng.normals(r * 4, 1.0));
            let calls = [PleCall { seqs: &seqs, add: Some((OutIn::Plain(&out), &inj[..])), key_raw: &kr, value: &v, res: &res }];
            let (want, wst) = run_ple(&mut cpu, &wt, &blocks, &init, &calls, true);
            let (got, gst) = run_ple(&mut nv, &wt, &blocks, &init, &calls, true);
            let what = format!("poisoned ple n={n} r={r}");
            finite(&what, &got[0]);
            finite(&what, &gst);
            assert_rel(&what, &got[0], &want[0], 2e-6);
            assert_rel(&what, &gst, &wst, 2e-6);
        }
    }
}
