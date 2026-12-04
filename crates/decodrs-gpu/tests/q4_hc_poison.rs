//! The quantized mixer's glue ops (`q4_hc_pre`, `q4_hc_lo`, `q4_hc_post`)
//! and the whole `q4_mix_q` against stale state: registers of every SM
//! filled with NaN before each device call, inputs between NaN guards,
//! outputs starting as NaN (a value read before it is written, or an output
//! left unwritten, shows up as NaN). Widths and ranks that leave lanes,
//! warps and CTAs partly empty.
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::host::Rng;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use q4::hc::{run_lo, run_mix_q, run_post, run_pre, MixQW, HC};
use q4::{assert_rel, backends, OutIn};

fn finite(what: &str, v: &[f32]) {
    assert!(v.iter().all(|x| x.is_finite()), "{what}: non-finite output");
}

#[test]
fn q4_hc_ops_poisoned() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(601);
    for &(n, rank) in &[(4usize, 1usize), (12, 31), (100, 33), (2044, 96), (2048, 256), (2560, 320)] {
        let w = HC * n;
        for r in [1usize, 3, 17, 33, 129] {
            let res = rng.normals(r * w, 1.0);
            let norm: Vec<f32> = rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect();
            let (src, wts, shared, sgate, inj) = (rng.normals(r * 3 * n, 0.5), rng.normals(r * 3, 0.3), rng.normals(r * n, 0.5), rng.normals(r, 0.3), rng.normals(r * HC, 1.0));
            for add in 0..3 {
                let a = match add {
                    0 => None,
                    1 => Some((OutIn::Plain(&src[..r * n]), &inj[..])),
                    _ => Some((OutIn::Moe { src: &src, wts: &wts, k: 3, shared: &shared, sgate: &sgate }, &inj[..])),
                };
                let what = format!("poisoned hc_pre n={n} r={r} add={add}");
                let (want, got) = (run_pre(&mut cpu, n, r, &res, a.as_ref(), &norm, true), run_pre(&mut nv, n, r, &res, a.as_ref(), &norm, true));
                for (g, h) in [(&got.0, &want.0), (&got.1, &want.1)] {
                    finite(&what, g);
                    assert_rel(&what, g, h, 1e-6);
                }
            }
            let lo = rng.normals(r * rank, 3.0);
            let what = format!("poisoned hc_lo rank={rank} r={r}");
            let (want, got) = (run_lo(&mut cpu, rank, r, &lo, Some(&inj), true), run_lo(&mut nv, rank, r, &lo, Some(&inj), true));
            for (g, h) in [(&got.0, &want.0), (&got.1, &want.1)] {
                finite(&what, g);
                assert_rel(&what, g, h, 1e-6);
            }
            let (xn, g) = (rng.normals(r * w, 1.0), rng.normals(r * w, 2.0));
            let what = format!("poisoned hc_post n={n} r={r}");
            let (want, got) = (run_post(&mut cpu, n, r, &xn, &g, true), run_post(&mut nv, n, r, &xn, &g, true));
            finite(&what, &got);
            assert_rel(&what, &got, &want, 1e-6);
        }
    }
}

/// The default composition at the 35B shape, poisoned (tests/q4_hc.rs
/// `q4_mix_q_35b_shape` for the bound).
#[test]
fn q4_mix_q_poisoned() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(602);
    let (n, rank) = (2048usize, 256usize);
    let w = HC * n;
    let (down, inject, up) = (random_matrix(QFmt::Q8_0, &mut rng, rank, w, 1), random_matrix(QFmt::Q8_0, &mut rng, HC, w, 1), random_matrix(QFmt::Q6K, &mut rng, w, rank, 1));
    let wq = MixQW { n, rank, down: (QFmt::Q8_0, &down), inject: Some((QFmt::Q8_0, &inject)), up: (QFmt::Q6K, &up) };
    for r in [1usize, 8, 33] {
        let res = rng.normals(r * w, 1.0);
        let norm: Vec<f32> = rng.normals(w, 0.2).iter().map(|v| 0.02 * (1.0 + v)).collect();
        let (src, inj) = (rng.normals(r * n, 0.5), rng.normals(r * HC, 1.0));
        let a = Some((OutIn::Plain(&src), &inj[..]));
        let what = format!("poisoned mix_q r={r}");
        let (want, got) = (run_mix_q(&mut cpu, &wq, r, &res, a.as_ref(), &norm, true), run_mix_q(&mut nv, &wq, r, &res, a.as_ref(), &norm, true));
        for (g, h, tol) in [(&got.0, &want.0, 1e-6f32), (&got.1, &want.1, 5e-2), (&got.2, &want.2, 5e-2)] {
            finite(&what, g);
            assert_rel(&what, g, h, tol);
        }
    }
}
