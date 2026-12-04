//! The quantized mixer's glue ops (`q4_hc_pre`, `q4_hc_lo`, `q4_hc_post`;
//! Qwen4-35B-A3B) on the device against `CpuBackend`, at the 35B shapes
//! (n 2048, rank 256) and the Flash-Next shapes (n 2560, rank 320), plus
//! awkward widths, 1 to 257 rows; every row's bits independent of the rows
//! that share the call; the pre's combine written back with the same bits
//! as `q4_mix`'s pre; the whole default `q4_mix_q` (Q8_0 down / inject,
//! Q6_K up) against the CPU.
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::host::Rng;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::DType;
use q4::hc::{run_lo, run_mix_q, run_post, run_pre, MixQW, HC};
use q4::{assert_rel, backends, bf, bits, run_mix, MixCase, OutIn};

const RS: &[usize] = &[1, 2, 3, 8, 17, 33, 257];

/// res: only the combine's sigmoid differs (tests/q4_glue_mix.rs); xn: the
/// norm's squares in f32 against the cpu's f64; lo / cur: ex2.approx in
/// silu / sigmoid (relative error <= 2e-7 + 6e-8 |x|).
const TOL_RES: f32 = 1e-6;
const TOL_XN: f32 = 1e-6;
const TOL_ACT: f32 = 1e-6;
/// `q4_mix_q` through the quantized products (see `q4_mix_q_35b_shape`).
const TOL_LINQ: f32 = 5e-2;

/// The host inputs of one combine + norm case, for `rmax` rows.
struct PreData {
    res: Vec<f32>,
    norm: Vec<f32>,
    src: Vec<f32>,
    wts: Vec<f32>,
    shared: Vec<f32>,
    sgate: Vec<f32>,
    inj: Vec<f32>,
    k: usize,
}

impl PreData {
    fn new(rng: &mut Rng, n: usize, rmax: usize, k: usize) -> Self {
        let w = HC * n;
        PreData {
            res: rng.normals(rmax * w, 1.0),
            norm: rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect(),
            src: rng.normals(rmax * k.max(1) * n, 0.5),
            wts: rng.normals(rmax * k.max(1), 0.3).iter().map(|v| v.abs()).collect(),
            shared: rng.normals(rmax * n, 0.5),
            sgate: rng.normals(rmax, 1.0).iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(),
            inj: rng.normals(rmax * HC, 1.5),
            k,
        }
    }
    /// add: 0 none, 1 plain, 2 MoE with k slots
    fn add(&self, add: usize) -> Option<(OutIn<'_>, &[f32])> {
        match add {
            0 => None,
            1 => Some((OutIn::Plain(&self.src), &self.inj[..])),
            _ => Some((OutIn::Moe { src: &self.src, wts: &self.wts, k: self.k, shared: &self.shared, sgate: &self.sgate }, &self.inj[..])),
        }
    }
}

fn pre_case(n: usize, k: usize, rmax: usize, seed: u64) {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(seed);
    let d = PreData::new(&mut rng, n, rmax, k);
    let w = HC * n;
    for add in 0..3 {
        let what = format!("hc_pre n={n} add={add}");
        let want = run_pre(&mut cpu, n, rmax, &d.res, d.add(add).as_ref(), &d.norm, false);
        let full = run_pre(&mut nv, n, rmax, &d.res, d.add(add).as_ref(), &d.norm, false);
        for &r in RS.iter().filter(|&&r| r <= rmax) {
            let got = run_pre(&mut nv, n, r, &d.res, d.add(add).as_ref(), &d.norm, false);
            assert_rel(&format!("{what} r={r} res"), &got.0, &want.0[..r * w], TOL_RES);
            assert_rel(&format!("{what} r={r} xn"), &got.1, &want.1[..r * w], TOL_XN);
            assert_eq!(bits(&got.0), bits(&full.0[..r * w]), "{what} r={r}: res depends on the other rows");
            assert_eq!(bits(&got.1), bits(&full.1[..r * w]), "{what} r={r}: xn depends on the other rows");
        }
    }
}

#[test]
fn q4_hc_pre_35b_shape() {
    pre_case(2048, 8, 257, 501);
}

#[test]
fn q4_hc_pre_flash_shape() {
    pre_case(2560, 10, 257, 502);
}

#[test]
fn q4_hc_pre_awkward_widths() {
    for (i, &(n, k)) in [(4usize, 1usize), (12, 3), (100, 2), (2044, 5)].iter().enumerate() {
        pre_case(n, k, 33, 510 + i as u64);
    }
}

/// The combine written back by `q4_hc_pre` has the bits of `q4_mix`'s (the
/// same kernel), with and without the MoE sum.
#[test]
fn q4_hc_pre_res_equals_q4_mix() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(503);
    for &(n, rank, k) in &[(2048usize, 256usize, 8usize), (2560, 320, 10)] {
        let r = 17;
        let w = HC * n;
        let d = PreData::new(&mut rng, n, r, k);
        let down = bf(rng.normals(rank * w, 0.02));
        let up = bf(rng.normals(w * rank, 0.1));
        let inject = bf(rng.normals(HC * w, 0.02));
        for add in 1..3 {
            let c = MixCase { n, rank, r, dtype: DType::BF16, res: &d.res, add: d.add(add), norm: &d.norm, down: &down, up: &up, inject: Some(&inject), inj_in_place: false };
            let mix = run_mix(&mut nv, &c, false);
            let pre = run_pre(&mut nv, n, r, &d.res, d.add(add).as_ref(), &d.norm, false);
            assert_eq!(bits(&pre.0), bits(&mix.0), "n={n} add={add}: q4_hc_pre's res differs from q4_mix's");
        }
    }
}

#[test]
fn q4_hc_lo_against_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(504);
    for &rank in &[256usize, 320, 1, 31, 33] {
        let rmax = 257;
        let lo = rng.normals(rmax * rank, 3.0);
        let inj = rng.normals(rmax * HC, 1.0);
        for with_inj in [true, false] {
            let ij = with_inj.then_some(&inj[..]);
            let what = format!("hc_lo rank={rank} inj={with_inj}");
            let want = run_lo(&mut cpu, rank, rmax, &lo, ij, false);
            let full = run_lo(&mut nv, rank, rmax, &lo, ij, false);
            for &r in RS {
                let got = run_lo(&mut nv, rank, r, &lo, ij, false);
                assert_rel(&format!("{what} r={r} lo"), &got.0, &want.0[..r * rank], TOL_ACT);
                // inj * 1/4 is exact
                assert_eq!(bits(&got.1), bits(&want.1[..got.1.len()]), "{what} r={r}: inj");
                assert_eq!(bits(&got.0), bits(&full.0[..r * rank]), "{what} r={r}: lo depends on the other rows");
            }
        }
    }
}

#[test]
fn q4_hc_post_against_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(505);
    for &n in &[2048usize, 2560, 1, 7, 2047] {
        let rmax = 257;
        let xn = rng.normals(rmax * HC * n, 1.0);
        let g = rng.normals(rmax * HC * n, 2.0);
        let what = format!("hc_post n={n}");
        let want = run_post(&mut cpu, n, rmax, &xn, &g, false);
        let full = run_post(&mut nv, n, rmax, &xn, &g, false);
        for &r in RS {
            let got = run_post(&mut nv, n, r, &xn, &g, false);
            assert_rel(&format!("{what} r={r} cur"), &got, &want[..r * n], TOL_ACT);
            assert_eq!(bits(&got), bits(&full[..r * n]), "{what} r={r}: cur depends on the other rows");
        }
    }
}

/// The whole default `q4_mix_q` at the 35B shape (Q8_0 down and inject,
/// Q6_K up, the MoE combine) against the CPU's exact-f32 definition: the
/// device's `linear_q` rounds the activations to 8 bits: on these matrices
/// one product's error measured 0.55% of its output rms (rms) and 3.5% at
/// worst, against the CPU on the same input. The glue ops themselves are
/// checked at 1e-6 above; here the bound is the products'.
#[test]
fn q4_mix_q_35b_shape() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(506);
    let (n, rank, rmax) = (2048usize, 256usize, 257usize);
    let w = HC * n;
    let mut d = PreData::new(&mut rng, n, rmax, 8);
    // random_matrix's weights are O(1): a small gamma keeps lo and g O(1)
    // (silu and sigmoid off their flat ends), like the model's
    d.norm.iter_mut().for_each(|v| *v *= 0.02);
    let down = random_matrix(QFmt::Q8_0, &mut rng, rank, w, 1);
    let inject = random_matrix(QFmt::Q8_0, &mut rng, HC, w, 1);
    let up = random_matrix(QFmt::Q6K, &mut rng, w, rank, 1);
    for add in [0usize, 2] {
        let wq = MixQW { n, rank, down: (QFmt::Q8_0, &down), inject: (add != 0).then_some((QFmt::Q8_0, &inject[..])), up: (QFmt::Q6K, &up) };
        let what = format!("mix_q 35B add={add}");
        let want = run_mix_q(&mut cpu, &wq, rmax, &d.res, d.add(add).as_ref(), &d.norm, false);
        let full = run_mix_q(&mut nv, &wq, rmax, &d.res, d.add(add).as_ref(), &d.norm, false);
        for &r in &[1usize, 3, 8, 33, 257] {
            let got = run_mix_q(&mut nv, &wq, r, &d.res, d.add(add).as_ref(), &d.norm, false);
            assert_rel(&format!("{what} r={r} res"), &got.0, &want.0[..r * w], TOL_RES);
            assert_rel(&format!("{what} r={r} cur"), &got.1, &want.1[..r * n], TOL_LINQ);
            assert_rel(&format!("{what} r={r} inj"), &got.2, &want.2[..got.2.len()], TOL_LINQ);
            assert_eq!(bits(&got.1), bits(&full.1[..r * n]), "{what} r={r}: cur depends on the other rows");
            assert_eq!(bits(&got.2), bits(&full.2[..got.2.len()]), "{what} r={r}: inj depends on the other rows");
        }
    }
}
