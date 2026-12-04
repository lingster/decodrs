//! `q4_mix` (hyper-connection mixer with its combine) on the device against
//! `CpuBackend`: the model's shape (4 x 2560, rank 320, BF16) with the MoE
//! combine, the plain combine and none (the output mixer), awkward widths
//! and ranks (multiples of 16 / 32 that leave tiles, warps and groups
//! partly empty; K = 4 n over 2560 so several groups), 1 to 257 rows,
//! against the CPU's tensor-core definition (f16-rounded operands). The device must also give every row the
//! same bits whatever rows share the call.
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::host::Rng;
use decodrs_gpu::DType;
use q4::{assert_rel, backends, bf, bits, run_mix, MixCase, OutIn};

/// Row counts run on the device; the cpu runs the largest once.
const RS: &[usize] = &[1, 2, 3, 8, 17, 33, 129, 257];

#[derive(Clone, Copy)]
enum Add {
    None,
    Plain,
    Moe(usize),
}

/// Relative tolerances (of `assert_rel`) for res, cur and inj. res differs
/// only by the sigmoid of the combine. cur and inj by f32 vs f64 sums and,
/// since the definition rounds operands to f16, by the rare operand whose
/// f32 value differs by an ulp between cpu and device (norm sums f64 vs
/// f32, exp vs ex2.approx, f64 vs mma sums) across a rounding boundary:
/// that product moves by 2^-11 of itself. One silu(lo) operand moves every
/// g of its row (measured up to 3e-5 absolute on these shapes, cur ~ 0.2
/// rms), one xn operand one inj / lo sum.
const TOL: (f32, f32, f32) = (1e-6, 3e-4, 3e-4);

/// `DECODRS_Q4_MIX_P1=1` (the two-part activation definition, on the CPU
/// and the device alike): an operand that straddles an f16 boundary now
/// moves its product by about 2^-22 instead of 2^-11, so cur and inj are
/// held to 5e-6 (measured worst 2e-6 on these cases). Run this file with
/// and without the switch.
fn tol() -> (f32, f32, f32) {
    if std::env::var("DECODRS_Q4_MIX_P1").is_ok_and(|v| v == "1") {
        (1e-6, 5e-6, 5e-6)
    } else {
        TOL
    }
}

fn case(n: usize, rank: usize, dtype: DType, add: Add, inject: bool, rmax: usize, seed: u64) {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(seed);
    let w = 4 * n;
    let round = |v: Vec<f32>| if dtype == DType::BF16 { bf(v) } else { v };
    let res = rng.normals(rmax * w, 1.0);
    let norm: Vec<f32> = rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect();
    let down = round(rng.normals(rank * w, 1.0 / (w as f32).sqrt()));
    let up = round(rng.normals(w * rank, 2.0 / (rank as f32).sqrt()));
    let inject_w = round(rng.normals(4 * w, 1.0 / (w as f32).sqrt()));
    let k = match add {
        Add::Moe(k) => k,
        _ => 1,
    };
    let src = rng.normals(rmax * k * n, 0.5);
    let wts: Vec<f32> = rng.normals(rmax * k, 0.3).iter().map(|v| v.abs()).collect();
    let shared = rng.normals(rmax * n, 0.5);
    let sgate: Vec<f32> = rng.normals(rmax, 1.0).iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
    let inj_prev = rng.normals(rmax * 4, 1.5);
    let out = match add {
        Add::None => None,
        Add::Plain => Some(OutIn::Plain(&src)),
        Add::Moe(k) => Some(OutIn::Moe { src: &src, wts: &wts, k, shared: &shared, sgate: &sgate }),
    };
    let c = |r: usize| MixCase {
        n,
        rank,
        r,
        dtype,
        res: &res,
        add: match &out {
            None => None,
            Some(OutIn::Plain(v)) => Some((OutIn::Plain(v), &inj_prev[..])),
            Some(OutIn::Moe { src, wts, k, shared, sgate }) => Some((OutIn::Moe { src, wts, k: *k, shared, sgate }, &inj_prev[..])),
        },
        norm: &norm,
        down: &down,
        up: &up,
        inject: inject.then_some(&inject_w[..]),
        inj_in_place: true,
    };
    let want = run_mix(&mut cpu, &c(rmax), false);
    let full = run_mix(&mut nv, &c(rmax), false);
    let what = format!("mix n={n} rank={rank} {dtype:?} inject={inject}");
    for &r in RS.iter().filter(|&&r| r <= rmax) {
        let got = run_mix(&mut nv, &c(r), false);
        assert_rel(&format!("{what} r={r} res"), &got.0, &want.0[..r * w], tol().0);
        assert_rel(&format!("{what} r={r} cur"), &got.1, &want.1[..r * n], tol().1);
        if inject {
            assert_rel(&format!("{what} r={r} inj"), &got.2, &want.2[..r * 4], tol().2);
        }
        // the same bits as the rows of the full call
        assert_eq!(bits(&got.0), bits(&full.0[..r * w]), "{what} r={r}: res depends on the other rows");
        assert_eq!(bits(&got.1), bits(&full.1[..r * n]), "{what} r={r}: cur depends on the other rows");
        assert_eq!(bits(&got.2), bits(&full.2[..got.2.len()]), "{what} r={r}: inj depends on the other rows");
    }
}

#[test]
fn q4_mix_model_shape_moe_combine() {
    case(2560, 320, DType::BF16, Add::Moe(10), true, 257, 101);
}

#[test]
fn q4_mix_model_shape_plain_combine() {
    case(2560, 320, DType::BF16, Add::Plain, true, 17, 102);
}

#[test]
fn q4_mix_output_mixer() {
    case(2560, 320, DType::BF16, Add::None, false, 17, 103);
}

#[test]
fn q4_mix_awkward_shapes() {
    for (i, &(n, rank, dtype, add)) in [
        (48usize, 32usize, DType::BF16, Add::Moe(3)),
        (112, 64, DType::BF16, Add::Plain),
        (528, 96, DType::BF16, Add::None),
        (2064, 160, DType::BF16, Add::Moe(1)),
        (16, 32, DType::BF16, Add::Plain),
        (272, 512, DType::BF16, Add::Plain),
        (656, 480, DType::BF16, Add::Moe(2)),
    ]
    .iter()
    .enumerate()
    {
        case(n, rank, dtype, add, i % 2 == 0, 257, 110 + i as u64);
    }
}
