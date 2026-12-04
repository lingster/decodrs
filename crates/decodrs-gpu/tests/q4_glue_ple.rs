//! `q4_ple` (the n-gram block of block 1) on the device against
//! `CpuBackend`: several sequences per call whose dilated-conv histories
//! (9 positions) cross call boundaries in permuted history blocks, spans of
//! 1 to 257 rows, sequences that start at position 0 (zero history) and
//! ones that continue, the model's width and awkward ones, without and with
//! the pending combine of block 0's FFN (plain and MoE).
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::host::Rng;
use q4::{assert_rel, backends, ple_block_floats, run_ple, OutIn, PleCall, PleW};

/// Relative tolerance of res and the history (f32 vs f64 sums, ex2.approx).
const TOL: f32 = 2e-6;

/// Calls of (sequence, first position, rows); a sequence's positions
/// continue from its previous call.
fn plans() -> Vec<Vec<(usize, usize, usize)>> {
    vec![
        vec![(0, 0, 1)],
        vec![(1, 0, 5), (0, 1, 1), (2, 0, 12)],
        vec![(2, 12, 2), (1, 5, 9), (0, 2, 17), (3, 0, 3)],
        vec![(3, 3, 257), (2, 14, 1)],
        vec![(0, 19, 1), (1, 14, 1), (2, 15, 1), (3, 260, 1)],
    ]
}

fn case(n: usize, seed: u64) {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(seed);
    let w = 4 * n;
    let norms: Vec<Vec<f32>> = (0..3).map(|_| rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect()).collect();
    let taps = rng.normals(w * 4, 0.5);
    let wt = PleW { n, norms: [&norms[0], &norms[1], &norms[2]], taps: &taps };
    let blocks = [3u32, 0, 4, 1];
    let bf = ple_block_floats(n);
    // sequence 0's block (3) zero as its owner leaves it; the others random
    // (the op reads the history whatever it holds)
    let init: Vec<f32> = (0..5 * bf).map(|i| if i / bf == 3 { 0.0 } else { rng.normal() }).collect();
    let plans = plans();
    // per call: key_raw, value, res, then the pending combine's src (3 slots),
    // wts, shared, sgate, inj
    let data: Vec<[Vec<f32>; 8]> = plans
        .iter()
        .map(|p| {
            let r: usize = p.iter().map(|s| s.2).sum();
            [rng.normals(r * w, 1.5), rng.normals(r * n, 1.0), rng.normals(r * w, 1.0), rng.normals(r * 3 * n, 0.5), rng.normals(r * 3, 0.3), rng.normals(r * n, 0.5), rng.normals(r, 0.3), rng.normals(r * 4, 1.0)]
        })
        .collect();
    // calls alternate no combine, a plain one and an MoE one
    let calls: Vec<PleCall> = plans
        .iter()
        .zip(&data)
        .enumerate()
        .map(|(i, (p, d))| {
            let add = match i % 3 {
                0 => None,
                1 => Some((OutIn::Plain(&d[3][..]), &d[7][..])),
                _ => Some((OutIn::Moe { src: &d[3], wts: &d[4], k: 3, shared: &d[5], sgate: &d[6] }, &d[7][..])),
            };
            PleCall { seqs: p, add, key_raw: &d[0], value: &d[1], res: &d[2] }
        })
        .collect();
    let (want, wst) = run_ple(&mut cpu, &wt, &blocks, &init, &calls, false);
    let (got, gst) = run_ple(&mut nv, &wt, &blocks, &init, &calls, false);
    for (i, (g, h)) in got.iter().zip(&want).enumerate() {
        assert_rel(&format!("ple n={n} call {i} res"), g, h, TOL);
    }
    assert_rel(&format!("ple n={n} history"), &gst, &wst, TOL);
}

#[test]
fn q4_ple_model_width() {
    case(2560, 301);
}

#[test]
fn q4_ple_awkward_widths() {
    for (i, n) in [4usize, 36, 100, 516, 2052].into_iter().enumerate() {
        case(n, 310 + i as u64);
    }
}
