//! `q4_router` (softmax over the experts, top-k, weights, shared gate) on
//! the device against `CpuBackend`: 512 and 256 experts of 2560 columns
//! (BF16, the model's), awkward counts and widths (F32), k from 1 to 32,
//! exact ties (duplicated expert rows: the lower id must win), 1 to 257
//! rows, each row's result independent of the other rows.
//!
//! The id set may differ from the cpu's only between experts whose exact
//! (f64) probabilities are within `NEAR` of each other relative to the
//! larger; the test counts and reports such swaps.
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::host::Rng;
use decodrs_gpu::DType;
use q4::{assert_rel, backends, bf, bits, probs, run_router, RouterCase};

const RS: &[usize] = &[1, 3, 8, 17, 257];
/// Relative probability gap below which a swapped pick is a near-tie.
const NEAR: f64 = 2e-6;

/// Check `got` ids against `want` row by row; returns the near-tie swaps.
fn check_ids(what: &str, got: &[u32], want: &[u32], x: &[f32], w: &[f32], cols: usize, ne: usize, k: usize) -> usize {
    let mut swaps = 0;
    for t in 0..got.len() / k {
        let (g, h) = (&got[t * k..(t + 1) * k], &want[t * k..(t + 1) * k]);
        if g == h {
            continue;
        }
        let p = probs(&x[t * cols..(t + 1) * cols], w, ne);
        for j in 0..k {
            if g[j] != h[j] {
                let (a, b) = (p[g[j] as usize], p[h[j] as usize]);
                let gap = (a - b).abs() / a.max(b);
                assert!(gap <= NEAR, "{what}: row {t} pick {j}: got {} (p {a:.9e}) want {} (p {b:.9e}), gap {gap:.2e}", g[j], h[j]);
                swaps += 1;
            }
        }
    }
    swaps
}

fn case(ne: usize, cols: usize, k: usize, dtype: DType, ties: bool, seed: u64) {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(seed);
    let rmax = 257;
    let round = |v: Vec<f32>| if dtype == DType::BF16 { bf(v) } else { v };
    let mut w = round(rng.normals(ne * cols, 1.0 / (cols as f32).sqrt()));
    if ties {
        // experts 2j + 1 copy 2j for j < 16, scaled up to win the top-k
        for e in 0..32.min(ne) {
            for i in 0..cols {
                let src = (e & !1) * cols + i;
                w[e * cols + i] = round(vec![w[src] * if e % 2 == 0 { 3.0 } else { 1.0 }])[0];
            }
            if e % 2 == 1 {
                let (a, b) = w.split_at_mut(e * cols);
                b[..cols].copy_from_slice(&a[(e - 1) * cols..e * cols]);
            }
        }
    }
    let shared = round(rng.normals(cols, 1.0 / (cols as f32).sqrt()));
    let x = rng.normals(rmax * cols, 2.0);
    let c = |r: usize| RouterCase { r, cols, ne, k, dtype, x: &x, w: &w, shared: &shared };
    let want = run_router(&mut cpu, &c(rmax), false);
    let full = run_router(&mut nv, &c(rmax), false);
    let what = format!("router {ne}x{cols} top{k} {dtype:?} ties={ties}");
    let swaps = check_ids(&what, &full.0, &want.0, &x, &w, cols, ne, k);
    println!("{what}: {swaps} near-tie swaps in {rmax} rows");
    if ties {
        assert_eq!(swaps, 0, "{what}: exact ties must go to the lower id");
    }
    for &r in RS {
        let got = run_router(&mut nv, &c(r), false);
        assert_eq!(got.0, full.0[..r * k], "{what} r={r}: ids depend on the other rows");
        assert_eq!(bits(&got.1), bits(&full.1[..r * k]), "{what} r={r}: weights depend on the other rows");
        assert_eq!(bits(&got.2), bits(&full.2[..r]), "{what} r={r}: sgate depends on the other rows");
    }
    // weights where the ids agree
    let (mut gw, mut ww) = (Vec::new(), Vec::new());
    for i in 0..rmax * k {
        if full.0[i] == want.0[i] {
            gw.push(full.1[i]);
            ww.push(want.1[i]);
        }
    }
    assert_rel(&format!("{what} weights"), &gw, &ww, 2e-6);
    assert_rel(&format!("{what} sgate"), &full.2, &want.2, 1e-6);
}

#[test]
fn q4_router_model_shapes() {
    case(512, 2560, 10, DType::BF16, false, 201);
    case(256, 2560, 10, DType::BF16, false, 202);
}

#[test]
fn q4_router_exact_ties() {
    case(512, 2560, 10, DType::BF16, true, 203);
    case(256, 2560, 10, DType::BF16, true, 204);
    case(40, 36, 10, DType::F32, true, 205);
}

#[test]
fn q4_router_awkward() {
    case(100, 36, 5, DType::F32, false, 206);
    case(37, 260, 32, DType::F32, false, 207);
    case(512, 2560, 1, DType::BF16, false, 208);
    case(33, 4, 3, DType::BF16, false, 209);
    case(10, 2052, 10, DType::F32, false, 210);
}
