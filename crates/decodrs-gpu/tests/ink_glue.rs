//! Inkling-2 glue on the device against `CpuBackend` (the definition of
//! correct): soft-cap, situ, small dense products, router. Real shapes and
//! awkward row counts; every op also checks that a row's result is the
//! same bits whatever rows share the call.
#[path = "ink_common/mod.rs"]
mod ink;

use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::ink::{InkDense, InkRouter, InklingOps};
use decodrs_gpu::DType;
use ink::{assert_bound, assert_rel, bits, get, get_u32, Bufs, RS};

#[test]
fn ink_glue_math_error() {
    let Some((_, mut nv)) = ink::backends() else { return };
    // tanh through softcap with cap 1 (x * 1 exact): both branches, the
    // switch at 0.55, saturation and tiny values
    let mut x: Vec<f32> = (0..200_000).map(|i| (i as f32 - 100_000.0) * 1e-4).collect();
    x.extend((0..2000).map(|i| (i as f32 - 1000.0) * 0.05));
    x.extend([1e-30f32, -1e-30, 1e-10, 0.0, -0.0, 0.549_999_9, 0.55, 0.550_000_1, 9.0, 20.0, 100.0, -100.0]);
    let mut b = Bufs::default();
    let (bx, by) = (b.f32(&mut nv, &x), b.zeros(&mut nv, x.len()));
    nv.ink_softcap(bx, x.len(), by, 1, x.len(), 1.0).unwrap();
    let y = get(&mut nv, by, x.len());
    let mut worst = 0f64;
    for (&xi, &yi) in x.iter().zip(&y) {
        let t = (xi as f64).tanh();
        assert_eq!(yi.is_sign_negative(), xi.is_sign_negative(), "sign of tanh({xi})");
        if t != 0.0 {
            worst = worst.max((yi as f64 - t).abs() / t.abs());
        }
    }
    println!("tanh: max relative error {worst:.3e}");
    assert!(worst <= 2.5e-7, "tanh relative error {worst:.3e}");
    b.free(&mut nv);
}

fn softcap<B: InklingOps>(be: &mut B, x: &[f32], stride: usize, n: usize, r: usize) -> Vec<f32> {
    let mut b = Bufs::default();
    let (bx, by) = (b.f32(be, x), b.zeros(be, r * n));
    be.ink_softcap(bx, stride, by, r, n, 30.0).unwrap();
    let y = get(be, by, r * n);
    b.free(be);
    y
}

#[test]
fn ink_softcap_matches_cpu() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(3);
    // the real head (padded vocabulary) and a small one at every row count
    let mut cases = vec![(200_058usize, 201_024usize, 1usize), (200_058, 201_024, 3)];
    cases.extend(RS.iter().map(|&r| (1000, 1024, r)));
    for (n, stride, r) in cases {
        let x = rng.normals(r * stride, 40.0);
        let want = softcap(&mut cpu, &x, stride, n, r);
        let got = softcap(&mut nv, &x, stride, n, r);
        // tanh 2.5e-7 relative plus the rounding of x / cap and of * cap
        assert_bound(&format!("softcap n={n} r={r}"), &got, &want, |i| 5e-7 * want[i].abs() + 1e-37);
        let t = r - 1;
        assert_eq!(bits(&softcap(&mut nv, &x[t * stride..(t + 1) * stride], stride, n, 1)), bits(&got[t * n..]), "softcap row {t} alone");
    }
}

fn situ<B: InklingOps>(be: &mut B, gu: &[f32], n: usize, nff: usize, lbeta: f32) -> Vec<f32> {
    let mut b = Bufs::default();
    let (bg, by) = (b.f32(be, &gu[..n * 2 * nff]), b.zeros(be, n * nff));
    be.ink_situ(bg, by, n, nff, 4.0, lbeta).unwrap();
    let y = get(be, by, n * nff);
    b.free(be);
    y
}

#[test]
fn ink_situ_matches_cpu() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(5);
    let nff = 1152;
    // lbeta 25 (the model) and 0 (no tanh on the up half)
    for (&r, lbeta) in RS.iter().flat_map(|r| [(r, 25.0f32), (r, 0.0)]) {
        let n = r * 8;
        let gu = rng.normals(n * 2 * nff, 6.0);
        let want = situ(&mut cpu, &gu, n, nff, lbeta);
        let got = situ(&mut nv, &gu, n, nff, lbeta);
        // two tanh, one sigmoid (|g| <~ 30: 2e-6), four roundings
        assert_bound(&format!("situ r={r} lbeta={lbeta}"), &got, &want, |i| 3e-6 * want[i].abs() + 1e-37);
        let t = n - 1;
        assert_eq!(bits(&situ(&mut nv, &gu[t * 2 * nff..], 1, nff, lbeta)), bits(&got[t * nff..]), "situ row {t} alone");
    }
}

/// One `ink_linear_small` call of `shapes` (rows, cols, dtype) on `r` rows;
/// returns the outputs and the bound of each output element.
fn small<B: InklingOps>(be: &mut B, shapes: &[(usize, usize, DType)], ws: &[Vec<f32>], xs: &[Vec<f32>], r: usize) -> Vec<Vec<f32>> {
    let mut b = Bufs::default();
    let mut ops = Vec::new();
    for (j, &(rows, cols, dt)) in shapes.iter().enumerate() {
        let w = match dt {
            DType::BF16 => b.bytes(be, &ws[j].iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect::<Vec<u8>>()),
            _ => b.f32(be, &ws[j]),
        };
        let (x, y) = (b.f32(be, &xs[j][..r * cols]), b.zeros(be, r * rows));
        ops.push(InkDense { w, dtype: dt, rows, cols, x, y });
    }
    be.ink_linear_small(&ops, r).unwrap();
    let out = ops.iter().map(|o| get(be, o.y, r * o.rows)).collect();
    b.free(be);
    out
}

#[test]
fn ink_linear_small_matches_cpu() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(7);
    // sink, the two conv-tap projections, controller down/gain, an odd one,
    // and a seventh product to make two launches
    let shapes = [
        (24usize, 2304usize, DType::BF16),
        (32, 2304, DType::BF16),
        (32, 2304, DType::BF16),
        (64, 4608, DType::F32),
        (2304, 64, DType::F32),
        (7, 12, DType::F32),
        (5, 36, DType::BF16),
    ];
    let ws: Vec<Vec<f32>> = shapes.iter().map(|&(r, c, dt)| {
        let w = rng.normals(r * c, 0.05);
        // BF16 weights hold bf16 values exactly
        if dt == DType::BF16 { w.iter().map(|&v| decodrs_gpu::host::bf16_to_f32(f32_to_bf16(v))).collect() } else { w }
    }).collect();
    let rmax = *RS.iter().max().unwrap();
    let xs: Vec<Vec<f32>> = shapes.iter().map(|&(_, c, _)| rng.normals(rmax * c, 1.0)).collect();
    for &r in RS {
        let want = small(&mut cpu, &shapes, &ws, &xs, r);
        let got = small(&mut nv, &shapes, &ws, &xs, r);
        for (j, &(rows, cols, _)) in shapes.iter().enumerate() {
            // f32 accumulation: bound by the sum of |w x| of the output
            let bound = |i: usize| {
                let (t, o) = (i / rows, i % rows);
                let s: f32 = (0..cols).map(|c| (ws[j][o * cols + c] * xs[j][t * cols + c]).abs()).sum();
                2e-6 * s + 1e-30
            };
            assert_bound(&format!("linear_small {rows}x{cols} r={r}"), &got[j], &want[j], bound);
        }
        // the last row alone gives the same bits
        let t = r - 1;
        let xs1: Vec<Vec<f32>> = shapes.iter().enumerate().map(|(j, &(_, c, _))| xs[j][t * c..(t + 1) * c].to_vec()).collect();
        let one = small(&mut nv, &shapes, &ws, &xs1, 1);
        for (j, &(rows, _, _)) in shapes.iter().enumerate() {
            assert_eq!(bits(&one[j]), bits(&got[j][t * rows..(t + 1) * rows]), "linear_small product {j} row {t} alone");
        }
    }
}

/// One router call; returns (ids, weights).
fn route<B: InklingOps>(be: &mut B, x: &[f32], w: &[f32], bias: Option<&[f32]>, r: usize, cols: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
    let mut b = Bufs::default();
    let n_exp = w.len() / cols;
    let a = InkRouter {
        n_rows: r,
        x: b.f32(be, &x[..r * cols]),
        w: b.f32(be, w),
        bias: bias.map(|v| b.f32(be, v)),
        cols,
        n_exp,
        k,
        scale: 8.0,
        ids: b.u32(be, &vec![0; r * k]),
        wts: b.zeros(be, r * k),
    };
    be.ink_router(&a).unwrap();
    let out = (get_u32(be, a.ids, r * k), get(be, a.wts, r * k));
    b.free(be);
    out
}

#[test]
fn ink_router_matches_cpu() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let (cols, n_exp, k) = (2304usize, 128usize, 8usize);
    let mut rng = Rng(11);
    let mut w = rng.normals(n_exp * cols, 0.02);
    // experts 9 and 5 identical (a tie in every row: 5 must win)
    let w5 = w[5 * cols..6 * cols].to_vec();
    w[9 * cols..10 * cols].copy_from_slice(&w5);
    let mut bias = rng.normals(n_exp, 0.01);
    bias[9] = bias[5];
    let rmax = 257;
    let x = rng.normals(rmax * cols, 1.0);
    let cases: Vec<(Vec<f32>, Option<Vec<f32>>, &str)> = vec![
        (w.clone(), Some(bias.clone()), "biased"),
        (w.clone(), None, "unbiased"),
        // every probability equal (0.5): ids 0..7, weights 1
        (vec![0.0; n_exp * cols], Some(vec![0.0; n_exp]), "all tied"),
        // three distinct scores (bias classes), ties within each
        (vec![0.0; n_exp * cols], Some((0..n_exp).map(|e| [0.0, 0.25, 0.5][e % 3]).collect()), "3 distinct"),
    ];
    for (wc, bc, what) in &cases {
        for &r in RS {
            let (ci, cw) = route(&mut cpu, &x, wc, bc.as_deref(), r, cols, k);
            let (gi, gw) = route(&mut nv, &x, wc, bc.as_deref(), r, cols, k);
            let mut same = Vec::new();
            for t in 0..r {
                let (g, c) = (&gi[t * k..(t + 1) * k], &ci[t * k..(t + 1) * k]);
                if g == c {
                    same.push(t);
                    continue;
                }
                // allowed only between scores within the f32 accumulation error
                let score = |e: u32| {
                    let e = e as usize;
                    let d: f64 = (0..cols).map(|i| wc[e * cols + i] as f64 * x[t * cols + i] as f64).sum();
                    1.0 / (1.0 + (-d).exp()) + bc.as_ref().map_or(0.0, |b| b[e] as f64)
                };
                for j in 0..k {
                    let (sg, sc) = (score(g[j]), score(c[j]));
                    assert!((sg - sc).abs() < 1e-5, "router {what} r={r} row {t} slot {j}: {} ({sg}) vs {} ({sc})", g[j], c[j]);
                }
                println!("router {what} r={r} row {t}: a near tie decided differently");
            }
            assert!(same.len() + 2 >= r, "router {what} r={r}: too many near ties");
            let pick = |v: &[f32]| same.iter().flat_map(|&t| v[t * k..(t + 1) * k].to_vec()).collect::<Vec<f32>>();
            assert_rel(&format!("router {what} r={r}"), &pick(&gw), &pick(&cw), 2e-6);
            let t = r - 1;
            let (oi, ow) = route(&mut nv, &x[t * cols..], wc, bc.as_deref(), 1, cols, k);
            assert_eq!((oi, bits(&ow)), (gi[t * k..].to_vec(), bits(&gw[t * k..])), "router {what} row {t} alone");
        }
    }
    let (ids, _) = route(&mut nv, &x, &cases[2].0, cases[2].1.as_deref(), 3, cols, k);
    assert_eq!(&ids[..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
}
