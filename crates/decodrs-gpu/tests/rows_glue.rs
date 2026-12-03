//! Multi-sequence serving: the per-row ops around the multi-row mat-vec.
//!
//! * `rope_rows`, `argmax_rows`, `top_candidates_rows` against their
//!   definitions (the CPU backend runs the default, row-by-row bodies).
//! * The existing fused ops with R rows of unrelated sequences: every row
//!   must equal the same row evaluated alone, bit for bit, for every R a
//!   batched decode pass can have (docs/agentic-serving.md, "the
//!   correctness rule").
mod common;
use decodrs_gpu::host::{self, Rng};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, Buf, DType, NormKind};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const RS: &[usize] = &[2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 32];

#[test]
fn rope_rows_matches_cpu_and_single_rows() {
    let Some((mut cpu, mut nv)) = common::backends() else { return };
    let (n_head, hd, n_rot, n_pos) = (24usize, 256usize, 64usize, 3000usize);
    let pos_all = host::text_positions(0, n_pos);
    let table = host::mrope_table(&pos_all, n_pos, [11, 11, 10, 0], n_rot, 1.0e7);
    let mut rng = Rng(11);
    for n in [1usize, 2, 5, 16, 33] {
        let pos: Vec<u32> = (0..n).map(|_| (rng.next_u64() % n_pos as u64) as u32).collect();
        let x = rng.normals(n * n_head * hd, 1.0);
        let (c, g) = common::both(&mut cpu, &mut nv, |be| {
            let bt = be.alloc_f32(&table).unwrap();
            let bx = be.alloc_f32(&x).unwrap();
            be.rope_rows(bx.into(), bt.into(), &pos, n_head, hd, n_rot).unwrap();
            let y = be.download_f32(bx.into(), x.len()).unwrap();
            be.free(bt).unwrap();
            be.free(bx).unwrap();
            y
        });
        common::assert_close(&format!("rope_rows n={n}"), &g, &c, 1e-5, 1e-6);
        // every row equals a one-row `rope` at its position, bitwise
        let bt = nv.alloc_f32(&table).unwrap();
        for t in 0..n {
            let w = n_head * hd;
            let bx = nv.alloc_f32(&x[t * w..(t + 1) * w]).unwrap();
            nv.rope(bx.into(), bt.at_f32(pos[t] as usize * n_rot), 1, n_head, hd, n_rot).unwrap();
            assert_eq!(bits(&nv.download_f32(bx.into(), w).unwrap()), bits(&g[t * w..(t + 1) * w]), "row {t} of {n}");
            nv.free(bx).unwrap();
        }
        nv.free(bt).unwrap();
    }
}

#[test]
fn argmax_rows_matches_host() {
    let Some((mut cpu, mut nv)) = common::backends() else { return };
    let mut rng = Rng(21);
    for (n, n_rows) in [(248320usize, 16usize), (248320, 1), (8191, 5), (8193, 3), (100, 7), (1, 4)] {
        let mut x = rng.normals(n * n_rows, 2.5);
        // ties (the lowest index wins) and NaN (never wins)
        if n > 50 {
            for r in 0..n_rows {
                let hi = 40.0 + r as f32;
                x[r * n + (n - 1 - r)] = hi;
                x[r * n + n / 2 + r] = hi;
                x[r * n + 3] = f32::NAN;
            }
        }
        let want: Vec<u32> = (0..n_rows)
            .map(|r| {
                let v = &x[r * n..(r + 1) * n];
                let mut best = 0;
                for (i, f) in v.iter().enumerate() {
                    if *f > v[best] || v[best].is_nan() {
                        best = i;
                    }
                }
                best as u32
            })
            .collect();
        let (c, g) = common::both(&mut cpu, &mut nv, |be| {
            let bx = be.alloc_f32(&x).unwrap();
            let a = be.argmax_rows(bx.into(), n, n_rows).unwrap();
            let single: Vec<u32> = (0..n_rows).map(|r| be.argmax(bx.at_f32(r * n), n).unwrap()).collect();
            be.free(bx).unwrap();
            (a, single)
        });
        assert_eq!(g.0, want, "gpu rows, n={n} rows={n_rows}");
        assert_eq!(g.1, want, "gpu single, n={n}");
        if n <= 50 {
            assert_eq!(c.0, want, "cpu rows, n={n}");
        }
    }
}

#[test]
fn top_candidates_rows_hold_the_k_best_of_each_row() {
    let Some((_, mut nv)) = common::backends() else { return };
    let mut rng = Rng(31);
    for (n, n_rows, k) in [(248320usize, 16usize, 20usize), (248320, 3, 1), (248320, 8, 40), (5000, 6, 20), (64, 4, 20)] {
        // rows of different sharpness: a row's list must not depend on its neighbours
        let x: Vec<f32> = (0..n_rows).flat_map(|r| rng.normals(n, 0.5 + r as f32)).collect();
        let bx = nv.alloc_f32(&x).unwrap();
        let got = nv.top_candidates_rows(bx.into(), n, k, n_rows).unwrap();
        assert_eq!(got.len(), n_rows);
        for r in 0..n_rows {
            let row = &x[r * n..(r + 1) * n];
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| row[*b].partial_cmp(&row[*a]).unwrap().then(a.cmp(b)));
            for (i, v) in &got[r] {
                assert_eq!(row[*i as usize].to_bits(), v.to_bits(), "row {r}: value of candidate {i}");
            }
            let mut idx: Vec<u32> = got[r].iter().map(|c| c.0).collect();
            idx.sort_unstable();
            let len = idx.len();
            idx.dedup();
            assert_eq!(idx.len(), len, "row {r}: duplicate candidates");
            for &best in order.iter().take(k.min(n)) {
                assert!(idx.binary_search(&(best as u32)).is_ok(), "row {r} (n={n}, k={k}): candidate {best} missing");
            }
        }
        nv.free(bx).unwrap();
    }
}

/// Run `op(be, x, y, r)` (x: `[r, win]`, y: `[r, wout]`) on all `r` rows at
/// once and on each row alone, in the row regime (`set_rows_exact`): the
/// bits must agree at every row count. (Outside the row regime the folds
/// switch to their prefill kernels at 16 rows and the dense linear at 4,
/// and those round differently; `default_regime_boundaries` pins that.)
fn rows_equal_single(nv: &mut NvBackend, what: &str, win: usize, wout: usize, seed: u64, op: &mut dyn FnMut(&mut NvBackend, Buf, Buf, usize)) {
    let mut rng = Rng(seed);
    nv.set_rows_exact(true);
    for &r in RS {
        let x = rng.normals(r * win, 1.5);
        let bx = nv.alloc_f32(&x).unwrap();
        let by = nv.alloc(r * wout * 4).unwrap();
        op(nv, bx, by, r);
        let all = nv.download_f32(by.into(), r * wout).unwrap();
        let bx1 = nv.alloc(win * 4).unwrap();
        let by1 = nv.alloc(wout * 4).unwrap();
        for t in 0..r {
            nv.upload_f32(bx1.into(), &x[t * win..(t + 1) * win]).unwrap();
            // the row alone, outside the row regime: what single-sequence decode computes
            nv.set_rows_exact(false);
            op(nv, bx1, by1, 1);
            nv.set_rows_exact(true);
            let one = nv.download_f32(by1.into(), wout).unwrap();
            let (a, b) = (bits(&all[t * wout..(t + 1) * wout]), bits(&one));
            if a != b {
                let n = a.iter().zip(&b).filter(|(p, q)| p != q).count();
                panic!("{what}: row {t} of a {r}-row call differs from the row alone ({n} of {wout} values)");
            }
        }
        for b in [bx, by, bx1, by1] {
            nv.free(b).unwrap();
        }
    }
    nv.set_rows_exact(false);
}

/// Why the row regime exists: without it the fold and the dense linear
/// change arithmetic with the row count.
#[test]
fn default_regime_boundaries() {
    let Some((_, mut nv)) = common::backends() else { return };
    let mut rng = Rng(3);
    let w5 = nv.alloc_f32(&rng.normals(5120, 1.0)).unwrap();
    let x = rng.normals(16 * 5120, 1.5);
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(16 * 5120 * 4).unwrap();
    let differs = |nv: &mut NvBackend, r: usize| {
        nv.norm_hadamard(bx.into(), None, by.into(), r, 5120, Some(w5.into()), 1e-6, 1024, None).unwrap();
        let all = nv.download_f32(by.into(), 5120).unwrap();
        nv.norm_hadamard(bx.into(), None, by.into(), 1, 5120, Some(w5.into()), 1e-6, 1024, None).unwrap();
        bits(&all) != bits(&nv.download_f32(by.into(), 5120).unwrap())
    };
    assert!(!differs(&mut nv, 15), "norm_hadamard: 15 rows use the decode kernel");
    assert!(differs(&mut nv, 16), "norm_hadamard: 16 rows were expected to take the batch kernel (update the docs if this changed)");
    nv.set_rows_exact(true);
    assert!(!differs(&mut nv, 16), "norm_hadamard in the row regime");
}

#[test]
fn fused_ops_are_row_independent() {
    let Some((_, mut nv)) = common::backends() else { return };
    let mut rng = Rng(5);
    let w5 = nv.alloc_f32(&rng.normals(5120, 1.0)).unwrap();
    let sg = |nv: &mut NvBackend, rng: &mut Rng, n: usize| {
        let v: Vec<f32> = (0..n).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        nv.alloc_f32(&v).unwrap()
    };
    let s5 = sg(&mut nv, &mut rng, 5120);
    let s6 = sg(&mut nv, &mut rng, 6144);
    let s17 = sg(&mut nv, &mut rng, 17408);
    let hw = nv.alloc_f32(&rng.normals(256, 1.0)).unwrap();
    let sw = nv.alloc_f32(&rng.normals(128, 1.0)).unwrap();

    // layer norm + fold (the head path's first op too); y = [normed | folded]
    rows_equal_single(&mut nv, "norm_hadamard 5120", 5120, 5120, 1, &mut |nv, x, y, r| {
        nv.norm_hadamard(x.into(), None, y.into(), r, 5120, Some(w5.into()), 1e-6, 1024, Some(s5.into())).unwrap()
    });
    rows_equal_single(&mut nv, "norm_hadamard 5120 (+ normed copy)", 5120, 5120, 2, &mut |nv, x, y, r| {
        let t = nv.alloc(r * 5120 * 4).unwrap();
        nv.norm_hadamard(x.into(), Some(y.into()), t.into(), r, 5120, Some(w5.into()), 1e-6, 1024, Some(s5.into())).unwrap();
        nv.sync().unwrap();
        nv.free(t).unwrap();
    });
    // SwiGLU gate + fold: x = [up | gate] per row is not the op's layout, so use two buffers
    rows_equal_single(&mut nv, "gated_fold ffn 17408", 17408, 17408, 3, &mut |nv, x, y, r| {
        let g = nv.alloc(r * 17408 * 4).unwrap();
        nv.copy(x.into(), g.into(), r * 17408 * 4).unwrap();
        nv.gated_fold(g.into(), Some(x.into()), y.into(), r, 17408, 1024, Some(s17.into()), None, None).unwrap();
        nv.sync().unwrap();
        nv.free(g).unwrap();
    });
    rows_equal_single(&mut nv, "gated_fold gdn 6144 norm+regroup", 6144, 6144, 4, &mut |nv, x, y, r| {
        let g = nv.alloc(r * 6144 * 4).unwrap();
        nv.copy(x.into(), g.into(), r * 6144 * 4).unwrap();
        nv.gated_fold(g.into(), Some(x.into()), y.into(), r, 6144, 1024, Some(s6.into()), Some((sw.into(), 128, 1e-6)), Some((128, 16, 3))).unwrap();
        nv.sync().unwrap();
        nv.free(g).unwrap();
    });
    // attention glue: per-head q norm out of the joint q|gate projection, output gate, fold
    rows_equal_single(&mut nv, "norm q heads", 12288, 6144, 5, &mut |nv, x, y, r| nv.norm(NormKind::Rms, x.into(), 512, y.into(), r * 24, 256, Some(hw.into()), 1e-6).unwrap());
    rows_equal_single(&mut nv, "sigmoid_mul", 12288, 6144, 6, &mut |nv, x, y, r| {
        nv.norm(NormKind::Rms, x.into(), 512, y.into(), r * 24, 256, Some(hw.into()), 1e-6).unwrap();
        nv.sigmoid_mul(x.at_f32(256), 512, y.into(), y.into(), r * 24, 256).unwrap()
    });
    rows_equal_single(&mut nv, "hadamard 6144", 6144, 6144, 7, &mut |nv, x, y, r| nv.hadamard(x.into(), y.into(), r, 6144, 1024, Some(s6.into()), false).unwrap());
    // the gated-delta-net gates: dense BF16 projection (alpha ++ beta rows)
    let dense: Vec<u8> = (0..96 * 5120).flat_map(|_| host::f32_to_bf16(rng.normal() * 0.02).to_le_bytes()).collect();
    let wd = nv.alloc(dense.len()).unwrap();
    nv.upload(wd.into(), &dense).unwrap();
    rows_equal_single(&mut nv, "linear_dense bf16 96x5120", 5120, 96, 8, &mut |nv, x, y, r| nv.linear_dense(wd.into(), DType::BF16, 96, 5120, x.into(), y.into(), r).unwrap());
    rows_equal_single(&mut nv, "linear_dense bf16 48x5120", 5120, 48, 9, &mut |nv, x, y, r| nv.linear_dense(wd.into(), DType::BF16, 48, 5120, x.into(), y.into(), r).unwrap());
}

/// The output head of a batched pass: final norm + fold, the exact
/// multi-row LM head, arg-max per row.
#[test]
fn head_path_is_row_independent() {
    let Some((_, mut nv)) = common::backends() else { return };
    let mut rng = Rng(9);
    let (vocab, d) = (30000usize, 5120usize);
    let wq = decodrs_gpu::ptq::random_matrix_fast(&mut rng, vocab, d);
    let w = nv.load_ptq1_0(&wq, vocab, d).unwrap();
    let nw = nv.alloc_f32(&rng.normals(d, 1.0)).unwrap();
    let sv: Vec<f32> = (0..d).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    let s = nv.alloc_f32(&sv).unwrap();
    let head = |nv: &mut NvBackend, x: &[f32], r: usize| -> (Vec<f32>, Vec<u32>) {
        let bx = nv.alloc_f32(x).unwrap();
        let xh = nv.alloc(r * d * 4).unwrap();
        let lg = nv.alloc(r * vocab * 4).unwrap();
        nv.set_rows_exact(r > 1);
        nv.norm_hadamard(bx.into(), None, xh.into(), r, d, Some(nw.into()), 1e-6, 1024, Some(s.into())).unwrap();
        nv.linear_ptq1_0(&w, xh.into(), lg.into(), r).unwrap();
        nv.set_rows_exact(false);
        let am = nv.argmax_rows(lg.into(), vocab, r).unwrap();
        let l = nv.download_f32(lg.into(), r * vocab).unwrap();
        for b in [bx, xh, lg] {
            nv.free(b).unwrap();
        }
        (l, am)
    };
    for r in [2usize, 5, 8, 16, 19] {
        let x = rng.normals(r * d, 1.0);
        let (all, am) = head(&mut nv, &x, r);
        for t in 0..r {
            let (one, am1) = head(&mut nv, &x[t * d..(t + 1) * d], 1);
            assert_eq!(bits(&all[t * vocab..(t + 1) * vocab]), bits(&one), "logits of row {t} of {r}");
            assert_eq!(am[t], am1[0], "arg-max of row {t} of {r}");
        }
    }
}
