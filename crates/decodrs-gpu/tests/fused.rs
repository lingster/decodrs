//! Fused ops: the NVIDIA single-launch kernels against the definition, i.e.
//! the CPU backend running the trait's default bodies (sequences of
//! primitive ops).
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::ptq;
use common::*;

fn signs(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect()
}

#[test]
fn norm_hadamard_matches_definition() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(71);
    // (n_tok, width, block): the model's layer norm; other widths; a block of
    // one warp; fewer threads than a warp of work; 17408 is too wide for the
    // fused kernel's 8 loads per thread and takes the two-launch path
    for (n_tok, width, block) in
        [(1usize, 5120usize, 1024usize), (5, 5120, 1024), (2, 6144, 1024), (3, 128, 64), (2, 64, 64), (2, 384, 64), (3, 2048, 256), (2, 8, 4), (1, 17408, 1024), (2, 8192, 1024)]
    {
        let x = rng.normals(n_tok * width, 3.0);
        let w = rng.normals(width, 1.0);
        let s = signs(&mut rng, width);
        for (with_norm_out, with_w, with_s) in [(true, true, true), (false, true, true), (true, false, false), (false, false, true)] {
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let bx = be.alloc_f32(&x).unwrap();
                let bw = be.alloc_f32(&w).unwrap();
                let bs = be.alloc_f32(&s).unwrap();
                let yn = be.alloc(n_tok * width * 4 + 8).unwrap();
                let y = be.alloc(n_tok * width * 4 + 8).unwrap();
                be.norm_hadamard(bx.into(), with_norm_out.then_some(yn.at(4)), y.at(4), n_tok, width, with_w.then_some(bw.into()), 1e-6, block, with_s.then_some(bs.into())).unwrap();
                let r = (be.download_f32(yn.into(), n_tok * width + 2).unwrap(), be.download_f32(y.into(), n_tok * width + 2).unwrap(), be.download_f32(bx.into(), n_tok * width).unwrap());
                for b in [bx, bw, bs, yn, y] {
                    be.free(b).unwrap();
                }
                r
            });
            let what = format!("norm_hadamard n_tok={n_tok} width={width} block={block} yn={with_norm_out} w={with_w} s={with_s}");
            // as norm (1e-5 relative) and hadamard (1e-5 of the block rms) individually
            assert_close(&format!("{what} (norm)"), &g.0, &c.0, 1e-5, 1e-7);
            assert_close(&what, &g.1, &c.1, 2e-5, 2e-5 * rms(&c.1));
            assert_eq!(g.2, x, "{what}: input modified");
            if !with_norm_out {
                assert!(g.0.iter().all(|v| *v == 0.0), "{what}: wrote the absent norm output");
            }
            assert!(g.1[0] == 0.0 && g.1[n_tok * width + 1] == 0.0 && g.0[0] == 0.0 && g.0[n_tok * width + 1] == 0.0, "{what}: wrote outside the output");
        }
    }
}

#[test]
fn gated_fold_matches_definition() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(72);
    // (n_tok, width, block, gate, head norm dim, regroup (hd, nk, rep))
    #[allow(clippy::type_complexity)]
    let cases: &[(usize, usize, usize, bool, Option<usize>, Option<(usize, usize, usize)>)] = &[
        (1, 17408, 1024, true, None, None),                    // FFN: silu(gate) * up, fold
        (3, 17408, 1024, true, None, None),
        (1, 6144, 1024, true, Some(128), Some((128, 16, 3))),  // gdn tail: head norm, gate, regroup, fold
        (5, 6144, 1024, true, Some(128), Some((128, 16, 3))),
        (2, 256, 64, true, Some(64), Some((64, 2, 2))),        // one head per block, one warp per half
        (2, 512, 256, true, Some(32), Some((32, 4, 4))),       // 8 heads per block, one warp per head
        (2, 6144, 1024, false, None, Some((128, 16, 3))),      // regroup + fold only
        (2, 6144, 1024, false, Some(128), None),               // head norm + fold only
        (2, 192, 64, true, Some(48), Some((48, 2, 2))),        // head dim not a multiple of 32: norm falls back
        (2, 96, 32, true, Some(32), None),                     // block too small for the fused norm
        (3, 8, 4, true, None, None),                           // tiny block
        (2, 1024, 1024, false, None, None),                    // plain fold
    ];
    for &(n_tok, width, block, with_gate, head, regroup) in cases {
        let n = n_tok * width;
        let x = rng.normals(n, 2.0);
        let gate = rng.normals(n, 2.0);
        let s = signs(&mut rng, width);
        let nw = rng.normals(head.unwrap_or(1), 1.0);
        for in_place in [false, true] {
            if in_place && regroup.is_some() {
                continue;
            }
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let bx = be.alloc_f32(&x).unwrap();
                let bg = be.alloc_f32(&gate).unwrap();
                let bs = be.alloc_f32(&s).unwrap();
                let bw = be.alloc_f32(&nw).unwrap();
                let by = be.alloc(n * 4 + 8).unwrap();
                let y = if in_place { bx.into() } else { by.at(4) };
                be.gated_fold(bx.into(), with_gate.then_some(bg.into()), y, n_tok, width, block, Some(bs.into()), head.map(|hd| (bw.into(), hd, 1e-6)), regroup).unwrap();
                let r = (be.download_f32(y, n).unwrap(), be.download_f32(by.into(), n + 2).unwrap(), be.download_f32(bg.into(), n).unwrap());
                for b in [bx, bg, bs, bw, by] {
                    be.free(b).unwrap();
                }
                r
            });
            let what = format!("gated_fold n_tok={n_tok} width={width} block={block} gate={with_gate} head={head:?} regroup={regroup:?} in_place={in_place}");
            // norm 1e-5, silu (ex2.approx) 1e-5, fold 1e-5 of the block rms
            assert_close(&what, &g.0, &c.0, 4e-5, 4e-5 * rms(&c.0));
            assert_eq!(g.2, gate, "{what}: gate modified");
            assert!(g.1[0] == 0.0 && g.1[n + 1] == 0.0, "{what}: wrote outside the output");
        }
    }
}

#[test]
fn linear_add_matches_definition() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(73);
    for (rows, cols) in [(5120usize, 6144usize), (700, 640), (33, 128)] {
        let wb = ptq::random_matrix(&mut rng, rows, cols, 0.3);
        // 1..3 tokens: exact mat-vec with the add fused into the reduce;
        // 4 and 40: tensor-core kernel + add
        for n_tok in [1usize, 3, 4, 40] {
            let x = rng.normals(n_tok * cols, 2.0);
            let res = rng.normals(n_tok * rows, 5.0);
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let w = be.load_ptq1_0(&wb, rows, cols).unwrap();
                let bx = be.alloc_f32(&x).unwrap();
                let br = be.alloc_f32(&res).unwrap();
                let by = be.alloc(n_tok * rows * 4 + 8).unwrap();
                let plain = be.alloc(n_tok * rows * 4).unwrap();
                be.linear_ptq1_0(&w, bx.into(), plain.into(), n_tok).unwrap();
                be.linear_ptq1_0_add(&w, bx.into(), br.into(), by.at(4), n_tok).unwrap();
                let out = be.download_f32(by.into(), n_tok * rows + 2).unwrap();
                // in place: y == res
                be.linear_ptq1_0_add(&w, bx.into(), br.into(), br.into(), n_tok).unwrap();
                let r = (out, be.download_f32(br.into(), n_tok * rows).unwrap(), be.download_f32(plain.into(), n_tok * rows).unwrap());
                for b in [w.buf, bx, br, by, plain] {
                    be.free(b).unwrap();
                }
                r
            });
            let what = format!("linear_add {rows}x{cols} n_tok={n_tok}");
            // on one backend the fused result is exactly res + (W x)
            let want: Vec<f32> = g.2.iter().zip(&res).map(|(p, r)| r + p).collect();
            assert_eq!(&g.0[1..=n_tok * rows], &want[..], "{what}: fused add differs from linear then add");
            assert_eq!(g.1, want, "{what}: in place");
            assert!(g.0[0] == 0.0 && g.0[n_tok * rows + 1] == 0.0, "{what}: wrote outside the output");
            // and against the oracle with the linear's own tolerance (f16 activations in batches)
            let tol = if n_tok < 4 { 2e-5 } else { 2e-3 };
            assert_close(&what, &g.0, &c.0, 0.0, tol * rms(&c.2));
        }
    }
}

/// The batch kernels of both folds (16 tokens and up, block 1024, 16-byte
/// aligned views): the transform runs in registers, one warp per block.
/// Same tolerances as the one-token kernels above.
#[test]
fn batch_folds_match_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(77);
    // ---- norm_hadamard_b
    for (n_tok, width) in [(16usize, 5120usize), (40, 1024), (17, 8192), (33, 6144)] {
        let x = rng.normals(n_tok * width, 3.0);
        let w = rng.normals(width, 1.0);
        let s = signs(&mut rng, width);
        for (with_norm_out, with_w, with_s) in [(true, true, true), (false, true, true), (true, false, false), (false, false, true)] {
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let bx = be.alloc_f32(&x).unwrap();
                let bw = be.alloc_f32(&w).unwrap();
                let bs = be.alloc_f32(&s).unwrap();
                let yn = be.alloc(n_tok * width * 4 + 32).unwrap();
                let y = be.alloc(n_tok * width * 4 + 32).unwrap();
                be.norm_hadamard(bx.into(), with_norm_out.then_some(yn.at(16)), y.at(16), n_tok, width, with_w.then_some(bw.into()), 1e-6, 1024, with_s.then_some(bs.into())).unwrap();
                let r = (be.download_f32(yn.into(), n_tok * width + 8).unwrap(), be.download_f32(y.into(), n_tok * width + 8).unwrap(), be.download_f32(bx.into(), n_tok * width).unwrap());
                for b in [bx, bw, bs, yn, y] {
                    be.free(b).unwrap();
                }
                r
            });
            let what = format!("norm_hadamard_b n_tok={n_tok} width={width} yn={with_norm_out} w={with_w} s={with_s}");
            assert_close(&format!("{what} (norm)"), &g.0, &c.0, 1e-5, 1e-7);
            assert_close(&what, &g.1, &c.1, 2e-5, 2e-5 * rms(&c.1));
            assert_eq!(g.2, x, "{what}: input modified");
            let n = n_tok * width;
            assert!(g.1[..4].iter().chain(&g.1[n + 4..]).all(|v| *v == 0.0), "{what}: wrote outside y");
            if !with_norm_out {
                assert!(g.0.iter().all(|v| *v == 0.0), "{what}: wrote yn");
            }
        }
    }
    // ---- gated_fold_b: (n_tok, width, gate, head norm dim, regroup)
    #[allow(clippy::type_complexity)]
    // (the batch kernel is used with a head norm only; the other cases run
    // the one-token kernel on a batch)
    let cases: &[(usize, usize, bool, Option<usize>, Option<(usize, usize, usize)>)] = &[
        (16, 17408, true, None, None),
        (19, 6144, true, Some(128), Some((128, 16, 3))),
        (16, 6144, false, None, Some((128, 16, 3))),
        (16, 6144, false, Some(128), None),
        (20, 2048, true, Some(32), Some((32, 16, 4))),
        (16, 2048, true, Some(1024), None),
        (17, 3072, false, Some(256), Some((256, 4, 3))),
        (33, 1024, false, None, None),
    ];
    for &(n_tok, width, with_gate, head, regroup) in cases {
        let n = n_tok * width;
        let x = rng.normals(n, 2.0);
        let gate = rng.normals(n, 2.0);
        let s = signs(&mut rng, width);
        let nw = rng.normals(head.unwrap_or(1), 1.0);
        for in_place in [false, true] {
            if in_place && regroup.is_some() {
                continue;
            }
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let bx = be.alloc_f32(&x).unwrap();
                let bg = be.alloc_f32(&gate).unwrap();
                let bs = be.alloc_f32(&s).unwrap();
                let bw = be.alloc_f32(&nw).unwrap();
                let by = be.alloc(n * 4 + 32).unwrap();
                let y = if in_place { bx.into() } else { by.at(16) };
                be.gated_fold(bx.into(), with_gate.then_some(bg.into()), y, n_tok, width, 1024, Some(bs.into()), head.map(|hd| (bw.into(), hd, 1e-6)), regroup).unwrap();
                let r = (be.download_f32(y, n).unwrap(), be.download_f32(by.into(), n + 8).unwrap(), be.download_f32(bg.into(), n).unwrap());
                for b in [bx, bg, bs, bw, by] {
                    be.free(b).unwrap();
                }
                r
            });
            let what = format!("gated_fold_b n_tok={n_tok} width={width} gate={with_gate} head={head:?} regroup={regroup:?} in_place={in_place}");
            assert_close(&what, &g.0, &c.0, 4e-5, 4e-5 * rms(&c.0));
            assert_eq!(g.2, gate, "{what}: gate modified");
            if !in_place {
                assert!(g.1[..4].iter().chain(&g.1[n + 4..]).all(|v| *v == 0.0), "{what}: wrote outside y");
            }
        }
    }
}
