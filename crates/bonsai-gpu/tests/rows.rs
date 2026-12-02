//! Multi-sequence serving: the exact multi-row mat-vec (`ptq_rows*` +
//! `ptq_reduce_n`, `Backend::linear_ptq1_0_rows`).
//!
//! The rule under test (docs/agentic-serving.md, "the correctness rule"): a
//! row's result must not depend on what else is in the pass. So every row of
//! an R-row call must equal a one-row launch **bit for bit**, for R = 1..16
//! and beyond, every geometry, both layouts, split outputs and the fused
//! residual add; and the whole thing must agree with the CPU oracle.
mod common;
use bonsai_gpu::cpu::CpuBackend;
use bonsai_gpu::host::Rng;
use bonsai_gpu::nv::linear::MatvecTune;
use bonsai_gpu::nv::{NvBackend, NvOptions, PtqLayout};
use bonsai_gpu::{ptq, Backend};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `y = [res +] W x` for `n` rows through `linear_ptq1_0_rows`; returns the
/// segments concatenated (`[segment][row][..]`).
fn run(be: &mut dyn Backend, wq: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, segs: &[usize], res: Option<&[f32]>) -> Vec<f32> {
    let w = be.load_ptq1_0(wq, rows, cols).unwrap();
    let bx = be.alloc_f32(x).unwrap();
    let bys: Vec<_> = segs.iter().map(|r| be.alloc(n * r * 4).unwrap()).collect();
    let outs: Vec<_> = segs.iter().zip(&bys).map(|(r, b)| (*r, (*b).into())).collect();
    if let Some(r) = res {
        be.upload_f32(bys[0].into(), r).unwrap();
    }
    be.linear_ptq1_0_rows(&w, bx.into(), &outs, n, res.map(|_| bys[0].into())).unwrap();
    let mut y = Vec::new();
    for (r, b) in segs.iter().zip(&bys) {
        y.extend(be.download_f32((*b).into(), n * r).unwrap());
    }
    be.free(w.buf).unwrap();
    be.free(bx).unwrap();
    for b in bys {
        be.free(b).unwrap();
    }
    y
}

/// `n` rows in one call vs the same rows one launch each (the one-column
/// kernel), bitwise.
fn check_w(nv: &mut NvBackend, what: &str, wq: &[u8], rows: usize, cols: usize, n: usize, segs: &[usize], with_res: bool, rng: &mut Rng) {
    let x = rng.normals(n * cols, 2.0);
    let res = with_res.then(|| rng.normals(n * rows, 1.0));
    let all = run(nv, wq, rows, cols, &x, n, segs, res.as_deref());
    let mut one = vec![0f32; all.len()];
    for t in 0..n {
        let y = run(nv, wq, rows, cols, &x[t * cols..(t + 1) * cols], 1, segs, res.as_ref().map(|r| &r[t * rows..(t + 1) * rows]));
        let (mut at, mut at_all) = (0, 0);
        for r in segs {
            one[at_all + t * r..at_all + (t + 1) * r].copy_from_slice(&y[at..at + r]);
            at += r;
            at_all += n * r;
        }
    }
    let (a, b) = (bits(&all), bits(&one));
    if a != b {
        let i = a.iter().zip(&b).position(|(p, q)| p != q).unwrap();
        panic!("{what}, {n} rows: differs from one-row launches at {i}: {} vs {} ({} of {} differ)", all[i], one[i], a.iter().zip(&b).filter(|(p, q)| p != q).count(), a.len());
    }
}

fn check(nv: &mut NvBackend, what: &str, rows: usize, cols: usize, n: usize, segs: &[usize], with_res: bool, seed: u64) {
    let mut rng = Rng(seed);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    check_w(nv, what, &wq, rows, cols, n, segs, with_res, &mut rng);
}

#[test]
fn rows_equal_single_launches_bitwise_small_shapes() {
    for layout in [PtqLayout::BlockMajor, PtqLayout::RowMajor] {
        let o = NvOptions { ptq_layout: layout, ..NvOptions::default() };
        let Ok(mut nv) = NvBackend::with_options(o) else { return };
        for (i, (rows, cols)) in [(1usize, 128usize), (3, 128), (48, 256), (700, 384), (513, 1280), (2049, 640), (5000, 256)].iter().enumerate() {
            for n in 1..=17 {
                check(&mut nv, &format!("{layout:?} {rows}x{cols}"), *rows, *cols, n, &[*rows], n % 2 == 0, 900 + (i * 20 + n) as u64);
            }
        }
        for n in [3usize, 5, 8, 11, 16, 33] {
            check(&mut nv, "split 3", 1000, 512, n, &[600, 100, 300], false, 31 + n as u64);
            check(&mut nv, "split 2", 1024, 640, n, &[1000, 24], false, 32 + n as u64);
        }
    }
}

/// Every byte value in every table position, including the 13 non-canonical
/// ones (243..255): the closed-form trit split must match the table kernels'
/// multiply chain.
#[test]
fn rows_every_byte_value_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    let (rows, cols) = (26 * 256usize, 256usize);
    let mut rng = Rng(4242);
    let mut wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    for r in 0..rows {
        for k in 0..cols / 128 {
            let blk = &mut wq[(r * (cols / 128) + k) * 28..][..28];
            // row r exercises byte value r % 256 at position r / 256 (others random bytes)
            for (m, b) in blk[..26].iter_mut().enumerate() {
                *b = if m == r / 256 { (r % 256) as u8 } else { (rng.next_u64() & 255) as u8 };
            }
        }
    }
    for n in [3usize, 4, 7, 12, 16] {
        check_w(&mut nv, "all byte values", &wq, rows, cols, n, &[rows], false, &mut rng);
    }
}

#[test]
fn rows_geometry_sweep_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    let (rows, cols) = (3000usize, 1536usize);
    for kc in [1u32, 5, 12] {
        // kc belongs to the one-column plan; the multi-row kernel follows it
        nv.set_matvec_tune(MatvecTune { threads: 256, nj: 4, kc, skip: 0 });
        for threads in [64u32, 256, 512, 1024] {
            for nj in [1u32, 2, 3, 5, 12] {
                nv.set_rows_tune(MatvecTune { threads, nj, kc: 0, skip: 0 });
                for n in [3usize, 6, 9, 16] {
                    check(&mut nv, &format!("T={threads} nj={nj} kc={kc}"), rows, cols, n, &[rows], false, 7);
                }
            }
        }
    }
}

#[test]
fn rows_model_shapes_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    // every ternary matrix shape of the model (the LM head as a slice of its rows)
    let shapes: &[(&str, usize, usize, &[usize], bool)] = &[
        ("ffn gate+up", 34816, 5120, &[17408, 17408], false),
        ("ffn_down", 5120, 17408, &[5120], true),
        ("gdn qkv+gate", 16384, 5120, &[10240, 6144], false),
        ("ssm_out", 5120, 6144, &[5120], true),
        ("attn q+k+v", 14336, 5120, &[12288, 1024, 1024], false),
        ("lm head slice", 40000, 5120, &[40000], false),
    ];
    for (i, (name, rows, cols, segs, res)) in shapes.iter().enumerate() {
        let mut rng = Rng(i as u64 + 1);
        let wq = ptq::random_matrix_fast(&mut rng, *rows, *cols);
        for n in [3usize, 4, 5, 8, 9, 12, 13, 16] {
            check_w(&mut nv, name, &wq, *rows, *cols, n, segs, *res, &mut rng);
        }
    }
}

/// Against the CPU oracle (the default, row-by-row definition of the op), on
/// odd sizes and real shapes, R = 1..16.
#[test]
fn rows_match_cpu() {
    let Some((mut cpu, mut nv)) = common::backends() else { return };
    let shapes: &[(usize, usize, &[usize], bool)] = &[
        (513, 1280, &[513], true),
        (1000, 512, &[600, 100, 300], false),
        (5120, 6144, &[5120], true),
        (16384, 5120, &[10240, 6144], false),
        (5120, 17408, &[5120], true),
    ];
    for (i, (rows, cols, segs, res)) in shapes.iter().enumerate() {
        let mut rng = Rng(70 + i as u64);
        let wq = ptq::random_matrix(&mut rng, *rows, *cols, 0.35);
        let ns: &[usize] = if rows * cols > 4_000_000 { &[3, 7, 16] } else { &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] };
        for &n in ns {
            let x = rng.normals(n * cols, 2.0);
            let r = res.then(|| rng.normals(n * rows, 1.0));
            let c = run(&mut cpu as &mut CpuBackend, &wq, *rows, *cols, &x, n, segs, r.as_deref());
            let g = run(&mut nv, &wq, *rows, *cols, &x, n, segs, r.as_deref());
            let scale = common::rms(&c);
            common::assert_close(&format!("{rows}x{cols} n={n}"), &g, &c, 2e-5, 2e-5 * scale);
        }
    }
}

/// `linear_ptq1_0_rows` stays exact above the batch threshold, where
/// `linear_ptq1_0` switches to fixed point; and the plain op below the
/// threshold takes the multi-row kernel with unchanged results.
#[test]
fn rows_regime_is_a_property_of_the_row() {
    let Some((_, mut nv)) = common::backends() else { return };
    assert!(nv.options().mma_min_tokens <= 6 && nv.options().rows_min_tokens <= 3);
    check(&mut nv, "6 rows, above the tensor-core threshold", 2049, 640, 6, &[2049], false, 5);
    // n_tok = 3 through the ordinary op: multi-row kernel, same bits as single launches
    let (rows, cols) = (1024usize, 512usize);
    let mut rng = Rng(77);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    let x = rng.normals(3 * cols, 2.0);
    let w = nv.load_ptq1_0(&wq, rows, cols).unwrap();
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(3 * rows * 4).unwrap();
    nv.linear_ptq1_0(&w, bx.into(), by.into(), 3).unwrap();
    let three = nv.download_f32(by.into(), 3 * rows).unwrap();
    for t in 0..3 {
        nv.linear_ptq1_0(&w, bx.at_f32(t * cols), by.into(), 1).unwrap();
        assert_eq!(bits(&three[t * rows..(t + 1) * rows]), bits(&nv.download_f32(by.into(), rows).unwrap()), "row {t}");
    }
}
