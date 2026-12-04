//! Multi-sequence serving: the fixed-point regime and its small-row kernel
//! (`ptq_fx_*`, `NvOptions::fixed_point`, `NvOptions::fx_max_rows`).
//!
//! What must hold for a fixed-point decode regime to be legal
//! (docs/agentic-serving.md, "the correctness rule"): a row's result does
//! not depend on what else is in the pass, nor on which kernel serves it.
//! So, bit for bit:
//!
//! * the batch kernel `ptq_s4_p4` equals the host definition
//!   (`nv::fx::reference`) at every row count, one row included;
//! * the small-row kernel equals `ptq_s4_p4` for R = 1..16 on every real
//!   shape, with split outputs and the fused residual add, at every CTA size;
//! * row `t` of an R-row call equals a one-row call.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::batch::FxTune;
use decodrs_gpu::nv::{fx, NvBackend, NvOptions, PtqLayout};
use decodrs_gpu::{ptq, Backend};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `y = [res +] W x` for `n` rows in the fixed-point regime; `[n][rows]`
/// whatever the segments (which split the matrix rows).
fn run(nv: &mut NvBackend, wq: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, segs: &[usize], res: Option<&[f32]>) -> Vec<f32> {
    let w = nv.load_ptq1_0(wq, rows, cols).unwrap();
    let bx = nv.alloc_f32(x).unwrap();
    let bys: Vec<_> = segs.iter().map(|r| nv.alloc(n * r * 4).unwrap()).collect();
    let outs: Vec<_> = segs.iter().zip(&bys).map(|(r, b)| (*r, (*b).into())).collect();
    nv.set_fixed_point(true);
    match res {
        Some(r) => {
            nv.upload_f32(bys[0].into(), r).unwrap();
            nv.linear_ptq1_0_add(&w, bx.into(), bys[0].into(), bys[0].into(), n).unwrap();
        }
        None => nv.linear_ptq1_0_split(&w, bx.into(), &outs, n).unwrap(),
    }
    nv.set_fixed_point(false);
    let mut y = vec![0f32; n * rows];
    let mut r0 = 0;
    for (r, b) in segs.iter().zip(&bys) {
        let part = nv.download_f32((*b).into(), n * r).unwrap();
        for t in 0..n {
            y[t * rows + r0..t * rows + r0 + r].copy_from_slice(&part[t * r..(t + 1) * r]);
        }
        r0 += r;
    }
    nv.free(w.buf).unwrap();
    nv.free(bx).unwrap();
    for b in bys {
        nv.free(b).unwrap();
    }
    y
}

fn same(what: &str, got: &[f32], want: &[f32]) {
    let (a, b) = (bits(got), bits(want));
    if a != b {
        let i = a.iter().zip(&b).position(|(p, q)| p != q).unwrap();
        panic!("{what}: differs at {i}: {} vs {} ({} of {} differ)", got[i], want[i], a.iter().zip(&b).filter(|(p, q)| p != q).count(), a.len());
    }
}

/// Activations with the awkward cases in them: an all-zero block, a block
/// with one huge value, values beyond the clamp, exact ties.
fn activations(rng: &mut Rng, n: usize, cols: usize) -> Vec<f32> {
    let mut x = rng.normals(n * cols, 2.0);
    if cols >= 256 && n >= 1 {
        for v in &mut x[..128] {
            *v = 0.0;
        }
        x[130] = 3.0e4;
        x[131] = -7.0e4;
        x[140] = f32::INFINITY;
    }
    for t in 0..n {
        x[t * cols + cols - 1] = 0.5 * x[t * cols + cols - 2];
    }
    x
}

/// The batch kernel against the host definition, and the small-row kernel
/// against both, on small and odd shapes (rows % 4 != 0 and the row-major
/// layout fall back to the batch kernel), every R.
#[test]
fn fixed_point_matches_the_host_definition_bitwise() {
    for layout in [PtqLayout::BlockMajor, PtqLayout::RowMajor] {
        let o = NvOptions { ptq_layout: layout, ..NvOptions::default() };
        let Some(mut nv) = NvBackend::try_with_options(o) else { return };
        for (i, (rows, cols)) in [(1usize, 128usize), (3, 128), (16, 256), (48, 256), (700, 384), (516, 1280), (2049, 640), (5000, 256)].iter().enumerate() {
            let mut rng = Rng(600 + i as u64);
            let wq = ptq::random_matrix(&mut rng, *rows, *cols, 0.35);
            for n in (1..=17).chain([40, 67]) {
                let x = activations(&mut rng, n, *cols);
                let res = (n % 2 == 0).then(|| rng.normals(n * rows, 1.0));
                let want = fx::reference(&wq, *rows, *cols, &x, n, res.as_deref());
                let what = format!("{layout:?} {rows}x{cols} n={n}");
                nv.options_mut().fx_max_rows = 0;
                same(&format!("{what} ptq_s4 vs host"), &run(&mut nv, &wq, *rows, *cols, &x, n, &[*rows], res.as_deref()), &want);
                nv.options_mut().fx_max_rows = 16;
                same(&format!("{what} ptq_fx vs host"), &run(&mut nv, &wq, *rows, *cols, &x, n, &[*rows], res.as_deref()), &want);
            }
        }
    }
}

/// Every byte value in every data byte position (the 13 non-canonical ones
/// included) through the small-row kernel.
#[test]
fn fx_every_byte_value_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    let (rows, cols) = (26 * 256usize, 256usize);
    let mut rng = Rng(4242);
    let mut wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    for r in 0..rows {
        for k in 0..cols / 128 {
            let blk = &mut wq[(r * (cols / 128) + k) * 28..][..28];
            for (m, b) in blk[..26].iter_mut().enumerate() {
                *b = if m == r / 256 { (r % 256) as u8 } else { (rng.next_u64() & 255) as u8 };
            }
        }
    }
    nv.options_mut().fx_max_rows = 16;
    for n in [1usize, 2, 7, 16] {
        let x = activations(&mut rng, n, cols);
        same(&format!("all byte values n={n}"), &run(&mut nv, &wq, rows, cols, &x, n, &[rows], None), &fx::reference(&wq, rows, cols, &x, n, None));
    }
}

/// Every CTA size of the small-row kernel gives the same bits.
#[test]
fn fx_geometry_sweep_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    let (rows, cols) = (3000usize, 1536usize);
    let mut rng = Rng(7);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    nv.options_mut().fx_max_rows = 16;
    for n in [1usize, 3, 8, 9, 16] {
        let x = activations(&mut rng, n, cols);
        let want = fx::reference(&wq, rows, cols, &x, n, None);
        for (warps, ksplit, chunk) in [(1usize, 1usize, 0usize), (2, 1, 3), (3, 0, 0), (5, 6, 0), (5, 6, 7), (8, 4, 1), (11, 2, 5), (16, 2, 0), (1, 32, 0), (1, 12, 4), (24, 1, 0), (32, 1, 0)] {
            nv.set_fx_tune(FxTune { warps, ksplit, chunk, ..Default::default() });
            same(&format!("tiles/CTA={warps} ks={ksplit} chunk={chunk} n={n}"), &run(&mut nv, &wq, rows, cols, &x, n, &[rows], None), &want);
        }
    }
    nv.set_fx_tune(FxTune::default());
}

/// Every ternary matrix shape of the model, R = 1..16: the small-row kernel
/// equals the batch kernel bit for bit (split outputs, fused residual add),
/// and row t of the call equals a one-row call.
#[test]
fn fx_model_shapes_equal_the_batch_kernel_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    let shapes: &[(&str, usize, usize, &[usize], bool)] = &[
        ("ffn gate+up", 34816, 5120, &[17408, 17408], false),
        ("ffn_down", 5120, 17408, &[5120], true),
        ("gdn qkv+gate", 16384, 5120, &[10240, 6144], false),
        ("ssm_out", 5120, 6144, &[5120], true),
        ("attn q+k+v", 14336, 5120, &[12288, 1024, 1024], false),
        ("lm head", 248320, 5120, &[248320], false),
    ];
    for (i, (name, rows, cols, segs, res)) in shapes.iter().enumerate() {
        let mut rng = Rng(i as u64 + 1);
        let wq = ptq::random_matrix_fast(&mut rng, *rows, *cols);
        let ns: Vec<usize> = if *rows > 100000 { vec![1, 2, 8, 9, 16] } else { (1..=16).collect() };
        for &n in &ns {
            let x = activations(&mut rng, n, *cols);
            let r = res.then(|| rng.normals(n * rows, 1.0));
            nv.options_mut().fx_max_rows = 0;
            let old = run(&mut nv, &wq, *rows, *cols, &x, n, segs, r.as_deref());
            nv.options_mut().fx_max_rows = 16;
            let new = run(&mut nv, &wq, *rows, *cols, &x, n, segs, r.as_deref());
            same(&format!("{name} n={n}: ptq_fx vs ptq_s4"), &new, &old);
            // a row alone (the last one: the least like row 0 of the call)
            let t = n - 1;
            let one = run(&mut nv, &wq, *rows, *cols, &x[t * cols..(t + 1) * cols], 1, segs, r.as_ref().map(|r| &r[t * rows..(t + 1) * rows]));
            same(&format!("{name} n={n}: row {t} alone"), &one, &new[t * rows..(t + 1) * rows]);
        }
        // one real shape per kind against the host definition too
        if *rows <= 16384 {
            let x = activations(&mut rng, 3, *cols);
            let r = res.then(|| rng.normals(3 * rows, 1.0));
            same(&format!("{name}: ptq_fx vs host"), &run(&mut nv, &wq, *rows, *cols, &x, 3, segs, r.as_deref()), &fx::reference(&wq, *rows, *cols, &x, 3, r.as_deref()));
        }
    }
}

/// The regime switch: off, small calls are exact (unchanged); on, a call of
/// any size is fixed point, and `linear_ptq1_0_rows` stays exact.
#[test]
fn fixed_point_regime_is_opt_in() {
    let Some((mut cpu, mut nv)) = common::backends() else { return };
    assert!(!nv.options().fixed_point, "the fixed-point regime must be off by default");
    let (rows, cols) = (1024usize, 512usize);
    let mut rng = Rng(77);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    let x = rng.normals(2 * cols, 2.0);
    let go = |be: &mut dyn Backend, rows_op: bool| {
        let w = be.load_ptq1_0(&wq, rows, cols).unwrap();
        let bx = be.alloc_f32(&x).unwrap();
        let by = be.alloc(2 * rows * 4).unwrap();
        if rows_op {
            be.linear_ptq1_0_rows(&w, bx.into(), &[(rows, by.into())], 2, None).unwrap();
        } else {
            be.linear_ptq1_0(&w, bx.into(), by.into(), 2).unwrap();
        }
        let y = be.download_f32(by.into(), 2 * rows).unwrap();
        for b in [w.buf, bx, by] {
            be.free(b).unwrap();
        }
        y
    };
    let exact = go(&mut nv, false);
    let scale = common::rms(&exact);
    common::assert_close("exact by default", &exact, &go(&mut cpu, false), 2e-5, 2e-5 * scale);
    nv.set_fixed_point(true);
    let fixed = go(&mut nv, false);
    same("fixed regime, 2 rows", &fixed, &fx::reference(&wq, rows, cols, &x, 2, None));
    assert_ne!(bits(&fixed), bits(&exact), "the two regimes are different arithmetic");
    same("linear_ptq1_0_rows stays exact in the fixed regime", &go(&mut nv, true), &exact);
    nv.set_fixed_point(false);
    same("and back", &go(&mut nv, false), &exact);
}
