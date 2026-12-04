//! The two-column mat-vec (`ptq_matvec2` + `ptq_reduce_n`): each column must
//! equal a one-column launch **bit for bit** (draft-and-verify decoding
//! relies on a 2-token pass being indistinguishable from two 1-token
//! passes), for every geometry, both layouts, split outputs and the fused
//! residual add.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::linear::MatvecTune;
use decodrs_gpu::nv::{NvBackend, NvOptions, PtqLayout};
use decodrs_gpu::{ptq, Backend};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `y = [res +] W x` for `n_tok` columns with split outputs; returns the
/// concatenated segments.
fn run(nv: &mut NvBackend, wq: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize, segs: &[usize], res: Option<&[f32]>) -> Vec<f32> {
    let w = nv.load_ptq1_0(wq, rows, cols).unwrap();
    let bx = nv.alloc_f32(x).unwrap();
    let bys: Vec<_> = segs.iter().map(|r| nv.alloc(n_tok * r * 4).unwrap()).collect();
    match res {
        Some(r) => {
            assert_eq!(segs.len(), 1);
            nv.upload_f32(bys[0].into(), r).unwrap();
            nv.linear_ptq1_0_add(&w, bx.into(), bys[0].into(), bys[0].into(), n_tok).unwrap();
        }
        None => {
            let outs: Vec<_> = segs.iter().zip(&bys).map(|(r, b)| (*r, (*b).into())).collect();
            nv.linear_ptq1_0_split(&w, bx.into(), &outs, n_tok).unwrap();
        }
    }
    let mut y = Vec::new();
    for (r, b) in segs.iter().zip(&bys) {
        y.extend(nv.download_f32((*b).into(), n_tok * r).unwrap());
    }
    nv.free(w.buf).unwrap();
    nv.free(bx).unwrap();
    for b in bys {
        nv.free(b).unwrap();
    }
    y
}

/// Two columns in one pass vs the same two columns one launch each.
fn check(nv: &mut NvBackend, what: &str, rows: usize, cols: usize, segs: &[usize], with_res: bool, seed: u64) {
    let mut rng = Rng(seed);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    let x = rng.normals(2 * cols, 2.0);
    let res = with_res.then(|| rng.normals(2 * rows, 1.0));
    let two = run(nv, &wq, rows, cols, &x, 2, segs, res.as_deref());
    // reference: one column per launch, same segments
    let mut one = vec![0f32; two.len()];
    for t in 0..2 {
        let y = run(nv, &wq, rows, cols, &x[t * cols..(t + 1) * cols], 1, segs, res.as_ref().map(|r| &r[t * rows..(t + 1) * rows]));
        let mut at = 0;
        let mut at2 = 0;
        for r in segs {
            one[at2 + t * r..at2 + (t + 1) * r].copy_from_slice(&y[at..at + r]);
            at += r;
            at2 += 2 * r;
        }
    }
    let (a, b) = (bits(&two), bits(&one));
    if a != b {
        let i = a.iter().zip(&b).position(|(p, q)| p != q).unwrap();
        panic!("{what}: two-column result differs from one-column launches at {i}: {} vs {} ({} of {} differ)", two[i], one[i], a.iter().zip(&b).filter(|(p, q)| p != q).count(), a.len());
    }
}

#[test]
fn two_columns_equal_two_launches_bitwise() {
    for layout in [PtqLayout::BlockMajor, PtqLayout::RowMajor] {
        let o = NvOptions { ptq_layout: layout, ..NvOptions::default() };
        let Some(mut nv) = NvBackend::try_with_options(o) else { return };
        for (i, (rows, cols)) in [(1usize, 128usize), (3, 128), (48, 256), (700, 384), (513, 1280), (2049, 640), (5000, 256)].iter().enumerate() {
            check(&mut nv, &format!("{layout:?} {rows}x{cols}"), *rows, *cols, &[*rows], false, 500 + i as u64);
            check(&mut nv, &format!("{layout:?} {rows}x{cols} +res"), *rows, *cols, &[*rows], true, 600 + i as u64);
        }
        check(&mut nv, "split 3", 1000, 512, &[600, 100, 300], false, 31);
        check(&mut nv, "split 2", 1024, 640, &[1000, 24], false, 32);
    }
}

#[test]
fn two_columns_geometry_sweep_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    let (rows, cols) = (3000usize, 1536usize);
    for kc in [1u32, 5, 12] {
        // kc belongs to the one-column plan; the two-column kernel follows it
        nv.set_matvec_tune(MatvecTune { threads: 256, nj: 4, kc, skip: 0 });
        for threads in [256u32, 512, 768, 1024] {
            for nj in [1u32, 3, 4, 7, 8, 9, 13, 16] {
                nv.set_matvec2_tune(MatvecTune { threads, nj, kc: 0, skip: 0 });
                check(&mut nv, &format!("T={threads} nj={nj} kc={kc}"), rows, cols, &[rows], false, 7);
            }
        }
    }
}

#[test]
fn two_columns_model_shapes_bitwise() {
    let Some((_, mut nv)) = common::backends() else { return };
    // the model's stacked projections and the LM head's width
    check(&mut nv, "ffn gate+up", 34816, 5120, &[17408, 17408], false, 1);
    check(&mut nv, "ffn_down", 5120, 17408, &[5120], true, 2);
    check(&mut nv, "gdn qkv+gate", 16384, 5120, &[10240, 6144], false, 3);
    check(&mut nv, "ssm_out", 5120, 6144, &[5120], true, 4);
    check(&mut nv, "attn q+k+v", 14336, 5120, &[12288, 1024, 1024], false, 5);
    check(&mut nv, "lm head slice", 40000, 5120, &[40000], false, 6);
}

/// Three columns: a pair plus a single.
#[test]
fn three_columns_match_single_launches() {
    let Some((_, mut nv)) = common::backends() else { return };
    let (rows, cols) = (1024usize, 512usize);
    let mut rng = Rng(77);
    let wq = ptq::random_matrix(&mut rng, rows, cols, 0.35);
    let x = rng.normals(3 * cols, 2.0);
    let three = run(&mut nv, &wq, rows, cols, &x, 3, &[rows], None);
    for t in 0..3 {
        let y = run(&mut nv, &wq, rows, cols, &x[t * cols..(t + 1) * cols], 1, &[rows], None);
        assert_eq!(bits(&three[t * rows..(t + 1) * rows]), bits(&y), "column {t}");
    }
}
