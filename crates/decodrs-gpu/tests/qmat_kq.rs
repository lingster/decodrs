//! The qwen4exp tail formats (Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS: the K-family
//! device image; Q4_0, Q5_0, IQ4_NL: converted to Q8_0): the NVIDIA kernels
//! against the host definition (bit for bit, every kernel choice) and the
//! CPU backend (exact f32, within the activation-rounding bound), on the
//! model's shapes and awkward ones; row independence; the GLU op.
mod common;
use common::qfmt::{check, route, x_for, Glu};
use common::qmat::{same_bits, Case};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::Backend;

const K_FMTS: [QFmt; 6] = [QFmt::Q2K, QFmt::Q3K, QFmt::Q4K, QFmt::Q5K, QFmt::Q6K, QFmt::Iq4Xs];
const Q8_FMTS: [QFmt; 4] = [QFmt::Q4_0, QFmt::Q5_0, QFmt::Iq4Nl, QFmt::Mxfp4];

#[test]
fn dense_model_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(41);
    // attn_qkv 2560 -> 10240, attn_gate 2560 -> 6144, ssm_out 6144 -> 2560,
    // attn_k 2560 -> 512, shared gate 2560 -> 640
    for fmt in K_FMTS {
        for &(rows, cols) in &[(10240usize, 2560usize), (2560, 6144), (512, 2560), (640, 2560)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, 1);
            for n in [1usize, 3, 16, 64] {
                let x = x_for(&mut rng, n, cols);
                let c = Case { fmt, w: &w, rows, cols, n_mat: 1, scale: None, x: &x, n_rows: n, experts: None };
                check(&mut nv, &c, &format!("{fmt:?} {rows}x{cols} n={n}"), n == 1 && rows <= 2560);
            }
        }
    }
    // shared down 640 -> 2560
    for fmt in Q8_FMTS {
        let (rows, cols) = (2560usize, 640usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, 1);
        for n in [1usize, 3, 16, 64] {
            let x = x_for(&mut rng, n, cols);
            let c = Case { fmt, w: &w, rows, cols, n_mat: 1, scale: None, x: &x, n_rows: n, experts: None };
            check(&mut nv, &c, &format!("{fmt:?} {rows}x{cols} n={n}"), n <= 3);
        }
    }
}

/// The output head (Q5_K, 2560 -> 248320): few-row and tensor-core sides.
#[test]
fn head_model_shape() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(42);
    let (rows, cols) = (248320usize, 2560usize);
    let w = random_matrix(QFmt::Q5K, &mut rng, rows, cols, 1);
    for n in [1usize, 8] {
        let x = x_for(&mut rng, n, cols);
        let c = Case { fmt: QFmt::Q5K, w: &w, rows, cols, n_mat: 1, scale: None, x: &x, n_rows: n, experts: None };
        c.check_bits(&format!("Q5K head n={n}"), &c.run(&mut nv));
    }
}

#[test]
fn dense_awkward_shapes() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(43);
    for fmt in K_FMTS.into_iter().chain(Q8_FMTS) {
        for &(rows, cols, n) in &[(1usize, 256usize, 1usize), (70, 512, 5), (33, 256, 17), (100, 1280, 2), (31, 768, 40)] {
            let w = random_matrix(fmt, &mut rng, rows, cols, 1);
            let x = x_for(&mut rng, n, cols);
            let sc = [0.37f32];
            for scale in [None, Some(&sc[..])] {
                let c = Case { fmt, w: &w, rows, cols, n_mat: 1, scale, x: &x, n_rows: n, experts: None };
                check(&mut nv, &c, &format!("{fmt:?} {rows}x{cols} n={n} scale={}", scale.is_some()), true);
            }
        }
    }
}

#[test]
fn experts_awkward() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(44);
    for fmt in K_FMTS.into_iter().chain(Q8_FMTS) {
        let (rows, cols, n_mat) = (70usize, 512usize, 6usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, n_mat);
        for &(n_rows, k) in &[(1usize, 4usize), (3, 4), (19, 3), (40, 5)] {
            let ids = route(&mut rng, n_rows, k, n_mat);
            for per_slot in [false, true] {
                let x = x_for(&mut rng, if per_slot { n_rows * k } else { n_rows }, cols);
                let c = Case { fmt, w: &w, rows, cols, n_mat, scale: None, x: &x, n_rows, experts: Some((&ids, k, per_slot)) };
                check(&mut nv, &c, &format!("{fmt:?} experts n={n_rows} k={k} per_slot={per_slot}"), true);
            }
        }
    }
}

#[test]
fn rows_are_independent() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(45);
    for fmt in K_FMTS {
        let (rows, cols) = (300usize, 1024usize);
        let w = random_matrix(fmt, &mut rng, rows, cols, 1);
        let x = x_for(&mut rng, 40, cols);
        let alone: Vec<Vec<f32>> = (0..40).map(|t| Case { fmt, w: &w, rows, cols, n_mat: 1, scale: None, x: &x[t * cols..(t + 1) * cols], n_rows: 1, experts: None }.run(&mut nv)).collect();
        for r in [2usize, 3, 8, 16, 33, 40] {
            let y = Case { fmt, w: &w, rows, cols, n_mat: 1, scale: None, x: &x[..r * cols], n_rows: r, experts: None }.run(&mut nv);
            for t in 0..r {
                same_bits(&format!("{fmt:?} row {t} of {r}"), &y[t * rows..(t + 1) * rows], &alone[t]);
            }
        }
    }
}

#[test]
fn glu_fused_equals_unfused() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(46);
    for fmt in K_FMTS {
        let (nff, cols) = (640usize, 2560usize);
        let gate = random_matrix(fmt, &mut rng, nff, cols, 1);
        let up = random_matrix(fmt, &mut rng, nff, cols, 1);
        for n in [1usize, 2, 16, 40] {
            let x = x_for(&mut rng, n, cols);
            let g = Glu { fmt, gate: &gate, up: &up, nff, cols, n_mat: 1, x: &x, n, ids: None };
            g.check(&mut nv, &format!("{fmt:?} glu dense n={n}"), n == 1);
        }
    }
}

#[test]
fn many_products_in_one_call() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(47);
    for fmt in K_FMTS {
        let cols = 512;
        let shapes = [100usize, 64, 7, 33, 96];
        let ws: Vec<Vec<u8>> = shapes.iter().map(|&r| random_matrix(fmt, &mut rng, r, cols, 1)).collect();
        for n in [1usize, 2, 3, 16, 30] {
            let x = x_for(&mut rng, n, cols);
            let mats: Vec<_> = ws.iter().zip(&shapes).map(|(w, &r)| nv.load_qmat(fmt, w, r, cols, 1, None).unwrap()).collect();
            let bx = nv.alloc_f32(&x).unwrap();
            let bys: Vec<_> = shapes.iter().map(|&r| nv.alloc(n * r * 4).unwrap()).collect();
            let ops: Vec<decodrs_gpu::QLinear> = (0..shapes.len()).map(|j| decodrs_gpu::QLinear { w: mats[j], x: bx.into(), y: bys[j].into() }).collect();
            nv.linear_q_many(&ops, n).unwrap();
            for j in 0..shapes.len() {
                let got = nv.download_f32(bys[j].into(), n * shapes[j]).unwrap();
                let pairs: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
                same_bits(&format!("{fmt:?} n={n} product {j}"), &got, &decodrs_gpu::qmat::arith::reference(fmt, &ws[j], shapes[j], cols, None, &x, &pairs));
            }
            for b in mats.iter().map(|m| m.buf).chain([bx]).chain(bys) {
                nv.free(b).unwrap();
            }
        }
    }
}

/// Products of different formats in one call (a block's projections: the
/// mixed launch) and with dense BF16 products (q4_linear_q_many_small):
/// every result is the bits of its own call.
#[test]
fn mixed_formats_in_one_call() {
    use decodrs_gpu::ink::InkDense;
    use decodrs_gpu::q4::Qwen4Ops;
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(48);
    let cols = 2560;
    let prods = [(QFmt::Q3K, 1024usize), (QFmt::Iq4Xs, 600), (QFmt::Q2_0, 333), (QFmt::Q4K, 512), (QFmt::Q6K, 96)];
    let ws: Vec<Vec<u8>> = prods.iter().map(|&(f, r)| random_matrix(f, &mut rng, r, cols, 1)).collect();
    let mats: Vec<_> = prods.iter().zip(&ws).map(|(&(f, r), w)| nv.load_qmat(f, w, r, cols, 1, None).unwrap()).collect();
    let drows = [48usize, 48];
    let dw: Vec<_> = drows.iter().map(|&r| { let b: Vec<u8> = rng.normals(r * cols, 0.05).iter().flat_map(|f| decodrs_gpu::host::f32_to_bf16(*f).to_le_bytes()).collect(); let buf = nv.alloc(b.len()).unwrap(); nv.upload(buf.into(), &b).unwrap(); buf }).collect();
    for n in [1usize, 2, 3, 16] {
        let x = x_for(&mut rng, n, cols);
        let bx = nv.alloc_f32(&x).unwrap();
        let ys: Vec<_> = prods.iter().map(|&(_, r)| nv.alloc(n * r * 4).unwrap()).collect();
        let yd: Vec<_> = drows.iter().map(|&r| nv.alloc(n * r * 4).unwrap()).collect();
        let ops: Vec<decodrs_gpu::QLinear> = (0..prods.len()).map(|j| decodrs_gpu::QLinear { w: mats[j], x: bx.into(), y: ys[j].into() }).collect();
        let small: Vec<InkDense> = (0..2).map(|j| InkDense { w: dw[j].into(), dtype: decodrs_gpu::DType::BF16, rows: drows[j], cols, x: bx.into(), y: yd[j].into() }).collect();
        for with_small in [false, true] {
            if with_small {
                nv.q4_linear_q_many_small(&ops, &small, n).unwrap();
            } else {
                nv.linear_q_many(&ops, n).unwrap();
            }
            let pairs: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
            for (j, &(f, r)) in prods.iter().enumerate() {
                let got = nv.download_f32(ys[j].into(), n * r).unwrap();
                same_bits(&format!("mixed {f:?} n={n} small={with_small}"), &got, &decodrs_gpu::qmat::arith::reference(f, &ws[j], r, cols, None, &x, &pairs));
            }
            if with_small {
                let fused: Vec<Vec<f32>> = (0..2).map(|j| nv.download_f32(yd[j].into(), n * drows[j]).unwrap()).collect();
                nv.q4_linear_small(&small, n).unwrap();
                for j in 0..2 {
                    same_bits(&format!("mixed dense {j} n={n}"), &fused[j], &nv.download_f32(yd[j].into(), n * drows[j]).unwrap());
                }
            }
        }
        for b in ys.into_iter().chain(yd).chain([bx]) {
            nv.free(b).unwrap();
        }
    }
}

/// The shared expert in one call (`linear_q_glu_down`): gate and up in any
/// formats, the down product reading the pair through silu_mul, against
/// the unfused calls on the same device, bit for bit.
#[test]
fn shared_expert_glu_down() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(49);
    let (cols, nff) = (2560usize, 640usize);
    for (fg, fu, fd) in [(QFmt::Q3K, QFmt::Q2_0, QFmt::Q4_0), (QFmt::Q2_0, QFmt::Q2_0, QFmt::Q2_0), (QFmt::Iq4Xs, QFmt::Q4K, QFmt::Iq4Nl), (QFmt::Q5K, QFmt::Q6K, QFmt::Q8_0), (QFmt::Q6K, QFmt::Q3K, QFmt::Q5_0)] {
        let (wg, wu, wd) = (random_matrix(fg, &mut rng, nff, cols, 1), random_matrix(fu, &mut rng, nff, cols, 1), random_matrix(fd, &mut rng, cols, nff, 1));
        let (mg, mu, md) = (nv.load_qmat(fg, &wg, nff, cols, 1, None).unwrap(), nv.load_qmat(fu, &wu, nff, cols, 1, None).unwrap(), nv.load_qmat(fd, &wd, cols, nff, 1, None).unwrap());
        for n in [1usize, 2, 3, 16, 40] {
            let x = x_for(&mut rng, n, cols);
            let bx = nv.alloc_f32(&x).unwrap();
            let (gu, y0, y1) = (nv.alloc(2 * n * nff * 4).unwrap(), nv.alloc(n * cols * 4).unwrap(), nv.alloc(n * cols * 4).unwrap());
            nv.linear_q_glu_down(&mg, &mu, &md, bx.into(), gu.into(), y0.into(), n).unwrap();
            let u = gu.into();
            let uu = decodrs_gpu::View::from(gu).add_f32(n * nff);
            nv.linear_q(&mg, bx.into(), u, n).unwrap();
            nv.linear_q(&mu, bx.into(), uu, n).unwrap();
            nv.silu_mul(u, uu, u, n * nff).unwrap();
            nv.linear_q(&md, u, y1.into(), n).unwrap();
            same_bits(&format!("shared {fg:?}+{fu:?}->{fd:?} n={n}"), &nv.download_f32(y0.into(), n * cols).unwrap(), &nv.download_f32(y1.into(), n * cols).unwrap());
            for b in [bx, gu, y0, y1] {
                nv.free(b).unwrap();
            }
        }
    }
}
