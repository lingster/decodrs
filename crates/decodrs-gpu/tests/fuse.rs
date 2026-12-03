//! The fused decode glue (`kernels/fuse.ptx`) against the op sequences it
//! replaces, bit for bit.

use decodrs_gpu::fused::{linear_gated_fold_unfused, sigmoid_fold_unfused};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{ptq, Backend, Buf};

fn get(nv: &mut NvBackend, b: Buf, n: usize) -> Vec<u32> {
    nv.download_f32(b.into(), n).unwrap().iter().map(|v| v.to_bits()).collect()
}

fn same(what: &str, want: &[u32], got: &[u32]) {
    let bad: Vec<usize> = (0..want.len()).filter(|&i| want[i] != got[i]).collect();
    assert!(bad.is_empty(), "{what}: {} of {} differ, first at {:?}: want {} got {}", bad.len(), want.len(), &bad[..bad.len().min(6)], f32::from_bits(want[bad[0]]), f32::from_bits(got[bad[0]]));
}

#[test]
fn sigmoid_fold_equals_gate_then_fold_bitwise() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    // (tokens, heads, head dim, fold block, signs): the model's attention output, smaller ones
    for (i, &(n, nh, hd, block, signed)) in [(1, 24, 256, 1024, true), (2, 24, 256, 1024, true), (2, 4, 64, 256, false), (1, 3, 128, 128, true), (2, 2, 32, 2, true)].iter().enumerate() {
        let run = |nv: &mut NvBackend, fused: bool| {
            let mut rng = Rng(40 + i as u64);
            let w = nh * hd;
            let qf = nv.alloc_f32(&rng.normals(n * 2 * w, 1.5)).unwrap();
            let x = nv.alloc_f32(&rng.normals(n * w, 2.0)).unwrap();
            let s: Vec<f32> = (0..w).map(|j| if (j * 7 + i) % 3 == 0 { -1.0 } else { 1.0 }).collect();
            let s = nv.alloc_f32(&s).unwrap();
            let signs = signed.then_some(s.into());
            let gate = decodrs_gpu::View::from(qf).add_f32(hd);
            if fused {
                nv.sigmoid_fold(gate, 2 * hd, x.into(), x.into(), n, nh, hd, block, signs).unwrap();
            } else {
                sigmoid_fold_unfused(nv, gate, 2 * hd, x.into(), x.into(), n, nh, hd, block, signs).unwrap();
            }
            let r = get(nv, x, n * w);
            for b in [qf, x, s] {
                nv.free(b).unwrap();
            }
            r
        };
        let (want, got) = (run(&mut nv, false), run(&mut nv, true));
        same(&format!("sigmoid_fold shape {i}"), &want, &got);
    }
}

#[test]
fn gated_ffn_fold_equals_the_two_ops_bitwise() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    // (tokens, width, cols, block): the model's FFN, smaller ones
    for (i, &(n, width, cols, block)) in [(1, 17408, 5120, 1024), (2, 17408, 5120, 1024), (2, 768, 256, 256), (1, 96, 384, 32)].iter().enumerate() {
        let run = |nv: &mut NvBackend, fused: bool| {
            let mut rng = Rng(90 + i as u64);
            let w = nv.load_ptq1_0(&ptq::random_matrix(&mut rng, 2 * width, cols, 0.35), 2 * width, cols).unwrap();
            let x = nv.alloc_f32(&rng.normals(n * cols, 0.5)).unwrap();
            let s: Vec<f32> = (0..width).map(|j| if (j * 11 + i) % 4 == 0 { -1.0 } else { 1.0 }).collect();
            let s = nv.alloc_f32(&s).unwrap();
            let (gate, up) = (nv.alloc(n * width * 4).unwrap(), nv.alloc(n * width * 4).unwrap());
            if fused {
                nv.linear_gated_fold(&w, x.into(), gate.into(), up.into(), up.into(), n, block, Some(s.into())).unwrap();
            } else {
                linear_gated_fold_unfused(nv, &w, x.into(), gate.into(), up.into(), up.into(), n, block, Some(s.into())).unwrap();
            }
            let r = get(nv, up, n * width);
            for b in [w.buf, x, s, gate, up] {
                nv.free(b).unwrap();
            }
            r
        };
        let (want, got) = (run(&mut nv, false), run(&mut nv, true));
        same(&format!("linear_gated_fold shape {i}"), &want, &got);
    }
}

#[test]
fn recurrent_inputs_equal_the_separate_ops_bitwise() {
    use decodrs_gpu::fused::gdn_in_unfused;
    use decodrs_gpu::{DType, DenseOut, GdnIn};
    let Some(mut nv) = NvBackend::try_new() else { return };
    // (tokens, conv dim, gate dim, e, dense rows, two dense, kernel size, pre-roll, speculative):
    // the model's layer in its decode variants, then small and odd shapes
    let shapes = [
        (1, 10240, 6144, 5120, 96, false, 4, false, false),
        (2, 10240, 6144, 5120, 96, false, 4, true, true),
        (2, 10240, 6144, 5120, 96, false, 4, false, true),
        (1, 10240, 6144, 5120, 48, true, 4, true, false),
        (2, 300, 212, 256, 6, true, 3, true, false),
        (1, 1000, 24, 4224, 5, false, 2, false, false),
    ];
    for (i, &(n, ch, zdim, e, drows, two, ks, pre, spec)) in shapes.iter().enumerate() {
        let run = |nv: &mut NvBackend, fused: bool| {
            let mut rng = Rng(120 + i as u64);
            let rows = n + pre as usize;
            let w = nv.load_ptq1_0(&ptq::random_matrix(&mut rng, ch + zdim, e, 0.35), ch + zdim, e).unwrap();
            let x = nv.alloc_f32(&rng.normals(n * e, 1.0)).unwrap();
            let h = nv.alloc_f32(&rng.normals(n * e, 1.0)).unwrap();
            let half: Vec<u16> = rng.normals(drows * e, 0.05).iter().map(|v| decodrs_gpu::host::f32_to_f16(*v)).collect();
            let w0 = nv.alloc(drows * e * 2).unwrap();
            nv.upload(w0.into(), decodrs_gpu::host::u16_bytes(&half)).unwrap();
            let w1 = nv.alloc_f32(&rng.normals(drows * e, 0.05)).unwrap();
            let state = nv.alloc_f32(&rng.normals(ch * (ks - 1), 1.0)).unwrap();
            let kernel = nv.alloc_f32(&rng.normals(ch * ks, 0.5)).unwrap();
            let prev = nv.alloc_f32(&rng.normals(ch, 1.0)).unwrap();
            let (q, z, cv) = (nv.alloc(n * ch * 4).unwrap(), nv.alloc(n * zdim * 4).unwrap(), nv.alloc(rows * ch * 4).unwrap());
            let (g0, g1) = (nv.alloc(n * drows * 4).unwrap(), nv.alloc(n * drows * 4).unwrap());
            let dense = [DenseOut { w: w0.into(), dtype: DType::F16, rows: drows, y: g0.into() }, DenseOut { w: w1.into(), dtype: DType::F32, rows: drows, y: g1.into() }];
            let a = GdnIn {
                w: &w,
                x: x.into(),
                q: q.into(),
                z: z.into(),
                conv_dim: ch,
                h: h.into(),
                e,
                dense: if two { &dense[..] } else { &dense[..1] },
                conv_x: q.into(),
                conv_rows: n,
                pre: pre.then_some(prev.into()),
                state: state.into(),
                kernel: kernel.into(),
                cv: cv.into(),
                ks,
                n_keep: rows - spec as usize,
                n_tok: n,
            };
            if fused {
                nv.gdn_in(&a).unwrap();
            } else {
                gdn_in_unfused(nv, &a).unwrap();
            }
            let mut r = get(nv, q, n * ch);
            r.extend(get(nv, z, n * zdim));
            r.extend(get(nv, cv, rows * ch));
            r.extend(get(nv, state, ch * (ks - 1)));
            r.extend(get(nv, g0, n * drows));
            if two {
                r.extend(get(nv, g1, n * drows));
            }
            for b in [w.buf, x, h, w0, w1, state, kernel, prev, q, z, cv, g0, g1] {
                nv.free(b).unwrap();
            }
            r
        };
        let (want, got) = (run(&mut nv, false), run(&mut nv, true));
        same(&format!("gdn_in shape {i}"), &want, &got);
    }
}
