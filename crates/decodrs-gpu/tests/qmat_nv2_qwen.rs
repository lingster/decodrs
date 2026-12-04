//! The qwen4exp weight ops on the two-device backend: a K-family matrix on
//! card 0, a Q2_0 gate/up expert stack and its down stack on card 1, the
//! activations and ids written on the host (current on card 0 first). The
//! products give the host definition's bits; the GLU op is bit-identical to
//! the unfused product + `glu_rows` on the same backend. Skipped without
//! two NVIDIA devices.
mod common;
use common::qfmt::{route, x_for};
use common::qmat::same_bits;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::qmat::{arith, random_matrix, QFmt};
use decodrs_gpu::{glu_rows, Backend, QLinear};

#[test]
fn qwen_ops_follow_their_matrices_across_devices() {
    let Some(mut nv) = Nv2Backend::try_new() else {
        eprintln!("two NVIDIA devices needed: skipped");
        return;
    };
    eprintln!("two devices: running");
    let mut rng = Rng(51);
    let (rows, cols, nff, n_mat, n, k) = (96usize, 512usize, 128usize, 12usize, 3usize, 4usize);
    let wk = random_matrix(QFmt::Q4K, &mut rng, rows, cols, 1);
    let (g, u) = (random_matrix(QFmt::Q2_0, &mut rng, nff, cols, n_mat), random_matrix(QFmt::Q2_0, &mut rng, nff, cols, n_mat));
    let wd = random_matrix(QFmt::Q2_0, &mut rng, cols, nff, n_mat);
    nv.place_hint(0, 2).unwrap();
    let mk = nv.load_qmat(QFmt::Q4K, &wk, rows, cols, 1, None).unwrap();
    nv.place_hint(1, 2).unwrap();
    let mgu = nv.load_qmat_glu(QFmt::Q2_0, &g, &u, nff, cols, n_mat).unwrap();
    let md = nv.load_qmat(QFmt::Q2_0, &wd, cols, nff, n_mat, None).unwrap();
    let x = x_for(&mut rng, n, cols);
    let ids = route(&mut rng, n, k, n_mat);
    let bx = nv.alloc_f32(&x).unwrap();
    let bi = nv.alloc(ids.len() * 4).unwrap();
    nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    // card 0: the K matrix alone and through linear_q_many
    let (yk, ym) = (nv.alloc(n * rows * 4).unwrap(), nv.alloc(n * rows * 4).unwrap());
    nv.linear_q(&mk, bx.into(), yk.into(), n).unwrap();
    nv.linear_q_many(&[QLinear { w: mk, x: bx.into(), y: ym.into() }], n).unwrap();
    let dense: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
    let want = arith::reference(QFmt::Q4K, &wk, rows, cols, None, &x, &dense);
    same_bits("Q4_K on device 0", &nv.download_f32(yk.into(), n * rows).unwrap(), &want);
    same_bits("Q4_K many on device 0", &nv.download_f32(ym.into(), n * rows).unwrap(), &want);
    // card 1: gate/up + GLU, fused and unfused, then the down product
    let np = n * k;
    let (gu, a0, a1, yd) = (nv.alloc(np * 2 * nff * 4).unwrap(), nv.alloc(np * nff * 4).unwrap(), nv.alloc(np * nff * 4).unwrap(), nv.alloc(np * cols * 4).unwrap());
    nv.linear_q_experts_glu(&mgu, bx.into(), bi.into(), k, a0.into(), n).unwrap();
    nv.linear_q_experts(&mgu, bx.into(), false, bi.into(), k, gu.into(), n).unwrap();
    glu_rows(&mut nv, gu.into(), a1.into(), np, nff).unwrap();
    let act = nv.download_f32(a0.into(), np * nff).unwrap();
    same_bits("GLU fused vs unfused on device 1", &act, &nv.download_f32(a1.into(), np * nff).unwrap());
    nv.linear_q_experts(&md, a0.into(), true, bi.into(), k, yd.into(), n).unwrap();
    let pairs: Vec<(usize, usize)> = ids.iter().enumerate().map(|(p, &e)| (p, e as usize)).collect();
    let want_d = arith::reference(QFmt::Q2_0, &wd, cols, nff, None, &act, &pairs);
    same_bits("Q2_0 down on device 1", &nv.download_f32(yd.into(), np * cols).unwrap(), &want_d);
}
