//! Q8_0 / NVFP4 products on the two-device backend: matrices placed on
//! either card, activations and expert ids produced on the other, results
//! the host definition's bits. Skipped without two NVIDIA devices.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::qmat::{arith, random_matrix, QFmt};
use decodrs_gpu::{Backend, QLinear};
use common::qmat::same_bits;

#[test]
fn products_follow_their_matrices_across_devices() {
    let Some(mut nv) = Nv2Backend::try_new() else { return };
    let mut rng = Rng(21);
    let (rows, cols, n_mat, n, k) = (96usize, 256usize, 8usize, 3usize, 2usize);
    let wd = random_matrix(QFmt::Q8_0, &mut rng, rows, cols, 1);
    let we = random_matrix(QFmt::Nvfp4, &mut rng, rows, cols, n_mat);
    let scale: Vec<f32> = (0..n_mat).map(|i| 0.5 + i as f32 * 0.1).collect();
    nv.place_hint(0, 2).unwrap();
    let md = nv.load_qmat(QFmt::Q8_0, &wd, rows, cols, 1, None).unwrap();
    nv.place_hint(1, 2).unwrap();
    let me = nv.load_qmat(QFmt::Nvfp4, &we, rows, cols, n_mat, Some(&scale)).unwrap();
    let x = rng.normals(n * cols, 1.0);
    let ids: Vec<u32> = vec![1, 5, 0, 7, 5, 2];
    let bx = nv.alloc_f32(&x).unwrap();
    let bi = nv.alloc(ids.len() * 4).unwrap();
    nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let (yd, ye, ym) = (nv.alloc(n * rows * 4).unwrap(), nv.alloc(n * k * rows * 4).unwrap(), nv.alloc(n * rows * 4).unwrap());
    nv.linear_q(&md, bx.into(), yd.into(), n).unwrap();
    nv.linear_q_experts(&me, bx.into(), false, bi.into(), k, ye.into(), n).unwrap();
    nv.linear_q_many(&[QLinear { w: md, x: bx.into(), y: ym.into() }], n).unwrap();
    let dense: Vec<(usize, usize)> = (0..n).map(|t| (t, 0)).collect();
    let want_d = arith::reference(QFmt::Q8_0, &wd, rows, cols, None, &x, &dense);
    let pairs: Vec<(usize, usize)> = ids.iter().enumerate().map(|(p, &e)| (p / k, e as usize)).collect();
    let want_e = arith::reference(QFmt::Nvfp4, &we, rows, cols, Some(&scale), &x, &pairs);
    same_bits("dense on device 0", &nv.download_f32(yd.into(), n * rows).unwrap(), &want_d);
    same_bits("experts on device 1", &nv.download_f32(ye.into(), n * k * rows).unwrap(), &want_e);
    same_bits("many on device 0", &nv.download_f32(ym.into(), n * rows).unwrap(), &want_d);
}
