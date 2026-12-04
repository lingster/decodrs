//! The qwen4exp weight ops on the two-device backend: a K-family matrix on
//! card 0, a Q2_0 gate/up expert stack and its down stack on card 1, the
//! activations and ids written on the host (current on card 0 first). The
//! products give the host definition's bits; the GLU op is bit-identical to
//! the unfused product + `glu_rows` on the same backend, the MoE layer with
//! its shared expert riding along (`linear_q_moe`, card 1) to its three
//! calls. Skipped without
//! two NVIDIA devices.
mod common;
use common::qfmt::{route, x_for};
use common::qmat::same_bits;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::qmat::{arith, random_matrix, QFmt};
use decodrs_gpu::{glu_rows, linear_q_moe_unfused, Backend, QLinear, QMoe};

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
    let mdown = nv.load_qmat(QFmt::Q2_0, &wd, cols, nff, n_mat, None).unwrap();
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
    nv.linear_q_experts(&mdown, a0.into(), true, bi.into(), k, yd.into(), n).unwrap();
    let pairs: Vec<(usize, usize)> = ids.iter().enumerate().map(|(p, &e)| (p, e as usize)).collect();
    let want_d = arith::reference(QFmt::Q2_0, &wd, cols, nff, None, &act, &pairs);
    same_bits("Q2_0 down on device 1", &nv.download_f32(yd.into(), np * cols).unwrap(), &want_d);

    // card 0: a shared expert of mixed formats in one call, against the
    // unfused calls on the same card
    nv.place_hint(0, 2).unwrap();
    let (sg, su, sd) = (random_matrix(QFmt::Q3K, &mut rng, nff, cols, 1), random_matrix(QFmt::Q2_0, &mut rng, nff, cols, 1), random_matrix(QFmt::Q4_0, &mut rng, cols, nff, 1));
    let (mg, mu, md) = (nv.load_qmat(QFmt::Q3K, &sg, nff, cols, 1, None).unwrap(), nv.load_qmat(QFmt::Q2_0, &su, nff, cols, 1, None).unwrap(), nv.load_qmat(QFmt::Q4_0, &sd, cols, nff, 1, None).unwrap());
    let (sgu, s0, s1) = (nv.alloc(2 * n * nff * 4).unwrap(), nv.alloc(n * cols * 4).unwrap(), nv.alloc(n * cols * 4).unwrap());
    nv.linear_q_glu_down(&mg, &mu, &md, bx.into(), sgu.into(), s0.into(), n).unwrap();
    let (g, u) = (decodrs_gpu::View::from(sgu), decodrs_gpu::View::from(sgu).add_f32(n * nff));
    nv.linear_q(&mg, bx.into(), g, n).unwrap();
    nv.linear_q(&mu, bx.into(), u, n).unwrap();
    nv.silu_mul(g, u, g, n * nff).unwrap();
    nv.linear_q(&md, g, s1.into(), n).unwrap();
    same_bits("shared expert on device 0", &nv.download_f32(s0.into(), n * cols).unwrap(), &nv.download_f32(s1.into(), n * cols).unwrap());

    // card 1: the routed experts above with a shared expert, in one call
    nv.place_hint(1, 2).unwrap();
    let (mg, mu, md2) = (nv.load_qmat(QFmt::Q3K, &sg, nff, cols, 1, None).unwrap(), nv.load_qmat(QFmt::Q2_0, &su, nff, cols, 1, None).unwrap(), nv.load_qmat(QFmt::Q4_0, &sd, cols, nff, 1, None).unwrap());
    let mut got = Vec::new();
    for fused in [false, true] {
        let b = [np * nff, np * cols, 2 * n * nff, n * cols].map(|len| nv.alloc_f32(&vec![f32::NAN; len]).unwrap());
        let m = QMoe { glu: mgu, down: mdown, sh_gate: mg, sh_up: mu, sh_down: md2, x: bx.into(), ids: bi.into(), k, act: b[0].into(), y: b[1].into(), sh_gu: b[2].into(), sh_y: b[3].into(), n_rows: n };
        if fused {
            nv.linear_q_moe(&m).unwrap();
        } else {
            linear_q_moe_unfused(&mut nv, &m).unwrap();
        }
        got.push([(m.act, np * nff), (m.y, np * cols), (m.sh_y, n * cols)].map(|(v, len)| nv.download_f32(v, len).unwrap()));
    }
    for (i, what) in ["act", "routed down", "shared"].iter().enumerate() {
        same_bits(&format!("MoE {what} on device 1"), &got[1][i], &got[0][i]);
    }
}
