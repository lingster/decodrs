//! The recorded pass (nv/replay.rs): a sequence of ops run with deferred
//! launches replayed as a driver-API graph gives the bits of the direct
//! launches, on first execution (graph built), on repetition (graph
//! replayed) and with changed inputs and row counts (arguments updated in
//! place, or a new graph for a new shape).
mod common;
use common::qfmt::{route, x_for};
use common::qmat::same_bits;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, QLinear};

/// A small "pass": experts gate/up+GLU, the down product, a mixed-format
/// projection pair and an elementwise op, on `n` rows; returns all outputs.
fn pass(nv: &mut NvBackend, w: &[decodrs_gpu::QMat; 4], x: &[f32], ids: &[u32], n: usize) -> Vec<f32> {
    let (cols, nff, k) = (512usize, 128usize, 4usize);
    let bx = nv.alloc_f32(x).unwrap();
    let bi = nv.alloc(ids.len() * 4).unwrap();
    nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let (act, y, p0, p1) = (nv.alloc(n * k * nff * 4).unwrap(), nv.alloc(n * k * cols * 4).unwrap(), nv.alloc(n * 96 * 4).unwrap(), nv.alloc(n * 64 * 4).unwrap());
    nv.linear_q_experts_glu(&w[0], bx.into(), bi.into(), k, act.into(), n).unwrap();
    nv.linear_q_experts(&w[1], act.into(), true, bi.into(), k, y.into(), n).unwrap();
    nv.linear_q_many(&[QLinear { w: w[2], x: bx.into(), y: p0.into() }, QLinear { w: w[3], x: bx.into(), y: p1.into() }], n).unwrap();
    nv.silu_mul(p0.into(), p0.into(), p0.into(), n * 64).unwrap();
    let mut out = nv.download_f32(y.into(), n * k * cols).unwrap();
    out.extend(nv.download_f32(act.into(), n * k * nff).unwrap());
    out.extend(nv.download_f32(p0.into(), n * 96).unwrap());
    out.extend(nv.download_f32(p1.into(), n * 64).unwrap());
    for b in [bx, bi, act, y, p0, p1] {
        nv.free(b).unwrap();
    }
    out
}

#[test]
fn replayed_pass_has_the_bits_of_direct_launches() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(101);
    let (cols, nff, n_mat, k) = (512usize, 128usize, 12usize, 4usize);
    let (g, u) = (random_matrix(QFmt::Q2_0, &mut rng, nff, cols, n_mat), random_matrix(QFmt::Q2_0, &mut rng, nff, cols, n_mat));
    let wd = random_matrix(QFmt::Q2_0, &mut rng, cols, nff, n_mat);
    let (wa, wb) = (random_matrix(QFmt::Q3K, &mut rng, 96, cols, 1), random_matrix(QFmt::Iq4Xs, &mut rng, 64, cols, 1));
    let w = [
        nv.load_qmat_glu(QFmt::Q2_0, &g, &u, nff, cols, n_mat).unwrap(),
        nv.load_qmat(QFmt::Q2_0, &wd, cols, nff, n_mat, None).unwrap(),
        nv.load_qmat(QFmt::Q3K, &wa, 96, cols, 1, None).unwrap(),
        nv.load_qmat(QFmt::Iq4Xs, &wb, 64, cols, 1, None).unwrap(),
    ];
    // row counts on both sides of the few-row / tensor-core switch, each twice
    // with different inputs: build, then replay with updated arguments
    for n in [1usize, 1, 3, 40, 40, 3] {
        let x = x_for(&mut rng, n, cols);
        let ids = route(&mut rng, n, k, n_mat);
        nv.set_pass_replay(false).unwrap();
        let direct = pass(&mut nv, &w, &x, &ids, n);
        nv.set_pass_replay(true).unwrap();
        let replayed = pass(&mut nv, &w, &x, &ids, n);
        let again = pass(&mut nv, &w, &x, &ids, n);
        let third = pass(&mut nv, &w, &x, &ids, n);
        same_bits(&format!("replayed third n={n}"), &third, &direct);
        let st = nv.replay_stats().unwrap();
        nv.set_pass_replay(false).unwrap();
        same_bits(&format!("replayed pass n={n}"), &replayed, &direct);
        same_bits(&format!("replayed again n={n}"), &again, &direct);
        assert!(st.replays > 0, "no graph replayed: {st:?}");
        eprintln!("n={n}: {st:?}");
    }
}
