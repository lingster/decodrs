//! The recorded pass (nv/replay.rs): a sequence of ops run with deferred
//! launches replayed as a driver-API graph gives the bits of the direct
//! launches, on first execution (graph built), on repetition (graph
//! replayed) and with changed inputs and row counts (arguments updated in
//! place, or a new graph for a new shape).
mod common;
use common::qmat::same_bits;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, QLinear};

fn x_for(rng: &mut Rng, n: usize, cols: usize) -> Vec<f32> {
    rng.normals(n * cols, 1.0)
}

/// `n` rows of `k` distinct experts of `n_mat`.
fn route(rng: &mut Rng, n: usize, k: usize, n_mat: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    for _ in 0..n {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < k {
            let e = (rng.next_u64() % n_mat as u64) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

/// A small "pass": expert gate and up products and their SiLU product, the
/// down product, a pair of projections in one launch and an elementwise op,
/// on `n` rows; returns all outputs.
fn pass(nv: &mut NvBackend, w: &[decodrs_gpu::QMat; 5], x: &[f32], ids: &[u32], n: usize) -> Vec<f32> {
    let (cols, nff, k) = (512usize, 128usize, 4usize);
    let bx = nv.alloc_f32(x).unwrap();
    let bi = nv.alloc(ids.len() * 4).unwrap();
    nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    let (act, up, y, p0, p1) = (nv.alloc(n * k * nff * 4).unwrap(), nv.alloc(n * k * nff * 4).unwrap(), nv.alloc(n * k * cols * 4).unwrap(), nv.alloc(n * 96 * 4).unwrap(), nv.alloc(n * 64 * 4).unwrap());
    nv.linear_q_experts(&w[0], bx.into(), false, bi.into(), k, act.into(), n).unwrap();
    nv.linear_q_experts(&w[1], bx.into(), false, bi.into(), k, up.into(), n).unwrap();
    nv.silu_mul(act.into(), up.into(), act.into(), n * k * nff).unwrap();
    nv.linear_q_experts(&w[2], act.into(), true, bi.into(), k, y.into(), n).unwrap();
    nv.linear_q_many(&[QLinear { w: w[3], x: bx.into(), y: p0.into() }, QLinear { w: w[4], x: bx.into(), y: p1.into() }], n).unwrap();
    nv.silu_mul(p0.into(), p0.into(), p0.into(), n * 64).unwrap();
    let mut out = nv.download_f32(y.into(), n * k * cols).unwrap();
    out.extend(nv.download_f32(act.into(), n * k * nff).unwrap());
    out.extend(nv.download_f32(p0.into(), n * 96).unwrap());
    out.extend(nv.download_f32(p1.into(), n * 64).unwrap());
    for b in [bx, bi, act, up, y, p0, p1] {
        nv.free(b).unwrap();
    }
    out
}

#[test]
fn replayed_pass_has_the_bits_of_direct_launches() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(101);
    let (cols, nff, n_mat, k) = (512usize, 128usize, 12usize, 4usize);
    let mut m = |nv: &mut NvBackend, f: QFmt, rows: usize, c: usize, nm: usize| nv.load_qmat(f, &random_matrix(f, &mut rng, rows, c, nm), rows, c, nm, None).unwrap();
    let w = [
        m(&mut nv, QFmt::Q8_0, nff, cols, n_mat),
        m(&mut nv, QFmt::Q8_0, nff, cols, n_mat),
        m(&mut nv, QFmt::Nvfp4, cols, nff, n_mat),
        m(&mut nv, QFmt::Q8_0, 96, cols, 1),
        m(&mut nv, QFmt::Q8_0, 64, cols, 1),
    ];
    let mut rng = Rng(103);
    // row counts on both sides of the few-row / tensor-core switch, each twice
    // with different inputs: build, then replay with updated arguments
    for n in [1usize, 1, 3, 40, 40, 3] {
        let x = x_for(&mut rng, n, cols);
        let ids = route(&mut rng, n, k, n_mat);
        nv.set_pass_replay(false).unwrap();
        let direct = pass(&mut nv, &w, &x, &ids, n);
        nv.set_pass_replay(true).unwrap();
        // the pass allocates only while nothing is pending (debug: panics otherwise)
        nv.set_pass_replay_strict(true);
        let l0 = nv.launch_count();
        let replayed = pass(&mut nv, &w, &x, &ids, n);
        let again = pass(&mut nv, &w, &x, &ids, n);
        let l3 = nv.launch_count();
        let third = pass(&mut nv, &w, &x, &ids, n);
        // a recorded launch counts once, whether replayed or issued
        assert_eq!(nv.launch_count() - l3, (l3 - l0) / 2, "n={n}: launches per pass");
        same_bits(&format!("replayed third n={n}"), &third, &direct);
        let st = nv.replay_stats().unwrap();
        nv.set_pass_replay(false).unwrap();
        same_bits(&format!("replayed pass n={n}"), &replayed, &direct);
        same_bits(&format!("replayed again n={n}"), &again, &direct);
        assert!(st.replays > 0, "no graph replayed: {st:?}");
        assert_eq!(st.mem_splits, 0, "n={n}: {st:?}");
        eprintln!("n={n}: {st:?}");
    }
}

/// Strict mode (debug builds): an allocation while launches are recorded
/// splits the pass and panics.
#[cfg(debug_assertions)]
#[test]
fn strict_mode_rejects_an_allocation_inside_a_pass() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let a = nv.alloc_f32(&[1.0; 64]).unwrap();
    nv.set_pass_replay(true).unwrap();
    nv.set_pass_replay_strict(true);
    nv.silu_mul(a.into(), a.into(), a.into(), 64).unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| nv.alloc(1024)));
    assert!(r.is_err(), "an allocation with a launch pending must panic in strict mode");
}

/// More shapes than the cache keeps (64): the least recently replayed
/// graphs are dropped and rebuilt on return, and every flush has the bits of
/// direct launches.
#[test]
fn more_shapes_than_the_cache_keeps() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(107);
    let max = 72 * 1024;
    let x = rng.normals(max, 1.0);
    let (a, y) = (nv.alloc_f32(&x).unwrap(), nv.alloc(max * 4).unwrap());
    // four launches over the first n elements (one grid per n), then a read
    let chain = |nv: &mut NvBackend, n: usize| {
        nv.silu_mul(a.into(), a.into(), y.into(), n).unwrap();
        for _ in 0..3 {
            nv.silu_mul(y.into(), a.into(), y.into(), n).unwrap();
        }
        nv.download_f32(y.into(), n).unwrap()
    };
    let sizes: Vec<usize> = (1..=72).map(|i| i * 1024).collect();
    let direct: Vec<Vec<f32>> = sizes.iter().map(|&n| chain(&mut nv, n)).collect();
    nv.set_pass_replay(true).unwrap();
    // every shape three times (counted, built, replayed), then the first ones again
    for (&n, want) in sizes.iter().zip(&direct).chain(sizes.iter().zip(&direct).take(8)) {
        for rep in 0..3 {
            same_bits(&format!("n={n} repetition {rep}"), &chain(&mut nv, n), want);
        }
    }
    let st = nv.replay_stats().unwrap();
    eprintln!("{st:?}");
    assert!(st.builds >= 72 && st.evictions >= 8 && st.replays >= 72, "{st:?}");
    nv.set_pass_replay(false).unwrap();
    nv.free(a).unwrap();
    nv.free(y).unwrap();
}
