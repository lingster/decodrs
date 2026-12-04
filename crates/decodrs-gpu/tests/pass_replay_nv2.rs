//! The recorded pass on two cards: a chain of products alternating between
//! the cards (each card's recorder defers its own launches; the cross-card
//! copies flush both in stream order) gives the bits of direct launches,
//! over enough repetitions that graphs are built and replayed. Small (a few
//! MB per card). DECODRS_REQUIRE_GPU=2 makes a missing second card a
//! failure instead of a skip.
mod common;
use common::qfmt::x_for;
use common::qmat::same_bits;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::Backend;

/// The chain over preallocated buffers (a pass allocates nothing: a free
/// flushes the recorder).
fn chain(nv: &mut Nv2Backend, w: &[decodrs_gpu::QMat], x: &[f32], bufs: &[decodrs_gpu::Buf], n: usize, cols: usize) -> Vec<f32> {
    nv.upload(bufs[0].into(), decodrs_gpu::host::f32_bytes(x)).unwrap();
    for (i, m) in w.iter().enumerate() {
        let (src, dst) = (bufs[i % 2], bufs[(i + 1) % 2]);
        nv.linear_q(m, src.into(), dst.into(), n).unwrap();
        nv.silu_mul(dst.into(), dst.into(), dst.into(), n * cols).unwrap();
    }
    nv.download_f32(bufs[w.len() % 2].into(), n * cols).unwrap()
}

#[test]
fn replayed_two_card_chain_has_the_bits_of_direct_launches() {
    let Some(mut nv) = Nv2Backend::try_new() else { return };
    let mut rng = Rng(102);
    let cols = 512usize;
    let mut w = Vec::new();
    // twelve products: three on card 0, three on card 1, and again (four
    // crossings, each card's run long enough to become a graph)
    for i in 0..12 {
        let f = [QFmt::Q2_0, QFmt::Q4K, QFmt::Q3K][i % 3];
        nv.place_hint((i / 3) % 2, 2).unwrap();
        w.push(nv.load_qmat(f, &random_matrix(f, &mut rng, cols, cols, 1), cols, cols, 1, None).unwrap());
    }
    for n in [1usize, 8, 40] {
        let x = x_for(&mut rng, n, cols);
        let bufs = [nv.alloc(n * cols * 4).unwrap(), nv.alloc(n * cols * 4).unwrap()];
        nv.set_pass_replay(false).unwrap();
        let direct = chain(&mut nv, &w, &x, &bufs, n, cols);
        nv.set_pass_replay(true).unwrap();
        for rep in 0..4 {
            same_bits(&format!("two-card chain n={n} rep {rep}"), &chain(&mut nv, &w, &x, &bufs, n, cols), &direct);
        }
        let st = nv.replay_stats();
        eprintln!("n={n}: {st:?}");
        assert!(st.iter().flatten().all(|s| s.replays > 0), "no graph replayed on some card: {st:?}");
        nv.set_pass_replay(false).unwrap();
        for b in bufs {
            nv.free(b).unwrap();
        }
    }
}
