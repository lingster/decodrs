//! Inkling-2 short conv on the device against `CpuBackend`, bit for bit:
//! several sequences per call with spans of 1, 2, 3, 8, 9, 16, 17, 40 and
//! 257 rows, conv histories carried across calls in permuted state blocks,
//! plain and MoE-weighted inputs, residual absent, separate and in place.
#[path = "ink_common/mod.rs"]
mod ink;

use decodrs_gpu::host::Rng;
use decodrs_gpu::ink::{ConvIn, ConvState, InkConv, InklingOps};
use decodrs_gpu::View;
use ink::{bits, get, Bufs};

#[derive(Clone, Copy)]
enum Res {
    None,
    Separate,
    InPlace,
}

/// A conv state pool shared by the calls of one run.
struct Pool {
    view: View,
    block_bytes: usize,
    off: usize,
}

struct Call<'a> {
    /// (sequence, first position, rows)
    seqs: &'a [(usize, usize, usize)],
    x: &'a [f32],
    wts: Option<(&'a [f32], usize)>,
    res: Res,
    resv: &'a [f32],
}

/// One `ink_conv` call; returns y.
fn conv_call<B: InklingOps>(be: &mut B, pool: &Pool, blocks: &[u32], taps: View, ch: usize, c: &Call, hint: Option<usize>) -> Vec<f32> {
    let mut b = Bufs::default();
    let spans: Vec<(usize, usize)> = c.seqs.iter().map(|s| (s.1, s.2)).collect();
    let mut rows = ink::rows(be, &mut b, &spans);
    if let Some(h) = hint {
        rows.max_seq_rows = h;
    }
    let r = rows.n_rows;
    let blk: Vec<u32> = c.seqs.iter().map(|s| blocks[s.0]).collect();
    let x = match c.wts {
        None => ConvIn::Plain(b.f32(be, &c.x[..r * ch])),
        Some((w, k)) => ConvIn::Weighted { src: b.f32(be, &c.x[..r * k * ch]), w: b.f32(be, &w[..r * k]), k },
    };
    let resv = b.f32(be, &c.resv[..r * ch]);
    let (res, y) = match c.res {
        Res::None => (None, b.zeros(be, r * ch)),
        Res::Separate => (Some(resv), b.zeros(be, r * ch)),
        Res::InPlace => (Some(resv), resv),
    };
    let state = ConvState { pool: pool.view, blocks: b.u32(be, &blk), block_bytes: pool.block_bytes, off: pool.off };
    be.ink_conv(&InkConv { rows: &rows, x, taps, state, res, y, channels: ch, n_conv: 4 }).unwrap();
    let out = get(be, y, r * ch);
    b.free(be);
    out
}

/// Run every call on one backend; returns each call's y, then the pool.
fn run<B: InklingOps>(be: &mut B, ch: usize, n_blocks: usize, blocks: &[u32], init: &[f32], taps: &[f32], calls: &[Call], hint: Option<usize>) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut b = Bufs::default();
    let block_bytes = (3 * ch + 5) * 4;
    let pool = Pool { view: b.f32(be, init), block_bytes, off: 8 };
    assert_eq!(init.len(), n_blocks * block_bytes / 4);
    let tv = b.f32(be, taps);
    let ys = calls.iter().map(|c| conv_call(be, &pool, blocks, tv, ch, c, hint)).collect();
    let st = get(be, pool.view, init.len());
    b.free(be);
    (ys, st)
}

#[test]
fn ink_conv_matches_cpu_bitwise() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(19);
    for ch in [2304usize, 1024, 36] {
        let n_blocks = 7;
        // sequence s lives in block blocks[s]; block 0 and 6 unused
        let blocks = [3u32, 5, 1, 4, 2];
        let init = rng.normals(n_blocks * (3 * ch + 5), 1.0);
        let taps = rng.normals(ch * 4, 0.5);
        let plan: Vec<Vec<(usize, usize)>> = vec![
            vec![(0, 1), (1, 2), (2, 17), (3, 3), (4, 40)],
            vec![(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)],
            vec![(2, 257), (0, 2)],
            vec![(4, 9), (1, 8), (3, 16)],
            vec![(3, 1)],
        ];
        // positions continue per sequence across calls
        let mut next = [0usize; 5];
        let seqs: Vec<Vec<(usize, usize, usize)>> = plan
            .iter()
            .map(|c| {
                c.iter()
                    .map(|&(s, n)| {
                        let p = next[s];
                        next[s] += n;
                        (s, p, n)
                    })
                    .collect()
            })
            .collect();
        let k = 8;
        let data: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = seqs
            .iter()
            .map(|c| {
                let r: usize = c.iter().map(|s| s.2).sum();
                (rng.normals(r * k * ch, 1.0), rng.normals(r * k, 0.3), rng.normals(r * ch, 1.0))
            })
            .collect();
        let modes = [(false, Res::None), (true, Res::Separate), (false, Res::InPlace), (true, Res::None), (true, Res::InPlace)];
        let calls: Vec<Call> = seqs
            .iter()
            .zip(&data)
            .zip(modes)
            .map(|((s, d), (weighted, res))| Call { seqs: s, x: &d.0, wts: weighted.then_some((&d.1[..], k)), res, resv: &d.2 })
            .collect();
        let (cy, cs) = run(&mut cpu, ch, n_blocks, &blocks, &init, &taps, &calls, None);
        let (gy, gs) = run(&mut nv, ch, n_blocks, &blocks, &init, &taps, &calls, None);
        // a max_seq_rows hint below the longest span (1, 9 rows) or far above
        // it gives the same bits
        for h in [1usize, 9, 100_000] {
            let (hy, hs) = run(&mut nv, ch, n_blocks, &blocks, &init, &taps, &calls, Some(h));
            assert_eq!((bits(&hs), hy.iter().map(|v| bits(v)).collect::<Vec<_>>()), (bits(&gs), gy.iter().map(|v| bits(v)).collect::<Vec<_>>()), "conv ch={ch}: hint {h}");
        }
        for (i, (c, g)) in cy.iter().zip(&gy).enumerate() {
            assert!(c.iter().all(|v| v.is_finite()));
            assert_eq!(bits(g), bits(c), "conv ch={ch} call {i}: y");
        }
        assert_eq!(bits(&gs), bits(&cs), "conv ch={ch}: state pool after all calls");
        assert_ne!(bits(&gs), bits(&init), "the state moved");
        println!("conv ch={ch}: {} calls, outputs and states bit-identical", calls.len());
    }
}
