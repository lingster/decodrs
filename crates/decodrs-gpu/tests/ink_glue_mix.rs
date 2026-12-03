//! Inkling-2 depth mix and loop controller on the device against
//! `CpuBackend`, at the real width and an awkward one, with and without
//! post norms, strided controller inputs; a row alone gives the same bits.
#[path = "ink_common/mod.rs"]
mod ink;

use decodrs_gpu::host::Rng;
use decodrs_gpu::ink::{InkControl, InkMix, InklingOps};
use ink::{assert_rel, bits, get, Bufs, RS};

struct MixCase {
    n: usize,
    states: Vec<Vec<f32>>,
    query: Vec<f32>,
    n_q: usize,
    post: Option<Vec<Vec<f32>>>,
}

fn mix<B: InklingOps>(be: &mut B, c: &MixCase, r: usize, first: usize) -> Vec<f32> {
    let n = c.n;
    let mut b = Bufs::default();
    let states: Vec<_> = c.states.iter().map(|s| b.f32(be, &s[first * n..(first + r) * n])).collect();
    let post: Option<Vec<_>> = c.post.as_ref().map(|p| p.iter().map(|w| b.f32(be, w)).collect());
    let a = InkMix {
        n_rows: r,
        n,
        states: &states,
        query: b.f32(be, &c.query),
        n_q: c.n_q,
        out: b.zeros(be, r * c.n_q * n),
        eps: 1e-6,
        post: post.as_deref(),
        post_eps: 9.999_999_7e-7,
    };
    be.ink_mix(&a).unwrap();
    let y = get(be, a.out, r * c.n_q * n);
    b.free(be);
    y
}

#[test]
fn ink_mix_matches_cpu() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(13);
    let rmax = 257;
    for (n, ns, n_q, post) in [(2304usize, 2usize, 1usize, true), (2304, 5, 3, true), (2304, 8, 4, false), (2304, 1, 1, false), (100, 3, 2, true), (2560, 8, 4, true)] {
        // states of different scales, as residual blocks are
        let states: Vec<Vec<f32>> = (0..ns).map(|i| rng.normals(rmax * n, 0.5 + i as f32)).collect();
        let c = MixCase {
            n,
            states,
            query: rng.normals(n_q * n, 0.3),
            n_q,
            post: post.then(|| (0..n_q).map(|_| rng.normals(n, 1.0).iter().map(|v| 1.0 + 0.2 * v).collect()).collect()),
        };
        for &r in RS {
            let want = mix(&mut cpu, &c, r, 0);
            let got = mix(&mut nv, &c, r, 0);
            assert_rel(&format!("mix n={n} ns={ns} nq={n_q} post={post} r={r}"), &got, &want, 2e-6);
            let t = r - 1;
            // query-major output: row t of plane q at (q r + t) n
            let row: Vec<f32> = (0..n_q).flat_map(|q| got[(q * r + t) * n..(q * r + t + 1) * n].to_vec()).collect();
            assert_eq!(bits(&mix(&mut nv, &c, 1, t)), bits(&row), "mix row {t} alone");
        }
    }
}

struct CtrlCase {
    n: usize,
    rank: usize,
    cur: Vec<f32>,
    cur_stride: usize,
    msg: Vec<f32>,
    msg_stride: usize,
    w: [Vec<f32>; 3],
    post: Option<Vec<f32>>,
}

/// One `ink_control` call of `cs` (each from row `first`, `r` rows); the outputs.
fn controls<B: InklingOps>(be: &mut B, cs: &[&CtrlCase], r: usize, first: usize) -> Vec<Vec<f32>> {
    let mut b = Bufs::default();
    let a: Vec<InkControl> = cs
        .iter()
        .map(|c| InkControl {
            n_rows: r,
            n: c.n,
            rank: c.rank,
            cur: b.f32(be, &c.cur[first * c.cur_stride..]),
            cur_stride: c.cur_stride,
            msg: b.f32(be, &c.msg[first * c.msg_stride..]),
            msg_stride: c.msg_stride,
            down: b.f32(be, &c.w[0]),
            gain: b.f32(be, &c.w[1]),
            forget: b.f32(be, &c.w[2]),
            out: b.zeros(be, r * c.n),
            eps: 1e-6,
            post: c.post.as_ref().map(|p| b.f32(be, p)),
            post_eps: 9.999_999_7e-7,
        })
        .collect();
    be.ink_control(&a).unwrap();
    let y = a.iter().map(|c| get(be, c.out, r * c.n)).collect();
    b.free(be);
    y
}

fn control<B: InklingOps>(be: &mut B, c: &CtrlCase, r: usize, first: usize) -> Vec<f32> {
    controls(be, &[c], r, first).remove(0)
}

fn ctrl_case(rng: &mut Rng, rmax: usize, n: usize, rank: usize, cs: usize, ms: usize, post: bool) -> CtrlCase {
    CtrlCase {
        n,
        rank,
        cur: rng.normals(rmax * cs, 2.0),
        cur_stride: cs,
        msg: rng.normals(rmax * ms, 1.0),
        msg_stride: ms,
        w: [rng.normals(rank * 2 * n, 0.03), rng.normals(n * rank, 0.2), rng.normals(n * rank, 0.2)],
        post: post.then(|| rng.normals(n, 0.2).iter().map(|v| 1.0 + v).collect()),
    }
}

/// Several controllers in one call (q, k, v, ffn of a visit; the device
/// takes 3 per launch pair, so 5 makes two groups, and a sixth of another
/// width a third): each the bits of a call of its own.
#[test]
fn ink_control_many_equal_single_calls() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(23);
    let rmax = 257;
    let n = 2304;
    let mut cases: Vec<CtrlCase> = (0..5).map(|j| ctrl_case(&mut rng, rmax, n, 64, n, if j % 2 == 0 { 4 * n } else { n }, j != 3)).collect();
    cases.push(ctrl_case(&mut rng, rmax, 96, 8, 100, 96, true));
    let refs: Vec<&CtrlCase> = cases.iter().collect();
    for &r in RS {
        let got = controls(&mut nv, &refs, r, 0);
        let want = controls(&mut cpu, &refs, r, 0);
        for (j, c) in cases.iter().enumerate() {
            assert_eq!(bits(&got[j]), bits(&control(&mut nv, c, r, 0)), "controller {j} of {} at r={r}", cases.len());
            assert_rel(&format!("control many {j} r={r}"), &got[j], &want[j], 4e-6);
        }
    }
}

#[test]
fn ink_control_matches_cpu() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(17);
    let rmax = 257;
    // (n, rank, cur stride, msg stride, post): the model's (msg = one of the
    // 4 messages of a [R][4][n] mix output), contiguous, and a small one
    for (n, rank, cs, ms, post) in [(2304usize, 64usize, 2304usize, 4 * 2304usize, true), (2304, 64, 2304, 2304, false), (96, 8, 100, 96, true)] {
        let c = ctrl_case(&mut rng, rmax, n, rank, cs, ms, post);
        for &r in RS {
            let want = control(&mut cpu, &c, r, 0);
            let got = control(&mut nv, &c, r, 0);
            assert_rel(&format!("control n={n} rank={rank} post={post} r={r}"), &got, &want, 4e-6);
            let t = r - 1;
            assert_eq!(bits(&control(&mut nv, &c, 1, t)), bits(&got[t * n..(t + 1) * n]), "control row {t} alone");
        }
    }
}
