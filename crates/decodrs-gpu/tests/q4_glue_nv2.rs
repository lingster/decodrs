//! The Qwen3.8 glue ops through the two-card backend: parameters loaded with
//! `q4_load_dense` on card 1 and then card 0 (`place_hint`), activations
//! written on the host, each op on the card of its parameters. Both cards
//! (same architecture) must give the same bits, close to `CpuBackend`; the
//! n-gram history pool follows the op to the card. Skipped without two
//! NVIDIA devices.
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::{Backend, DType, View};
use q4::{assert_rel, bf, bits, run_mix, run_ple, run_router, Bufs, MixCase, OutIn, PleCall, PleW, Q4Be, RouterCase};


impl Q4Be for Nv2Backend {
    fn param_f32(&mut self, b: &mut Bufs, v: &[f32]) -> View {
        self.param_bytes(b, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    fn param_bytes(&mut self, b: &mut Bufs, v: &[u8]) -> View {
        let buf = self.q4_load_dense(v).unwrap();
        b.0.push(buf);
        buf.into()
    }
}

#[test]
fn q4_glue_ops_run_on_the_card_of_their_parameters() {
    let Some(mut nv) = Nv2Backend::try_new() else {
        eprintln!("two NVIDIA devices needed: skipped");
        return;
    };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(501);
    let (n, rank, r) = (2560usize, 320usize, 5usize);
    let w = 4 * n;
    let res = rng.normals(r * w, 1.0);
    let norm: Vec<f32> = rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect();
    let (down, up, inject) = (bf(rng.normals(rank * w, 0.01)), bf(rng.normals(w * rank, 0.1)), bf(rng.normals(4 * w, 0.01)));
    let (src, wts, shared, sgate, inj) = (rng.normals(r * 10 * n, 0.5), rng.normals(r * 10, 0.1), rng.normals(r * n, 0.5), rng.normals(r, 0.3), rng.normals(r * 4, 1.0));
    let mix = |r| MixCase {
        n,
        rank,
        r,
        dtype: DType::BF16,
        res: &res,
        add: Some((OutIn::Moe { src: &src, wts: &wts, k: 10, shared: &shared, sgate: &sgate }, &inj[..])),
        norm: &norm,
        down: &down,
        up: &up,
        inject: Some(&inject),
        inj_in_place: true,
    };
    let (rw, rs) = (bf(rng.normals(512 * n, 0.02)), bf(rng.normals(n, 0.02)));
    let x = rng.normals(r * n, 1.0);
    let router = |r| RouterCase { r, cols: n, ne: 512, k: 10, dtype: DType::BF16, x: &x, w: &rw, shared: &rs };
    let norms: Vec<Vec<f32>> = (0..3).map(|_| rng.normals(w, 0.2).iter().map(|v| 1.0 + v).collect()).collect();
    let taps = rng.normals(w * 4, 0.5);
    let wt = PleW { n, norms: [&norms[0], &norms[1], &norms[2]], taps: &taps };
    let init = rng.normals(2 * q4::ple_block_floats(n), 1.0);
    let seqs = [(1usize, 3usize, 2usize), (0, 0, 3)];
    let (kr, v, pres) = (rng.normals(r * w, 1.5), rng.normals(r * n, 1.0), rng.normals(r * w, 1.0));
    let ple_add = || Some((OutIn::Moe { src: &src[..r * 10 * n], wts: &wts, k: 10, shared: &shared, sgate: &sgate }, &inj[..]));
    let calls = [PleCall { seqs: &seqs, add: ple_add(), key_raw: &kr, value: &v, res: &pres }];
    let want = (run_mix(&mut cpu, &mix(r), false), run_router(&mut cpu, &router(r), false), run_ple(&mut cpu, &wt, &[1, 0], &init, &calls, false));
    let mut got = Vec::new();
    for card in [1usize, 0] {
        nv.place_hint(card, 2).unwrap();
        got.push((run_mix(&mut nv, &mix(r), false), run_router(&mut nv, &router(r), false), run_ple(&mut nv, &wt, &[1, 0], &init, &calls, false)));
    }
    for (i, g) in got.iter().enumerate() {
        let what = format!("nv2 card {}", 1 - i);
        assert_rel(&format!("{what} mix res"), &g.0 .0, &want.0 .0, 1e-6);
        assert_rel(&format!("{what} mix cur"), &g.0 .1, &want.0 .1, q4::mix_tol());
        assert_rel(&format!("{what} mix inj"), &g.0 .2, &want.0 .2, q4::mix_tol());
        assert_eq!(g.1 .0, want.1 .0, "{what} router ids");
        assert_rel(&format!("{what} router wts"), &g.1 .1, &want.1 .1, 2e-6);
        assert_rel(&format!("{what} ple res"), &g.2 .0[0], &want.2 .0[0], 2e-6);
        assert_rel(&format!("{what} ple history"), &g.2 .1, &want.2 .1, 2e-6);
    }
    let (a, b) = (&got[0], &got[1]);
    assert_eq!(bits(&a.0 .1), bits(&b.0 .1), "mix cur: cards differ");
    assert_eq!(bits(&a.1 .1), bits(&b.1 .1), "router wts: cards differ");
    assert_eq!(bits(&a.2 .0[0]), bits(&b.2 .0[0]), "ple res: cards differ");
    assert_eq!(bits(&a.2 .1), bits(&b.2 .1), "ple history: cards differ");
}
