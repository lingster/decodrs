//! `q4_mix_q` on the device with the glue in the products' epilogues
//! (kernels/qhc_mv.ptx: `q4_hc_lo` after the down / inject products,
//! `q4_hc_post` after the up product) against its definition
//! `mix_q_composed` on the same device, bit for bit: Qwen4-35B-A3B's
//! formats (Q8_0 down / inject with Q6_K up, and the Q5_K layer), with and
//! without the combine and the inject product, 1 to 30 rows (the epilogues
//! where the few-row kernels serve, the composition beyond), registers
//! poisoned and outputs NaN before every fused call. Also a shape the
//! epilogues do not take (a Q4_K up), which must fall back.
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use q4::hc::{run_mix_q_as, MixQW, HC};
use q4::OutIn;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn case(nv: &mut NvBackend, rng: &mut Rng, n: usize, rank: usize, fmts: [QFmt; 3], rs: &[usize]) {
    let w = HC * n;
    let rmax = *rs.iter().max().unwrap();
    let res = rng.normals(rmax * w, 1.0);
    let norm: Vec<f32> = rng.normals(w, 0.2).iter().map(|v| 0.02 * (1.0 + v)).collect();
    let src = rng.normals(rmax * n, 0.5);
    let inj = rng.normals(rmax * HC, 1.5);
    let down = random_matrix(fmts[0], rng, rank, w, 1);
    let inject = random_matrix(fmts[1], rng, HC, w, 1);
    let up = random_matrix(fmts[2], rng, w, rank, 1);
    for (with_inj, with_add) in [(true, true), (true, false), (false, false)] {
        let wq = MixQW { n, rank, down: (fmts[0], &down), inject: with_inj.then_some((fmts[1], &inject[..])), up: (fmts[2], &up) };
        let add = with_add.then(|| (OutIn::Plain(&src), &inj[..]));
        for &r in rs {
            let what = format!("{fmts:?} n={n} rank={rank} inject={with_inj} add={with_add} r={r}");
            let l0 = nv.launch_count();
            let want = run_mix_q_as(nv, &wq, r, &res, add.as_ref(), &norm, false, true);
            let l1 = nv.launch_count();
            let got = run_mix_q_as(nv, &wq, r, &res, add.as_ref(), &norm, true, false);
            let l2 = nv.launch_count();
            assert!(want.1.iter().all(|v| v.is_finite()), "{what}: composed cur not finite");
            assert_eq!(bits(&got.0), bits(&want.0), "{what}: res");
            assert_eq!(bits(&got.1), bits(&want.1), "{what}: cur");
            assert_eq!(bits(&got.2), bits(&want.2), "{what}: inj");
            // the fused call's launches without the poisoning's
            let p0 = nv.launch_count();
            nv.poison_registers_for_tests().unwrap();
            let fused = (l2 - l1) - (nv.launch_count() - p0);
            eprintln!("{what}: launches {} -> {fused}", l1 - l0);
            // the lo epilogue below 24 rows (two launches fewer with the
            // post epilogue too: Q8_0 up stays on Mv below 24 rows; Q6_K / Q5_K
            // below 8 rows from 8192 matrix rows, else below 24)
            let post_lim = if fmts[2] == QFmt::Q8_0 || 4 * n < 8192 { 24 } else { 8 };
            let both = r < post_lim && fmts[2] != QFmt::Q4K;
            if r < 24 {
                assert_eq!(fused, l1 - l0 - if both { 2 } else { 1 }, "{what}: launches");
            }
        }
    }
}

#[test]
fn q4_mix_q_epilogues_equal_the_composition() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(611);
    let rs = [1usize, 2, 3, 5, 7, 8, 17, 23, 30];
    // Qwen4-35B-A3B: 40 layers Q8_0 / Q6_K (UD-IQ4_XS), Q8_0 / Q8_0 (NVFP4), one Q5_K
    case(&mut nv, &mut rng, 2048, 256, [QFmt::Q8_0, QFmt::Q8_0, QFmt::Q6K], &rs);
    case(&mut nv, &mut rng, 2048, 256, [QFmt::Q8_0, QFmt::Q8_0, QFmt::Q8_0], &rs);
    case(&mut nv, &mut rng, 2048, 256, [QFmt::Q5K, QFmt::Q5K, QFmt::Q5K], &rs);
    // awkward: few channels, one group per stream tile
    case(&mut nv, &mut rng, 64, 256, [QFmt::Q8_0, QFmt::Q8_0, QFmt::Q6K], &[1, 3, 9]);
    // an up format without a post entry (Q4_K): lo fused, the rest composed
    case(&mut nv, &mut rng, 2048, 256, [QFmt::Q8_0, QFmt::Q8_0, QFmt::Q4K], &[1, 4]);
}
