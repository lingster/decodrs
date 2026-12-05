//! `Backend::linear_q_moe`: a MoE layer's shared expert riding in its routed
//! experts' two launches (kernels/ride_mv.ptx) against the three calls it
//! replaces (`linear_q_moe_unfused`) on the same device, bit for bit, for
//! the general build's shapes (Q2_0 routed experts, a shared expert in any
//! two formats plus a third for its down product), Qwen4-35B-A3B's (IQ4_XS
//! routed gate/up, Q4_K routed down, a Q8_0 shared expert) and awkward ones
//! (few groups, a shared width other than the routed one, experts shared by
//! many pairs). The fused call runs with poisoned registers and NaN outputs;
//! it must take two launches at one or two rows (five with the int8
//! roundings beyond), and from the tensor-core row counts on it takes the
//! three calls.
mod common;
use common::qfmt::{route, x_for};
use common::qmat::same_bits;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{linear_q_moe_unfused, Backend, Buf, QMat, QMoe};

/// Routed gate/up and down formats, the shared gate / up / down formats,
/// cols, routed and shared widths, experts, experts per row.
struct Shape {
    glu: QFmt,
    down: QFmt,
    sh: [QFmt; 3],
    cols: usize,
    nff: usize,
    nsh: usize,
    n_mat: usize,
    k: usize,
}

const SHAPES: &[Shape] = &[
    // the general build (its first, second and a Q8_0 shared down)
    Shape { glu: QFmt::Q2_0, down: QFmt::Q2_0, sh: [QFmt::Q3K, QFmt::Q2_0, QFmt::Q4_0], cols: 2560, nff: 640, nsh: 640, n_mat: 40, k: 10 },
    Shape { glu: QFmt::Q2_0, down: QFmt::Q2_0, sh: [QFmt::Q2_0, QFmt::Q3K, QFmt::Iq4Nl], cols: 2560, nff: 640, nsh: 640, n_mat: 40, k: 10 },
    Shape { glu: QFmt::Q2_0, down: QFmt::Q2_0, sh: [QFmt::Q3K, QFmt::Q5K, QFmt::Q8_0], cols: 2560, nff: 640, nsh: 640, n_mat: 40, k: 10 },
    Shape { glu: QFmt::Q2_0, down: QFmt::Q2_0, sh: [QFmt::Iq4Xs, QFmt::Q4K, QFmt::Q5_0], cols: 2560, nff: 640, nsh: 640, n_mat: 40, k: 10 },
    Shape { glu: QFmt::Q2_0, down: QFmt::Q2_0, sh: [QFmt::Q6K, QFmt::Q2_0, QFmt::Q2_0], cols: 2560, nff: 640, nsh: 640, n_mat: 40, k: 10 },
    // Qwen4-35B-A3B
    Shape { glu: QFmt::Iq4Xs, down: QFmt::Q4K, sh: [QFmt::Q8_0, QFmt::Q8_0, QFmt::Q8_0], cols: 2048, nff: 512, nsh: 512, n_mat: 32, k: 8 },
    // Qwen4-35B-A3B NVFP4 (with per-expert output scales)
    Shape { glu: QFmt::Nvfp4, down: QFmt::Nvfp4, sh: [QFmt::Q8_0, QFmt::Q8_0, QFmt::Q8_0], cols: 2048, nff: 512, nsh: 512, n_mat: 32, k: 8 },
    // awkward: few groups, shared width != routed, many pairs per expert
    Shape { glu: QFmt::Q4K, down: QFmt::Iq4Xs, sh: [QFmt::Q8_0, QFmt::Q6K, QFmt::Q5_0], cols: 768, nff: 256, nsh: 384, n_mat: 5, k: 3 },
    Shape { glu: QFmt::Q2_0, down: QFmt::Q4K, sh: [QFmt::Q4_0, QFmt::Iq4Nl, QFmt::Q2_0], cols: 384, nff: 256, nsh: 128, n_mat: 3, k: 2 },
];

fn nan_buf(nv: &mut NvBackend, n: usize) -> Buf {
    nv.alloc_f32(&vec![f32::NAN; n]).unwrap()
}

/// (act, y, sh_y) of one call (fused or the three calls), outputs NaN first.
fn run(nv: &mut NvBackend, m: &QMoe, fused: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>, u64) {
    let (n, np) = (m.n_rows, m.n_rows * m.k);
    let outs = [np * m.glu.rows / 2, np * m.down.rows, 2 * n * m.sh_gate.rows, n * m.sh_down.rows];
    let b: Vec<Buf> = outs.iter().map(|&len| nan_buf(nv, len)).collect();
    let c = QMoe { act: b[0].into(), y: b[1].into(), sh_gu: b[2].into(), sh_y: b[3].into(), ..*m };
    if fused {
        nv.poison_registers_for_tests().unwrap();
    }
    let l0 = nv.launch_count();
    if fused {
        nv.linear_q_moe(&c).unwrap();
    } else {
        linear_q_moe_unfused(nv, &c).unwrap();
    }
    let launches = nv.launch_count() - l0;
    let r = (nv.download_f32(c.act, outs[0]).unwrap(), nv.download_f32(c.y, outs[1]).unwrap(), nv.download_f32(c.sh_y, outs[3]).unwrap(), launches);
    for x in b {
        nv.free(x).unwrap();
    }
    r
}

fn load(nv: &mut NvBackend, rng: &mut Rng, s: &Shape) -> (QMat, QMat, [QMat; 3]) {
    let (gate, up) = (random_matrix(s.glu, rng, s.nff, s.cols, s.n_mat), random_matrix(s.glu, rng, s.nff, s.cols, s.n_mat));
    let sc = (s.glu == QFmt::Nvfp4).then(|| (0..s.n_mat).map(|i| 0.0002 + (i as f32) * 1.1e-5).collect::<Vec<f32>>());
    let sc_d = (s.down == QFmt::Nvfp4).then(|| (0..s.n_mat).map(|i| 0.0003 + (i as f32) * 1.3e-5).collect::<Vec<f32>>());
    let glu = nv.load_qmat_glu_scaled(s.glu, &gate, &up, s.nff, s.cols, s.n_mat, sc.as_deref()).unwrap();
    let down = nv.load_qmat(s.down, &random_matrix(s.down, rng, s.cols, s.nff, s.n_mat), s.cols, s.nff, s.n_mat, sc_d.as_deref()).unwrap();
    let shape = [(s.nsh, s.cols), (s.nsh, s.cols), (s.cols, s.nsh)];
    let sh = [0, 1, 2].map(|i| {
        let (r, c) = shape[i];
        nv.load_qmat(s.sh[i], &random_matrix(s.sh[i], rng, r, c, 1), r, c, 1, None).unwrap()
    });
    (glu, down, sh)
}

#[test]
fn shared_expert_rides_bit_identical() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(83);
    let mut rode = 0;
    for s in SHAPES {
        let (glu, down, [sh_gate, sh_up, sh_down]) = load(&mut nv, &mut rng, s);
        for n in [1usize, 2, 3, 8, 17, 23, 40] {
            let x = x_for(&mut rng, n, s.cols);
            let bx = nv.alloc_f32(&x).unwrap();
            let ids = route(&mut rng, n, s.k, s.n_mat);
            let bi = nv.alloc(ids.len() * 4).unwrap();
            nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let z = bx.into();
            let m = QMoe { glu, down, sh_gate, sh_up, sh_down, x: z, ids: bi.into(), k: s.k, act: z, y: z, sh_gu: z, sh_y: z, n_rows: n };
            let what = format!("{:?}/{:?} shared {:?} {}x{} nff {} nsh {} n={n}", s.glu, s.down, s.sh, s.n_mat, s.cols, s.nff, s.nsh);
            let (a0, y0, s0, l0) = run(&mut nv, &m, false);
            assert!(a0.iter().chain(&y0).chain(&s0).all(|v| v.is_finite()), "{what}: non-finite unfused");
            let (a1, y1, s1, l1) = run(&mut nv, &m, true);
            same_bits(&format!("{what} routed act"), &a1, &a0);
            same_bits(&format!("{what} routed down"), &y1, &y0);
            same_bits(&format!("{what} shared"), &s1, &s0);
            // two launches (+ the roundings of x, act and the pair past two rows)
            match n {
                1 | 2 => assert_eq!(l1, 2, "{what}: launches (unfused {l0})"),
                3..=23 => assert_eq!(l1, 5, "{what}: launches (unfused {l0})"),
                _ => assert_eq!(l1, l0, "{what}: the three calls"),
            }
            rode += (n <= 23) as usize;
            for b in [bx, bi] {
                nv.free(b).unwrap();
            }
        }
        for w in [glu, down, sh_gate, sh_up, sh_down] {
            nv.free(w.buf).unwrap();
            if let Some(sc) = w.scale {
                nv.free(sc).unwrap();
            }
        }
    }
    println!("{rode} fused cases");
}
