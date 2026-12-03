//! Inkling-2 glue kernels against stale state: before every device call the
//! registers of every SM are filled with NaN (`poison_registers_for_tests`),
//! every input sits between NaN guards and every output starts as NaN. A
//! kernel that reads a register, a shared word or a byte it should not, or
//! leaves an output element unwritten, produces NaN here. Awkward widths
//! (not multiples of 32 / 64 / 128 elements) leave lanes and warps without
//! work, which is where such reads hide.
#[path = "ink_common/mod.rs"]
mod ink;
#[path = "ink_poison_ops/mod.rs"]
mod ops;
use ops::PoisonCtl;

use decodrs_gpu::host::{bf16_to_f32, f32_to_bf16, Rng};
use decodrs_gpu::ink::{InkDense, InkMix, InkRouter, InklingOps};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::DType;
use ink::{assert_rel, get, get_u32, Bufs};

/// Poison the device before a call (the CPU backend: nothing).
trait Poison: InklingOps {
    fn poison(&mut self) {}
}
impl Poison for decodrs_gpu::cpu::CpuBackend {}
impl Poison for NvBackend {
    fn poison(&mut self) {
        self.poison_registers_for_tests().unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
fn mix<B: Poison>(be: &mut B, n: usize, states: &[Vec<f32>], query: &[f32], n_q: usize, post: Option<&[Vec<f32>]>, r: usize) -> Vec<f32> {
    let mut b = Bufs::default();
    let sv: Vec<_> = states.iter().map(|s| b.guarded(be, &s[..r * n])).collect();
    let pv: Option<Vec<_>> = post.map(|p| p.iter().map(|w| b.guarded(be, w)).collect());
    let a = InkMix { n_rows: r, n, states: &sv, query: b.guarded(be, query), n_q, out: b.nan_out(be, r * n_q * n), eps: 1e-6, post: pv.as_deref(), post_eps: 1e-6 };
    be.poison();
    be.ink_mix(&a).unwrap();
    let y = get(be, a.out, r * n_q * n);
    b.free(be);
    y
}

#[test]
fn ink_mix_poisoned() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(31);
    let mut cases = 0;
    for n in [4usize, 8, 36, 100, 124, 128, 132, 260, 516, 1000, 2052, 2304, 2560] {
        for (ns, n_q, post) in [(1usize, 1usize, false), (3, 2, true), (5, 3, true), (8, 4, false), (2, 4, true), (8, 1, true)] {
            for r in [1usize, 3, 17] {
                let states: Vec<Vec<f32>> = (0..ns).map(|i| rng.normals(r * n, 0.5 + i as f32)).collect();
                let query = rng.normals(n_q * n, 0.3);
                let post_w: Option<Vec<Vec<f32>>> = post.then(|| (0..n_q).map(|_| rng.normals(n, 0.2).iter().map(|v| 1.0 + v).collect()).collect());
                let want = mix(&mut cpu, n, &states, &query, n_q, post_w.as_deref(), r);
                let got = mix(&mut nv, n, &states, &query, n_q, post_w.as_deref(), r);
                assert_rel(&format!("poisoned mix n={n} ns={ns} nq={n_q} post={post} r={r}"), &got, &want, 4e-6);
                cases += 1;
            }
        }
    }
    println!("{cases} poisoned mix cases");
}

fn small<B: Poison>(be: &mut B, shapes: &[(usize, usize, DType)], ws: &[Vec<f32>], xs: &[Vec<f32>], r: usize) -> Vec<f32> {
    let mut b = Bufs::default();
    let ops: Vec<InkDense> = shapes
        .iter()
        .enumerate()
        .map(|(j, &(rows, cols, dtype))| {
            let w = match dtype {
                DType::BF16 => b.bytes(be, &ws[j].iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect::<Vec<u8>>()),
                _ => b.guarded(be, &ws[j]),
            };
            InkDense { w, dtype, rows, cols, x: b.guarded(be, &xs[j][..r * cols]), y: b.nan_out(be, r * rows) }
        })
        .collect();
    be.poison();
    be.ink_linear_small(&ops, r).unwrap();
    let y = ops.iter().flat_map(|o| get(be, o.y, r * o.rows)).collect();
    b.free(be);
    y
}

#[test]
fn ink_linear_small_and_router_poisoned() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(37);
    let shapes = [(7usize, 12usize, DType::F32), (5, 36, DType::BF16), (24, 2304, DType::BF16), (33, 260, DType::F32), (64, 4608, DType::F32)];
    let ws: Vec<Vec<f32>> = shapes.iter().map(|&(r, c, _)| rng.normals(r * c, 0.05).iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect()).collect();
    for r in [1usize, 3, 17, 33] {
        let xs: Vec<Vec<f32>> = shapes.iter().map(|&(_, c, _)| rng.normals(r * c, 1.0)).collect();
        let (want, got) = (small(&mut cpu, &shapes, &ws, &xs, r), small(&mut nv, &shapes, &ws, &xs, r));
        assert!(got.iter().all(|v| v.is_finite()), "poisoned linear_small r={r}: non-finite output");
        assert_rel(&format!("poisoned linear_small r={r}"), &got, &want, 1e-4);
        // router: 100 and 128 experts, 36 and 2304 columns
        for (n_exp, cols, k) in [(100usize, 36usize, 8usize), (128, 2304, 8), (37, 260, 5)] {
            let (w, x, bias) = (rng.normals(n_exp * cols, 0.05), rng.normals(r * cols, 1.0), rng.normals(n_exp, 0.01));
            let mut out = Vec::new();
            for dev in 0..2 {
                let be: &mut dyn PoisonDyn = if dev == 0 { &mut cpu } else { &mut nv };
                out.push(be.route(&x, &w, &bias, r, cols, n_exp, k));
            }
            assert_eq!(out[1].0, out[0].0, "poisoned router n_exp={n_exp} cols={cols} r={r}: ids");
            assert!(out[1].1.iter().all(|v| v.is_finite()), "poisoned router: non-finite weight");
            assert_rel(&format!("poisoned router n_exp={n_exp} r={r}"), &out[1].1, &out[0].1, 1e-5);
        }
    }
}

/// Object-safe runner of the router on either backend.
trait PoisonDyn {
    #[allow(clippy::too_many_arguments)]
    fn route(&mut self, x: &[f32], w: &[f32], bias: &[f32], r: usize, cols: usize, n_exp: usize, k: usize) -> (Vec<u32>, Vec<f32>);
}
impl<B: Poison> PoisonDyn for B {
    fn route(&mut self, x: &[f32], w: &[f32], bias: &[f32], r: usize, cols: usize, n_exp: usize, k: usize) -> (Vec<u32>, Vec<f32>) {
        let mut b = Bufs::default();
        let a = InkRouter { n_rows: r, x: b.guarded(self, x), w: b.guarded(self, w), bias: Some(b.guarded(self, bias)), cols, n_exp, k, scale: 8.0, ids: b.u32(self, &vec![u32::MAX; r * k]), wts: b.nan_out(self, r * k) };
        self.poison();
        self.ink_router(&a).unwrap();
        let out = (get_u32(self, a.ids, r * k), get(self, a.wts, r * k));
        b.free(self);
        out
    }
}

#[test]
fn ink_control_conv_elementwise_poisoned() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(41);
    for r in [1usize, 3, 17, 33] {
        // control: an awkward width / rank / stride and the model's, two per call
        for (n, rank, cs, ms) in [(96usize, 8usize, 100usize, 96usize), (2304, 64, 2304, 4 * 2304), (36, 4, 40, 36)] {
            let cur = rng.normals(r * cs, 2.0);
            let msgs: Vec<Vec<f32>> = (0..2).map(|_| rng.normals(r * ms, 1.0)).collect();
            let ws: Vec<[Vec<f32>; 3]> = (0..2).map(|_| [rng.normals(rank * 2 * n, 0.03), rng.normals(n * rank, 0.2), rng.normals(n * rank, 0.2)]).collect();
            let post = rng.normals(n, 0.2).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
            let mut outs = Vec::new();
            for dev in 0..2 {
                let be: &mut dyn PoisonCtl = if dev == 0 { &mut cpu } else { &mut nv };
                outs.push(be.controls(&cur, cs, &msgs, ms, &ws, &post, n, rank, r));
            }
            assert!(outs[1].iter().all(|v| v.is_finite()), "poisoned control n={n} r={r}: non-finite");
            assert_rel(&format!("poisoned control n={n} r={r}"), &outs[1], &outs[0], 4e-6);
        }
        // conv: 3 sequences, plain and MoE input, widths 36 and 260
        for (ch, k) in [(36usize, 0usize), (260, 8), (2304, 8)] {
            let spans = [(5usize, 1usize), (0, r), (9, 2)];
            let rows: usize = spans.iter().map(|s| s.1).sum();
            let x = rng.normals(rows * k.max(1) * ch, 1.0);
            let w = rng.normals(rows * k.max(1), 0.3);
            let (taps, res) = (rng.normals(ch * 4, 0.5), rng.normals(rows * ch, 1.0));
            let state = rng.normals(3 * 3 * ch, 1.0);
            let mut outs = Vec::new();
            for dev in 0..2 {
                let be: &mut dyn PoisonCtl = if dev == 0 { &mut cpu } else { &mut nv };
                outs.push(be.conv(&spans, &x, &w, k, &taps, &res, &state, ch));
            }
            assert_eq!(outs[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), outs[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "poisoned conv ch={ch} k={k} r={r}");
        }
        // soft-cap with a padded stride, situ on an odd width
        let x = rng.normals(r * 1024, 40.0);
        let gu = rng.normals(r * 8 * 2 * 36, 6.0);
        let mut outs = Vec::new();
        for dev in 0..2 {
            let be: &mut dyn PoisonCtl = if dev == 0 { &mut cpu } else { &mut nv };
            outs.push(be.elementwise(&x, &gu, r));
        }
        assert!(outs[1].iter().all(|v| v.is_finite()), "poisoned softcap/situ r={r}: non-finite");
        assert_rel(&format!("poisoned softcap/situ r={r}"), &outs[1], &outs[0], 4e-6);
    }
}
