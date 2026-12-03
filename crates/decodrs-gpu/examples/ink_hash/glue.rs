//! The glue ops of `InklingOps` (router, situ, linear_small, mix, control
//! single and slice form, conv plain and MoE-weighted, softcap) for
//! `ink_hash`, at the model's width.
use super::{Bufs, Out, ROWS};
use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::ink::{ConvIn, ConvState, InkControl, InkConv, InkDense, InkMix, InkRouter, InkRows, InklingOps};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{DType, View};

const N: usize = 2304;
const NFF: usize = 1152;
const K: usize = 8;

/// The sequences of a pass of `r` rows: (first position, rows).
pub fn spans(r: usize) -> Vec<(usize, usize)> {
    match r {
        1 => vec![(1000, 1)],
        8 => (0..8).map(|i| (300 + 97 * i, 1)).collect(),
        17 => std::iter::once((2000, 9)).chain((0..8).map(|i| (10 + 501 * i, 1))).collect(),
        _ => vec![(4000, r - 3), (10, 1), (20, 1), (8190, 1)],
    }
}

pub fn rows(nv: &mut NvBackend, b: &mut Bufs, r: usize) -> InkRows {
    let sp = spans(r);
    let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
    for (s, &(p0, n)) in sp.iter().enumerate() {
        span.extend([pos.len() as u32, n as u32]);
        pos.extend((0..n).map(|i| (p0 + i) as u32));
        seq.extend((0..n).map(|_| s as u32));
    }
    let max_kv = sp.iter().map(|s| s.0 + s.1).max().unwrap();
    let max_seq_rows = sp.iter().map(|s| s.1).max().unwrap();
    InkRows { n_rows: r, n_seqs: sp.len(), pos: b.u32(nv, &pos), seq: b.u32(nv, &seq), span: b.u32(nv, &span), max_kv, max_seq_rows }
}

struct C<'a> {
    nv: &'a mut NvBackend,
    rng: Rng,
    b: Bufs,
}

impl C<'_> {
    fn f(&mut self, n: usize, scale: f32) -> View {
        let v = self.rng.normals(n.max(1), scale);
        self.b.f32(self.nv, &v)
    }
    fn bf16(&mut self, n: usize) -> View {
        let v: Vec<u8> = self.rng.normals(n, 0.05).iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
        self.b.bytes(self.nv, &v)
    }
}

fn case(nv: &mut NvBackend, out: &Out, name: &str, r: usize, f: impl FnOnce(&mut C) -> Vec<(&'static str, View, usize)>) {
    let full = format!("{name}/r{r}");
    if !out.wanted(&full) {
        return;
    }
    let seed = super::fnv(full.as_bytes());
    let mut c = C { nv, rng: Rng(seed | 1), b: Bufs(Vec::new()) };
    let outs = f(&mut c);
    let C { nv, b, .. } = c;
    for (o, v, bytes) in outs {
        out.put(nv, &format!("{full}/{o}"), v, bytes);
    }
    b.free(nv);
}

pub fn run(nv: &mut NvBackend, out: &Out) {
    for r in ROWS {
        case(nv, out, "softcap", r.min(17), |c| {
            let (x, y) = (c.f(r.min(17) * 201_024, 20.0), c.f(r.min(17) * 200_058, 1.0));
            c.nv.ink_softcap(x, 201_024, y, r.min(17), 200_058, 30.0).unwrap();
            vec![("y", y, r.min(17) * 200_058 * 4)]
        });
        case(nv, out, "situ", r, |c| {
            let (gu, y) = (c.f(r * K * 2 * NFF, 3.0), c.f(r * K * NFF, 1.0));
            c.nv.ink_situ(gu, y, r * K, NFF, 4.0, 25.0).unwrap();
            vec![("y", y, r * K * NFF * 4)]
        });
        case(nv, out, "linear_small", r, |c| {
            let x = c.f(r * N, 1.0);
            let ops: Vec<InkDense> = [24usize, 32, 32].iter().map(|&rows| InkDense { w: c.bf16(rows * N), dtype: DType::BF16, rows, cols: N, x, y: c.f(r * rows, 1.0) }).collect();
            let f32op = InkDense { w: c.f(16 * N, 0.05), dtype: DType::F32, rows: 16, cols: N, x, y: c.f(r * 16, 1.0) };
            let all: Vec<InkDense> = ops.iter().copied().chain(std::iter::once(f32op)).collect();
            c.nv.ink_linear_small(&all, r).unwrap();
            vec![("sink", all[0].y, r * 24 * 4), ("kdyn", all[1].y, r * 32 * 4), ("vdyn", all[2].y, r * 32 * 4), ("f32", all[3].y, r * 16 * 4)]
        });
        case(nv, out, "router", r, |c| {
            let a = InkRouter { n_rows: r, x: c.f(r * N, 1.0), w: c.f(128 * N, 0.02), bias: Some(c.f(128, 0.01)), cols: N, n_exp: 128, k: K, scale: 8.0, ids: c.b.u32(c.nv, &vec![0; r * K]), wts: c.f(r * K, 1.0) };
            c.nv.ink_router(&a).unwrap();
            vec![("ids", a.ids, r * K * 4), ("wts", a.wts, r * K * 4)]
        });
        for nq in [1usize, 3] {
            case(nv, out, &format!("mix/q{nq}"), r, |c| {
                let states: Vec<View> = (0..5).map(|_| c.f(r * N, 1.0)).collect();
                let post: Vec<View> = (0..nq).map(|_| c.f(N, 1.0)).collect();
                let (query, o) = (c.f(nq * N, 0.3), c.f(r * nq * N, 1.0));
                c.nv.ink_mix(&InkMix { n_rows: r, n: N, states: &states, query, n_q: nq, out: o, eps: 1e-6, post: Some(&post), post_eps: 1e-6 }).unwrap();
                vec![("out", o, r * nq * N * 4)]
            });
        }
        for nc in [1usize, 3] {
            case(nv, out, &format!("control/x{nc}"), r, |c| {
                let cur = c.f(r * N, 1.0);
                let msg = c.f(r * 4 * N, 1.0);
                let a: Vec<InkControl> = (0..nc)
                    .map(|j| InkControl {
                        n_rows: r,
                        n: N,
                        rank: 64,
                        cur,
                        cur_stride: N,
                        msg: msg.add_f32(j * N),
                        msg_stride: 4 * N,
                        down: c.f(64 * 2 * N, 0.03),
                        gain: c.f(N * 64, 0.2),
                        forget: c.f(N * 64, 0.2),
                        out: c.f(r * N, 1.0),
                        eps: 1e-6,
                        post: if j == 1 { None } else { Some(c.f(N, 1.0)) },
                        post_eps: 1e-6,
                    })
                    .collect();
                c.nv.ink_control(&a).unwrap();
                const NAMES: [&str; 3] = ["out0", "out1", "out2"];
                a.iter().enumerate().map(|(j, x)| (NAMES[j], x.out, r * N * 4)).collect()
            });
        }
        for moe in [false, true] {
            case(nv, out, if moe { "conv/moe" } else { "conv/plain" }, r, |c| {
                let rw = rows(c.nv, &mut c.b, r);
                let x = if moe { ConvIn::Weighted { src: c.f(r * K * N, 1.0), w: c.f(r * K, 0.3), k: K } } else { ConvIn::Plain(c.f(r * N, 1.0)) };
                let blocks: Vec<u32> = (0..rw.n_seqs as u32).rev().collect();
                let pool = c.f(rw.n_seqs * 3 * N, 1.0);
                let state = ConvState { pool, blocks: c.b.u32(c.nv, &blocks), block_bytes: 3 * N * 4, off: 0 };
                let (taps, y) = (c.f(N * 4, 0.5), c.f(r * N, 1.0));
                c.nv.ink_conv(&InkConv { rows: &rw, x, taps, state, res: Some(y), y, channels: N, n_conv: 4 }).unwrap();
                vec![("y", y, r * N * 4), ("state", pool, rw.n_seqs * 3 * N * 4)]
            });
        }
    }
}
