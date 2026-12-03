//! `bench -- ink [--only SUBSTR] [--rs 1,8,256] [--json F]`: the Inkling-2
//! glue ops (`InklingOps` minus attention) on the model's shapes, per row
//! count, with the launches each call makes. Decode-like row counts
//! (<= 16) are one row of each of R sequences; larger ones are one
//! sequence (the conv cares).
use super::{Rec, Report};
use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::ink::{ConvIn, ConvState, InkControl, InkConv, InkDense, InkMix, InkRouter, InkRows, InklingOps};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, Buf, DType, View};

const N: usize = 2304;
const NFF: usize = 1152;
const K: usize = 8;

struct Ctx<'a> {
    nv: &'a mut NvBackend,
    rng: Rng,
    bufs: Vec<Buf>,
}

impl Ctx<'_> {
    fn f32(&mut self, n: usize, scale: f32) -> View {
        let v = self.rng.normals(n.max(1), scale);
        let b = self.nv.alloc_f32(&v).unwrap();
        self.bufs.push(b);
        b.into()
    }
    fn u32(&mut self, v: &[u32]) -> View {
        let b = self.nv.alloc(v.len().max(1) * 4).unwrap();
        self.nv.upload(b.into(), &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        self.bufs.push(b);
        b.into()
    }
    fn bf16(&mut self, n: usize) -> View {
        let v: Vec<u8> = self.rng.normals(n, 0.05).iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
        let b = self.nv.alloc(v.len()).unwrap();
        self.nv.upload(b.into(), &v).unwrap();
        self.bufs.push(b);
        b.into()
    }
    /// The rows of a pass of `r` rows (see the module doc).
    fn rows(&mut self, r: usize) -> InkRows {
        let spans: Vec<(usize, usize)> = if r <= 16 { (0..r).map(|_| (1000, 1)).collect() } else { vec![(1000, r)] };
        let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
        for (s, &(p0, n)) in spans.iter().enumerate() {
            span.extend([pos.len() as u32, n as u32]);
            pos.extend((0..n).map(|i| (p0 + i) as u32));
            seq.extend((0..n).map(|_| s as u32));
        }
        InkRows { n_rows: r, n_seqs: spans.len(), pos: self.u32(&pos), seq: self.u32(&seq), span: self.u32(&span), max_kv: 1000 + r, max_seq_rows: spans.iter().map(|s| s.1).max().unwrap() }
    }
}

/// Every entry: (name, closure building the op's arguments and running it once).
type Op<'a> = Box<dyn FnMut(&mut NvBackend) + 'a>;

fn build(c: &mut Ctx, name: &str, r: usize) -> Op<'static> {
    match name {
        "ink/softcap 2304->200058" => {
            let (x, y) = (c.f32(r * 201_024, 20.0), c.f32(r * 200_058, 1.0));
            Box::new(move |nv| nv.ink_softcap(x, 201_024, y, r, 200_058, 30.0).unwrap())
        }
        "ink/situ 8x1152" => {
            let (gu, y) = (c.f32(r * K * 2 * NFF, 3.0), c.f32(r * K * NFF, 1.0));
            Box::new(move |nv| nv.ink_situ(gu, y, r * K, NFF, 4.0, 25.0).unwrap())
        }
        "ink/linear_small sink+kdyn+vdyn" => {
            let x = c.f32(r * N, 1.0);
            let ops: Vec<InkDense> = [24usize, 32, 32].iter().map(|&rows| InkDense { w: c.bf16(rows * N), dtype: DType::BF16, rows, cols: N, x, y: c.f32(r * rows, 1.0) }).collect();
            Box::new(move |nv| nv.ink_linear_small(&ops, r).unwrap())
        }
        "ink/router 2304->128 top8" => {
            let a = InkRouter { n_rows: r, x: c.f32(r * N, 1.0), w: c.f32(128 * N, 0.02), bias: Some(c.f32(128, 0.01)), cols: N, n_exp: 128, k: K, scale: 8.0, ids: c.u32(&vec![0; r * K]), wts: c.f32(r * K, 1.0) };
            Box::new(move |nv| nv.ink_router(&a).unwrap())
        }
        "ink/mix 5 states 1q+norm" | "ink/mix 5 states 3q+norms" => {
            let nq = if name.contains("3q") { 3 } else { 1 };
            let states: Vec<View> = (0..5).map(|_| c.f32(r * N, 1.0)).collect();
            let post: Vec<View> = (0..nq).map(|_| c.f32(N, 1.0)).collect();
            let (query, out) = (c.f32(nq * N, 0.3), c.f32(r * nq * N, 1.0));
            Box::new(move |nv| nv.ink_mix(&InkMix { n_rows: r, n: N, states: &states, query, n_q: nq, out, eps: 1e-6, post: Some(&post), post_eps: 1e-6 }).unwrap())
        }
        "ink/control 2304 rank64+norm" | "ink/control x3 (q,k,v) rank64+norm" => {
            let nc = if name.contains("x3") { 3 } else { 1 };
            let cur = c.f32(r * N, 1.0);
            let msg = c.f32(r * 4 * N, 1.0);
            let a: Vec<InkControl> = (0..nc)
                .map(|j| InkControl {
                    n_rows: r,
                    n: N,
                    rank: 64,
                    cur,
                    cur_stride: N,
                    msg: msg.add_f32(j * N),
                    msg_stride: 4 * N,
                    down: c.f32(64 * 2 * N, 0.03),
                    gain: c.f32(N * 64, 0.2),
                    forget: c.f32(N * 64, 0.2),
                    out: c.f32(r * N, 1.0),
                    eps: 1e-6,
                    post: Some(c.f32(N, 1.0)),
                    post_eps: 1e-6,
                })
                .collect();
            Box::new(move |nv| nv.ink_control(&a).unwrap())
        }
        "ink/conv moe8+res 2304" | "ink/conv plain+res 2304" => {
            let rows = c.rows(r);
            let x = if name.contains("moe") { ConvIn::Weighted { src: c.f32(r * K * N, 1.0), w: c.f32(r * K, 0.3), k: K } } else { ConvIn::Plain(c.f32(r * N, 1.0)) };
            let blocks: Vec<u32> = (0..rows.n_seqs as u32).collect();
            let state = ConvState { pool: c.f32(rows.n_seqs * 3 * N, 1.0), blocks: c.u32(&blocks), block_bytes: 3 * N * 4, off: 0 };
            let (taps, y) = (c.f32(N * 4, 0.5), c.f32(r * N, 1.0));
            Box::new(move |nv| nv.ink_conv(&InkConv { rows: &rows, x, taps, state, res: Some(y), y, channels: N, n_conv: 4 }).unwrap())
        }
        _ => unreachable!("{name}"),
    }
}

pub const NAMES: &[&str] = &[
    "ink/softcap 2304->200058",
    "ink/situ 8x1152",
    "ink/linear_small sink+kdyn+vdyn",
    "ink/router 2304->128 top8",
    "ink/mix 5 states 1q+norm",
    "ink/mix 5 states 3q+norms",
    "ink/control 2304 rank64+norm",
    "ink/control x3 (q,k,v) rank64+norm",
    "ink/conv moe8+res 2304",
    "ink/conv plain+res 2304",
];

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize]) {
    println!("== Inkling-2 glue ops ==");
    println!("{:<34} {:>5} {:>10} {:>9}", "op", "rows", "us/call", "launches");
    for &name in NAMES {
        if only.is_some_and(|o| !name.contains(o)) {
            continue;
        }
        for &r in rs {
            if name.contains("softcap") && r > 16 {
                continue; // the head runs for the last row of a prompt only
            }
            let mut c = Ctx { nv, rng: Rng(r as u64 * 13 + name.len() as u64), bufs: Vec::new() };
            let mut op = build(&mut c, name, r);
            let bufs = std::mem::take(&mut c.bufs);
            let l0 = nv.launch_count();
            op(nv);
            let launches = nv.launch_count() - l0;
            let secs = rep.time(nv, 200, |nv| op(nv));
            println!("{:<34} {:>5} {:>10.2} {:>9}", name, r, secs * 1e6, launches);
            rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
            drop(op);
            for b in bufs {
                nv.free(b).unwrap();
            }
        }
    }
}
