//! `bench -- q4g [--only SUBSTR] [--rs 1,8,256] [--json F]`: the
//! Qwen3.8-Flash-Next glue ops (`Qwen4Ops::q4_mix`, `q4_router`, `q4_ple`)
//! on the model's shapes, per row count, with the launches each call makes.
//! Decode-like row counts (<= 16) are one row of each of R sequences;
//! larger ones are one sequence (the n-gram conv cares).
//!
//! Calls repeat back to back on the same weights: a mixer's 13 MB of BF16
//! weights exceed the 6 MB L2, the router's 2.6 MB do not (in the model 48
//! routers run between other weights, so their time here is optimistic).
use super::{Rec, Report};
use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::ink::{ConvState, InkRows};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q4::{Q4Add, Q4Mix, Q4Out, Q4Ple, Q4Router, Qwen4Ops};
use decodrs_gpu::{Backend, Buf, DType, View};

const N: usize = 2560;
const HC: usize = 4;
const RANK: usize = 320;
const K: usize = 10;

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
    fn bf16(&mut self, n: usize, scale: f32) -> View {
        let v: Vec<u8> = self.rng.normals(n, scale).iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
        let b = self.nv.alloc(v.len()).unwrap();
        self.nv.upload(b.into(), &v).unwrap();
        self.bufs.push(b);
        b.into()
    }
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
    fn mix(&mut self, r: usize, add: Option<bool>, inject: bool) -> Q4Mix {
        let w = HC * N;
        let res = self.f32(r * w, 1.0);
        let inj = self.f32(r * HC, 1.0);
        let add = add.map(|moe| {
            let out = if moe {
                Q4Out::Moe { src: self.f32(r * K * N, 0.5), wts: self.f32(r * K, 0.1), k: K, shared: self.f32(r * N, 0.5), sgate: self.f32(r, 0.3) }
            } else {
                Q4Out::Plain(self.f32(r * N, 0.5))
            };
            Q4Add { out, inj }
        });
        Q4Mix {
            n_rows: r,
            n: N,
            hc: HC,
            rank: RANK,
            res,
            add,
            norm: self.f32(w, 1.0),
            down: self.bf16(RANK * w, 0.01),
            up: self.bf16(w * RANK, 0.05),
            inject: inject.then(|| self.bf16(HC * w, 0.01)),
            dtype: DType::BF16,
            cur: self.f32(r * N, 1.0),
            inj,
            eps: 1e-6,
        }
    }
}

type Op<'a> = Box<dyn FnMut(&mut NvBackend) + 'a>;

fn build(c: &mut Ctx, name: &str, r: usize) -> Op<'static> {
    match name {
        "q4g/mix moe10 combine + inject" => {
            let a = c.mix(r, Some(true), true);
            Box::new(move |nv| nv.q4_mix(&a).unwrap())
        }
        "q4g/mix plain combine + inject" => {
            let a = c.mix(r, Some(false), true);
            Box::new(move |nv| nv.q4_mix(&a).unwrap())
        }
        "q4g/mix output (no combine, no inject)" => {
            let a = c.mix(r, None, false);
            Box::new(move |nv| nv.q4_mix(&a).unwrap())
        }
        "q4g/router 2560->512 top10" | "q4g/router 2560->256 top10" => {
            let ne = if name.contains("512") { 512 } else { 256 };
            let a = Q4Router {
                n_rows: r,
                x: c.f32(r * N, 1.0),
                w: c.bf16(ne * N, 0.02),
                shared: c.bf16(N, 0.02),
                dtype: DType::BF16,
                cols: N,
                n_exp: ne,
                k: K,
                ids: c.u32(&vec![0; r * K]),
                wts: c.f32(r * K, 1.0),
                sgate: c.f32(r, 1.0),
            };
            Box::new(move |nv| nv.q4_router(&a).unwrap())
        }
        "q4g/ple 2560" => {
            let w = HC * N;
            let rows = c.rows(r);
            let blocks: Vec<u32> = (0..rows.n_seqs as u32).collect();
            let hist = ConvState { pool: c.f32(rows.n_seqs * 9 * w, 1.0), blocks: c.u32(&blocks), block_bytes: 9 * w * 4, off: 0 };
            let (key_raw, value, res) = (c.f32(r * w, 1.0), c.f32(r * N, 1.0), c.f32(r * w, 1.0));
            let (nk, nq, nc, taps) = (c.f32(w, 1.0), c.f32(w, 1.0), c.f32(w, 1.0), c.f32(w * 4, 0.5));
            Box::new(move |nv| {
                let a = Q4Ple { rows: &rows, add: None, key_raw, value, res, norm_key: nk, norm_query: nq, norm_conv: nc, taps, hist, n: N, hc: HC, n_conv: 4, dil: 3, eps: 1e-6 };
                nv.q4_ple(&a).unwrap()
            })
        }
        _ => unreachable!("{name}"),
    }
}

pub const NAMES: &[&str] = &[
    "q4g/mix moe10 combine + inject",
    "q4g/mix plain combine + inject",
    "q4g/mix output (no combine, no inject)",
    "q4g/router 2560->512 top10",
    "q4g/router 2560->256 top10",
    "q4g/ple 2560",
];

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize]) {
    println!("== Qwen3.8-Flash-Next glue ops ==");
    println!("{:<40} {:>5} {:>10} {:>9}", "op", "rows", "us/call", "launches");
    for &name in NAMES {
        if only.is_some_and(|o| !name.contains(o)) {
            continue;
        }
        for &r in rs {
            let mut c = Ctx { nv, rng: Rng(r as u64 * 17 + name.len() as u64), bufs: Vec::new() };
            let mut op = build(&mut c, name, r);
            let bufs = std::mem::take(&mut c.bufs);
            let l0 = nv.launch_count();
            op(nv);
            let launches = nv.launch_count() - l0;
            let secs = rep.time(nv, 200, |nv| op(nv));
            println!("{:<40} {:>5} {:>10.2} {:>9}", name, r, secs * 1e6, launches);
            rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
            drop(op);
            for b in bufs {
                nv.free(b).unwrap();
            }
        }
    }
}
