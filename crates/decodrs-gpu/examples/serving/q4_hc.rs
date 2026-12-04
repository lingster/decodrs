//! `bench -- q4hc [--only SUBSTR] [--rs 1,8,256] [--json F]`: the mixer on
//! quantized projections (Qwen4-35B-A3B: n 2048, hc 4, rank 256; Q8_0 down
//! and inject, Q6_K up), the whole default `q4_mix_q` and each of its
//! pieces, per row count, with the launches each call makes. The pieces'
//! times add up to more than the whole only by the launch gaps the whole
//! hides; the difference between the whole and the products is what a
//! fused form could at most save.
use super::{Rec, Report};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q4::{Q4Add, Q4HcLo, Q4HcPost, Q4HcPre, Q4MixQ, Q4Out, Qwen4Ops};
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, Buf, QLinear, QMat, View};

const N: usize = 2048;
const HC: usize = 4;
const RANK: usize = 256;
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
    fn qmat(&mut self, fmt: QFmt, rows: usize, cols: usize) -> QMat {
        let d = random_matrix(fmt, &mut self.rng, rows, cols, 1);
        let m = self.nv.load_qmat(fmt, &d, rows, cols, 1, None).unwrap();
        self.bufs.push(m.buf);
        m
    }
    fn mix_q(&mut self, r: usize) -> Q4MixQ {
        let w = HC * N;
        let inj = self.f32(r * HC, 1.0);
        let out = Q4Out::Moe { src: self.f32(r * K * N, 0.5), wts: self.f32(r * K, 0.1), k: K, shared: self.f32(r * N, 0.5), sgate: self.f32(r, 0.3) };
        Q4MixQ {
            n_rows: r,
            n: N,
            hc: HC,
            res: self.f32(r * w, 1.0),
            add: Some(Q4Add { out, inj }),
            norm: self.f32(w, 0.02),
            down: self.qmat(QFmt::Q8_0, RANK, w),
            inject: Some(self.qmat(QFmt::Q8_0, HC, w)),
            up: self.qmat(QFmt::Q6K, w, RANK),
            cur: self.f32(r * N, 1.0),
            inj,
            xn: self.f32(r * w, 1.0),
            lo: self.f32(r * RANK, 1.0),
            g: self.f32(r * w, 1.0),
            eps: 1e-6,
        }
    }
}

type Op<'a> = Box<dyn FnMut(&mut NvBackend) + 'a>;

fn build(c: &mut Ctx, name: &str, r: usize) -> Op<'static> {
    let a = c.mix_q(r);
    match name {
        "q4hc/mix_q moe8 + inject (whole)" => Box::new(move |nv| nv.q4_mix_q(&a).unwrap()),
        "q4hc/pre moe8" => Box::new(move |nv| nv.q4_hc_pre(&Q4HcPre { n_rows: r, n: N, hc: HC, res: a.res, add: a.add, norm: a.norm, xn: a.xn, eps: a.eps }).unwrap()),
        "q4hc/down + inject Q8_0" => Box::new(move |nv| {
            let ops = [QLinear { w: a.down, x: a.xn, y: a.lo }, QLinear { w: a.inject.unwrap(), x: a.xn, y: a.inj }];
            nv.linear_q_many(&ops, r).unwrap()
        }),
        "q4hc/lo" => Box::new(move |nv| nv.q4_hc_lo(&Q4HcLo { n_rows: r, rank: RANK, hc: HC, lo: a.lo, inj: Some(a.inj) }).unwrap()),
        "q4hc/up Q6_K" => Box::new(move |nv| nv.linear_q(&a.up, a.lo, a.g, r).unwrap()),
        "q4hc/post" => Box::new(move |nv| nv.q4_hc_post(&Q4HcPost { n_rows: r, n: N, hc: HC, xn: a.xn, g: a.g, cur: a.cur }).unwrap()),
        _ => unreachable!("{name}"),
    }
}

pub const NAMES: &[&str] = &["q4hc/mix_q moe8 + inject (whole)", "q4hc/pre moe8", "q4hc/down + inject Q8_0", "q4hc/lo", "q4hc/up Q6_K", "q4hc/post"];

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize]) {
    println!("== Qwen4-35B-A3B quantized mixer ==");
    println!("{:<40} {:>5} {:>10} {:>9}", "op", "rows", "us/call", "launches");
    for &name in NAMES {
        if only.is_some_and(|o| !name.contains(o)) {
            continue;
        }
        for &r in rs {
            let mut c = Ctx { nv, rng: Rng(r as u64 * 31 + name.len() as u64), bufs: Vec::new() };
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
