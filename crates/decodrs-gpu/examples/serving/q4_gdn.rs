//! `bench -- q4gdn [--only SUBSTR] [--rs 1,8,256] [--json F]`: the qwen4exp
//! gated delta net (`Qwen4Ops::q4_gdn`) on the model's shapes (16 key / 48
//! value heads of 128). Row counts up to 16 are one row of each of R
//! sequences (decode), larger ones one sequence (a prompt chunk); `mix` is
//! 8 decode rows and a 64-row prompt in one call. Prints the time per call,
//! the launches, the byte floor at 828 GB/s and the share of it reached.
use super::{Rec, Report};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q4::{ConvState, InkRows, Q4Gdn, Qwen4Ops};
use decodrs_gpu::{Backend, Buf, View};

const HK: usize = 16;
const HV: usize = 48;
const D: usize = 128;
const C: usize = 2 * HK * D + HV * D;
/// Recurrent blocks per token.
const BLOCKS: usize = 36;
/// Device memory bandwidth of the RTX 3090 (bytes/s).
const BW: f64 = 828e9;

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
    /// `n` copies of `v` (the decay `a` must be negative or the state grows
    /// without bound over the timed repetitions).
    fn fill(&mut self, n: usize, v: f32) -> View {
        let b = self.nv.alloc_f32(&vec![v; n]).unwrap();
        self.bufs.push(b);
        b.into()
    }
    fn u32(&mut self, v: &[u32]) -> View {
        let b = self.nv.alloc(v.len().max(1) * 4).unwrap();
        self.nv.upload(b.into(), &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        self.bufs.push(b);
        b.into()
    }
    fn rows(&mut self, spans: &[usize]) -> InkRows {
        let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
        for (s, &n) in spans.iter().enumerate() {
            span.extend([pos.len() as u32, n as u32]);
            pos.extend((0..n).map(|i| (1000 + i) as u32));
            seq.extend((0..n).map(|_| s as u32));
        }
        let max = spans.iter().copied().max().unwrap_or(0);
        InkRows { n_rows: pos.len(), n_seqs: spans.len(), pos: self.u32(&pos), seq: self.u32(&seq), span: self.u32(&span), max_kv: 1000 + max, max_seq_rows: max }
    }
}

/// Bytes one call must move at least: every sequence's state read and
/// written, its conv history read and written, and per row the inputs
/// (qkv, alpha, beta, z) and the output.
fn floor_bytes(n_seqs: usize, n_rows: usize) -> f64 {
    let per_seq = 2 * (HV * D * D + 3 * C) * 4;
    let per_row = (C + 2 * HV + 2 * HV * D) * 4;
    (n_seqs * per_seq + n_rows * per_row) as f64
}

fn spans_of(name: &str, r: usize) -> Vec<usize> {
    if name.ends_with("mix") {
        let mut s = vec![1; 8];
        s.push(64);
        s
    } else if r <= 16 {
        vec![1; r]
    } else {
        vec![r]
    }
}

pub const NAMES: &[&str] = &["q4gdn/16k48v", "q4gdn/mix"];

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize]) {
    println!("== qwen4exp gated delta net (16 key / 48 value heads, d 128) ==");
    println!("{:<14} {:>5} {:>5} {:>10} {:>10} {:>7} {:>9} {:>12}", "op", "seqs", "rows", "us/call", "floor us", "share", "launches", "rows/s x36");
    for &name in NAMES {
        if only.is_some_and(|o| !name.contains(o)) {
            continue;
        }
        let rs: Vec<usize> = if name.ends_with("mix") { vec![72] } else { rs.to_vec() };
        for r in rs {
            let spans = spans_of(name, r);
            let mut c = Ctx { nv, rng: Rng(r as u64 * 7 + 1), bufs: Vec::new() };
            let rows = c.rows(&spans);
            let (ns, nr) = (rows.n_seqs, rows.n_rows);
            let blocks: Vec<u32> = (0..ns as u32).collect();
            let sb = HV * D * D * 4;
            let a = Q4Gdn {
                rows: &rows,
                qkv: c.f32(nr * C, 1.0),
                alpha: c.f32(nr * HV, 1.0),
                beta: c.f32(nr * HV, 1.0),
                z: c.f32(nr * HV * D, 1.0),
                taps: c.f32(C * 4, 0.5),
                dt_bias: c.f32(HV, 1.0),
                a: c.fill(HV, -0.5),
                norm: c.f32(D, 1.0),
                conv: ConvState { pool: c.f32(ns * 3 * C, 1.0), blocks: c.u32(&blocks), block_bytes: 3 * C * 4, off: 0 },
                state: ConvState { pool: c.f32(ns * sb / 4, 0.01), blocks: c.u32(&blocks), block_bytes: sb, off: 0 },
                out: c.f32(nr * HV * D, 1.0),
                hk: HK,
                hv: HV,
                d: D,
                n_conv: 4,
                l2_eps: 1e-6,
                eps: 1e-6,
            };
            let bufs = std::mem::take(&mut c.bufs);
            let l0 = nv.launch_count();
            nv.q4_gdn(&a).unwrap();
            let launches = nv.launch_count() - l0;
            let secs = rep.time(nv, 50, |nv| nv.q4_gdn(&a).unwrap());
            let floor = floor_bytes(ns, nr) / BW;
            let rate = nr as f64 / (secs * BLOCKS as f64);
            println!("{:<14} {:>5} {:>5} {:>10.2} {:>10.2} {:>6.0}% {:>9} {:>12.0}", name, ns, nr, secs * 1e6, floor * 1e6, 100.0 * floor / secs, launches, rate);
            rep.recs.push(Rec { name: format!("{name}/r{nr}"), n_tok: nr, us: secs * 1e6 });
            for b in bufs {
                nv.free(b).unwrap();
            }
        }
    }
}
