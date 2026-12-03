//! `bench -- q [--only SUBSTR] [--rs 1,4,16,256] [--plain | --mv | --mma] [--json F]`: the
//! Q8_0 / NVFP4 products of Inkling-2-Mini on its real shapes (random
//! weights in the real formats), per row count. Expert products route each
//! row to 8 random distinct experts of 128; their bytes are those of the
//! distinct experts the call reads, which is what a kernel has to stream.
use super::{Rec, Report};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::Backend;

/// (name, format, rows, cols, experts (0 = plain matrix), x per slot)
const SHAPES: &[(&str, QFmt, usize, usize, usize, bool)] = &[
    ("q8/attn_q 2304->3072", QFmt::Q8_0, 3072, 2304, 0, false),
    ("q8/attn_k 2304->1024", QFmt::Q8_0, 1024, 2304, 0, false),
    ("q8/attn_out 3072->2304", QFmt::Q8_0, 2304, 3072, 0, false),
    ("q8/attn_rel 2304->384", QFmt::Q8_0, 384, 2304, 0, false),
    ("q8/head 2304->201024", QFmt::Q8_0, 201024, 2304, 0, false),
    ("fp4/exp_gate_up 2304->2304", QFmt::Nvfp4, 2304, 2304, 128, false),
    ("fp4/exp_down 1152->2304", QFmt::Nvfp4, 2304, 1152, 128, true),
    ("q8/exp_gate_up 2304->2304", QFmt::Q8_0, 2304, 2304, 128, false),
    ("q8/exp_down 1152->2304", QFmt::Q8_0, 2304, 1152, 128, true),
];

const K: usize = 8;

fn route(rng: &mut Rng, n: usize, n_mat: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    for _ in 0..n {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < K {
            let e = (rng.next_u64() % n_mat as u64) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize], kernels: QKernels) {
    let ceiling = 828.0; // GB/s, `bench -- ceiling` on this card
    nv.set_q_kernels(kernels);
    println!("== Q8_0 / NVFP4 products ({kernels:?} kernels), ceiling {ceiling} GB/s ==");
    println!("{:<32} {:>5} {:>10} {:>9} {:>7} {:>6} {:>9}", "product", "rows", "us/call", "MB read", "GB/s", "% ceil", "GFLOP/s");
    for &(name, fmt, rows, cols, n_mat, per_slot) in SHAPES {
        if only.is_some_and(|o| !name.contains(o)) {
            continue;
        }
        let mut rng = Rng(rows as u64 * 7 + cols as u64 + n_mat as u64);
        let data = random_matrix(fmt, &mut rng, rows, cols, n_mat.max(1));
        let scale: Vec<f32> = (0..n_mat).map(|_| 0.5 + rng.uniform()).collect();
        let w = nv.load_qmat(fmt, &data, rows, cols, n_mat.max(1), (n_mat > 0).then_some(&scale[..])).unwrap();
        drop(data);
        let mat_bytes = fmt.mat_bytes(rows, cols, 1) as f64;
        for &r in rs {
            if n_mat == 0 && rows > 100_000 && r > 16 {
                continue; // the head runs for the last row of a prompt only
            }
            let pairs = if n_mat > 0 { r * K } else { r };
            let nx = if per_slot { pairs } else { r };
            let xv = rng.normals(nx * cols, 1.0);
            let x = nv.alloc_f32(&xv).unwrap();
            let y = nv.alloc(pairs * rows * 4).unwrap();
            let (secs, distinct) = if n_mat == 0 {
                (rep.time(nv, if rows > 100_000 { 20 } else { 200 }, |nv| nv.linear_q(&w, x.into(), y.into(), r).unwrap()), 1)
            } else {
                let ids = route(&mut rng, r, n_mat);
                let mut d = ids.clone();
                d.sort();
                d.dedup();
                let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
                let bi = nv.alloc(bytes.len()).unwrap();
                nv.upload(bi.into(), &bytes).unwrap();
                let s = rep.time(nv, 50, |nv| nv.linear_q_experts(&w, x.into(), per_slot, bi.into(), K, y.into(), r).unwrap());
                nv.free(bi).unwrap();
                (s, d.len())
            };
            let mb = mat_bytes * distinct as f64;
            let gbs = mb / secs / 1e9;
            let gflops = 2.0 * (pairs * rows * cols) as f64 / secs / 1e9;
            println!("{:<32} {:>5} {:>10.1} {:>9.1} {:>7.0} {:>5.0}% {:>9.0}", name, r, secs * 1e6, mb / 1e6, gbs, gbs / ceiling * 100.0, gflops);
            rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
            nv.free(x).unwrap();
            nv.free(y).unwrap();
        }
        nv.free(w.buf).unwrap();
        if let Some(s) = w.scale {
            nv.free(s).unwrap();
        }
    }
    if only.is_none_or(|o| "exp_situ".contains(o) || o == "situ") {
        bench_situ(nv, rep, rs, ceiling);
    }
    if only.is_none_or(|o| "q8/attn_proj5".contains(o)) {
        bench_proj5(nv, rep, rs, ceiling);
    }
    if only.is_none_or(|o| "q8/attn_proj5+dense".contains(o) || o == "dense") {
        bench_proj5_dense(nv, rep, rs);
    }
    nv.set_q_kernels(QKernels::Auto);
}

/// An attention layer's five projections (q, gate, rel on one input; k
/// and v on their own, as in a full-attention layer) in one
/// `linear_q_many` call.
fn bench_proj5(nv: &mut NvBackend, rep: &mut Report, rs: &[usize], ceiling: f64) {
    let name = "q8/attn_proj5 q+gate+rel+k+v";
    let (cols, rows) = (2304usize, [3072usize, 3072, 384, 1024, 1024]);
    let mut rng = Rng(77);
    let mats: Vec<_> = rows.iter().map(|&r| nv.load_qmat(QFmt::Q8_0, &random_matrix(QFmt::Q8_0, &mut rng, r, cols, 1), r, cols, 1, None).unwrap()).collect();
    let mb: f64 = rows.iter().map(|&r| QFmt::Q8_0.mat_bytes(r, cols, 1) as f64).sum();
    for &r in rs {
        let xs: Vec<_> = (0..3).map(|_| nv.alloc_f32(&rng.normals(r * cols, 1.0)).unwrap()).collect();
        let ys: Vec<_> = rows.iter().map(|&m| nv.alloc(r * m * 4).unwrap()).collect();
        let which = [0usize, 0, 0, 1, 2];
        let ops: Vec<decodrs_gpu::QLinear> = (0..5).map(|j| decodrs_gpu::QLinear { w: mats[j], x: xs[which[j]].into(), y: ys[j].into() }).collect();
        let secs = rep.time(nv, 100, |nv| nv.linear_q_many(&ops, r).unwrap());
        let gbs = mb / secs / 1e9;
        let gflops = 2.0 * (r * rows.iter().sum::<usize>() * cols) as f64 / secs / 1e9;
        println!("{:<32} {:>5} {:>10.1} {:>9.1} {:>7.0} {:>5.0}% {:>9.0}", name, r, secs * 1e6, mb / 1e6, gbs, gbs / ceiling * 100.0, gflops);
        rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
        for b in xs.into_iter().chain(ys) {
            nv.free(b).unwrap();
        }
    }
    for m in mats {
        nv.free(m.buf).unwrap();
    }
}

/// The NVFP4 gate+up product of 8 of 128 experts with SITU: unfused
/// (`linear_q_experts` + `ink_situ`) against `ink_experts_situ`.
fn bench_situ(nv: &mut NvBackend, rep: &mut Report, rs: &[usize], ceiling: f64) {
    use decodrs_gpu::ink::InklingOps;
    let (rows, cols, n_mat) = (2304usize, 2304usize, 128usize);
    let mut rng = Rng(91);
    let scale: Vec<f32> = (0..n_mat).map(|_| 0.5 + rng.uniform()).collect();
    let w = nv.load_qmat(QFmt::Nvfp4, &random_matrix(QFmt::Nvfp4, &mut rng, rows, cols, n_mat), rows, cols, n_mat, Some(&scale)).unwrap();
    for &r in rs {
        let ids = route(&mut rng, r, n_mat);
        let mut d = ids.clone();
        d.sort();
        d.dedup();
        let mb = QFmt::Nvfp4.mat_bytes(rows, cols, 1) as f64 * d.len() as f64;
        let bi = nv.alloc(ids.len() * 4).unwrap();
        nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let x = nv.alloc_f32(&rng.normals(r * cols, 1.0)).unwrap();
        let gu = nv.alloc(r * K * rows * 4).unwrap();
        let act = nv.alloc(r * K * rows / 2 * 4).unwrap();
        for (name, fused) in [("fp4/exp_gate_up+situ unfused", false), ("fp4/exp_situ fused", true)] {
            let secs = rep.time(nv, 50, |nv| {
                if fused {
                    nv.ink_experts_situ(&w, x.into(), bi.into(), K, act.into(), r, 4.0, 25.0).unwrap();
                } else {
                    nv.linear_q_experts(&w, x.into(), false, bi.into(), K, gu.into(), r).unwrap();
                    nv.ink_situ(gu.into(), act.into(), r * K, rows / 2, 4.0, 25.0).unwrap();
                }
            });
            let gbs = mb / secs / 1e9;
            println!("{:<32} {:>5} {:>10.1} {:>9.1} {:>7.0} {:>5.0}%", name, r, secs * 1e6, mb / 1e6, gbs, gbs / ceiling * 100.0);
            rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
        }
        for b in [bi, x, gu, act] {
            nv.free(b).unwrap();
        }
    }
    nv.free(w.buf).unwrap();
}

/// The five projections plus three small BF16 products (sink 24, k / v
/// conv taps 32 x 2304): two calls against `ink_linear_q_many_small`.
fn bench_proj5_dense(nv: &mut NvBackend, rep: &mut Report, rs: &[usize]) {
    use decodrs_gpu::ink::{InkDense, InklingOps};
    let (cols, rows) = (2304usize, [3072usize, 3072, 384, 1024, 1024]);
    let mut rng = Rng(78);
    let mats: Vec<_> = rows.iter().map(|&r| nv.load_qmat(QFmt::Q8_0, &random_matrix(QFmt::Q8_0, &mut rng, r, cols, 1), r, cols, 1, None).unwrap()).collect();
    let drows = [24usize, 32, 32];
    let dw: Vec<_> = drows
        .iter()
        .map(|&r| {
            let b: Vec<u8> = rng.normals(r * cols, 0.05).iter().flat_map(|f| decodrs_gpu::host::f32_to_bf16(*f).to_le_bytes()).collect();
            let buf = nv.alloc(b.len()).unwrap();
            nv.upload(buf.into(), &b).unwrap();
            buf
        })
        .collect();
    for &r in rs {
        let xs: Vec<_> = (0..3).map(|_| nv.alloc_f32(&rng.normals(r * cols, 1.0)).unwrap()).collect();
        let ys: Vec<_> = rows.iter().map(|&m| nv.alloc(r * m * 4).unwrap()).collect();
        let yd: Vec<_> = drows.iter().map(|&m| nv.alloc(r * m * 4).unwrap()).collect();
        let which = [0usize, 0, 0, 1, 2];
        let ops: Vec<decodrs_gpu::QLinear> = (0..5).map(|j| decodrs_gpu::QLinear { w: mats[j], x: xs[which[j]].into(), y: ys[j].into() }).collect();
        let small: Vec<InkDense> = (0..3).map(|j| InkDense { w: dw[j].into(), dtype: decodrs_gpu::DType::BF16, rows: drows[j], cols, x: xs[[0, 1, 2][j]].into(), y: yd[j].into() }).collect();
        for (name, fused) in [("q8/attn_proj5+dense two calls", false), ("q8/attn_proj5+dense one launch", true)] {
            let secs = rep.time(nv, 100, |nv| {
                if fused {
                    nv.ink_linear_q_many_small(&ops, &small, r).unwrap();
                } else {
                    nv.linear_q_many(&ops, r).unwrap();
                    nv.ink_linear_small(&small, r).unwrap();
                }
            });
            println!("{:<32} {:>5} {:>10.1}", name, r, secs * 1e6);
            rep.recs.push(Rec { name: format!("{name}/r{r}"), n_tok: r, us: secs * 1e6 });
        }
        for b in xs.into_iter().chain(ys).chain(yd) {
            nv.free(b).unwrap();
        }
    }
    for m in mats {
        nv.free(m.buf).unwrap();
    }
}
