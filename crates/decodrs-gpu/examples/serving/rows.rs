//! Multi-sequence serving: pass time against the number of rows in the pass.
//!
//! ```text
//! bench -- rows [--only SUBSTR] [--json out.json]   # the table of docs/agentic-serving.md section 4
//! ```
//!
//! For every ternary matrix shape of the model and R = 1, 2, 3, 4, 6, 8, 12,
//! 16 rows it times the options a batched decode pass has:
//!
//! * `rows_loop`: the exact path as it was before the multi-row kernel (one-
//!   and two-column table kernels, one launch per pair of rows, so the
//!   weights are read ceil(R/2) times);
//! * `rows_exact`: the exact multi-row kernel (`ptq_rows*`, one weight read);
//! * `rows_fixed`: the 16-bit fixed-point tensor-core kernel (legal from 4
//!   rows; the prefill arithmetic, NOT bit-identical to the exact path).
//!
//! and one gated-delta-net layer, one attention layer and the output head at
//! each R, from which a 64-layer pass and "tokens per second summed over R
//! sequences" are extrapolated.

use super::{rand_buf, rand_mat, Layer, Rec, Report, N_ATTN, N_EMBD, N_GDN, SHAPES};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, GdnArgs};

pub const RS: &[usize] = &[1, 2, 3, 4, 6, 8, 12, 16];
/// The card's measured sequential read rate (`bench -- ceiling`), GB/s.
const CEILING_GBS: f64 = 673.0;

/// How the ternary linears of a pass are evaluated.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// exact, pairs of rows per weight read (the pre-existing kernels)
    Loop,
    /// exact, all rows per weight read (`ptq_rows*`)
    Exact,
    /// 16-bit fixed point on the tensor cores
    Fixed,
}

impl Mode {
    fn tag(self) -> &'static str {
        match self {
            Mode::Loop => "rows_loop",
            Mode::Exact => "rows_exact",
            Mode::Fixed => "rows_fixed",
        }
    }
    fn legal(self, r: usize) -> bool {
        match self {
            Mode::Fixed => r >= 4,
            _ => true,
        }
    }
    fn set(self, nv: &mut NvBackend) {
        let o = nv.options_mut();
        match self {
            Mode::Loop => {
                o.mma_min_tokens = usize::MAX;
                o.rows_min_tokens = usize::MAX;
            }
            Mode::Exact => {
                o.mma_min_tokens = usize::MAX;
                o.rows_min_tokens = 3;
            }
            Mode::Fixed => {
                o.mma_min_tokens = 4;
                o.rows_min_tokens = usize::MAX;
            }
        }
    }
}

const MODES: [Mode; 3] = [Mode::Loop, Mode::Exact, Mode::Fixed];

fn wanted(only: Option<&str>, name: &str) -> bool {
    only.is_none_or(|o| name.contains(o))
}

pub fn bench_rows(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>) {
    let saved = nv.options().clone();
    println!("== ternary mat-vec against rows per pass: us per call (GB/s of weights read once = bytes / time; card ceiling {CEILING_GBS:.0}) ==");
    for &(name, rows, cols) in SHAPES {
        if !MODES.iter().any(|m| wanted(only, &format!("{}/{}", m.tag(), name))) {
            continue;
        }
        let head = rows > 100000;
        let (w, bytes) = rand_mat(nv, rows, cols);
        let mut rng = Rng(5);
        let rmax = *RS.last().unwrap();
        let x = rand_buf(nv, &mut rng, rmax * cols, 1.0);
        let y = nv.alloc(rmax * rows * 4).unwrap();
        println!("{} ({:.1} MB)", name, bytes as f64 / 1e6);
        for mode in MODES {
            let ename = format!("{}/{}", mode.tag(), name);
            if !wanted(only, &ename) {
                continue;
            }
            mode.set(nv);
            let mut line = format!("  {:<11}", mode.tag());
            for &r in RS {
                if !mode.legal(r) {
                    line += &format!(" {:>14}", "-");
                    continue;
                }
                let s = rep.time(nv, if head { 10 } else { 100 }, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), r).unwrap());
                rep.add(&ename, r, s);
                line += &format!(" {:>8.1} ({:>3.0})", s * 1e6, bytes as f64 / s / 1e9);
            }
            println!("{}", line);
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    *nv.options_mut() = saved.clone();

    if wanted(only, "rows_glue") {
        bench_rows_glue(nv, rep);
    }
    // ---- one layer of each kind and the head, per R
    if !wanted(only, "rows_layer") {
        return;
    }
    println!("\n== one layer per R (us; random weights, real shapes, KV cache holds 1024 positions; recurrent ops as ONE sequence of R tokens) ==");
    println!("{:<11} {:>3} {:>10} {:>10} {:>10} {:>10} {:>12} {:>8}", "linears", "R", "gdn", "attn", "head", "pass ms", "sum tok/s", "x R=1");
    let mut base = [0f64; 3];
    for &r in RS {
        let l = Layer::new(nv, r, 1023, true);
        let logits = nv.alloc(r * 248320 * 4).unwrap();
        for (mi, mode) in MODES.into_iter().enumerate() {
            if !mode.legal(r) {
                continue;
            }
            mode.set(nv);
            let g = rep.time(nv, 40, |nv| l.gdn_layer(nv));
            let a = rep.time(nv, 40, |nv| l.attn_layer(nv));
            let h = rep.time(nv, 8, |nv| {
                nv.norm_hadamard(l.h.into(), None, l.xh.into(), r, N_EMBD, Some(l.norm_w.into()), 1e-6, 1024, Some(l.s5.into())).unwrap();
                nv.linear_ptq1_0(l.w_head.as_ref().unwrap(), l.xh.into(), logits.into(), r).unwrap();
            });
            rep.add(&format!("rows_layer/{}/gdn", mode.tag()), r, g);
            rep.add(&format!("rows_layer/{}/attention", mode.tag()), r, a);
            rep.add(&format!("rows_layer/{}/head", mode.tag()), r, h);
            let pass = N_GDN as f64 * g + N_ATTN as f64 * a + h;
            let tps = r as f64 / pass;
            if r == 1 {
                base[mi] = tps;
            }
            let b = if base[mi] > 0.0 { base[mi] } else { base[0] };
            println!("{:<11} {:>3} {:>10.1} {:>10.1} {:>10.1} {:>10.2} {:>12.1} {:>8.2}", mode.tag(), r, g * 1e6, a * 1e6, h * 1e6, pass * 1e3, tps, tps / b);
        }
        *nv.options_mut() = saved.clone();
        nv.free(logits).unwrap();
        l.free(nv);
    }
}

/// The records in the format `bench --json` writes (what `kloop.py` reads).
pub fn write_json(path: &str, recs: &[Rec]) {
    let mut s = String::from("{\n  \"schema\": 1,\n  \"kernels\": [\n");
    for (k, r) in recs.iter().enumerate() {
        s += &format!("    {{\"name\": \"{}\", \"n_tok\": {}, \"us\": {:.3}}}{}\n", r.name, r.n_tok, r.us, if k + 1 < recs.len() { "," } else { "" });
    }
    s += "  ]\n}\n";
    std::fs::write(path, s).unwrap_or_else(|e| panic!("write {}: {}", path, e));
    println!("\nwrote {}", path);
}

/// `bench -- rowsweep`: the multi-row kernel over threads per CTA, per shape
/// and row count (us per call).
pub fn sweep_rows(nv: &mut NvBackend, rep: &Report, only: Option<&str>) {
    use decodrs_gpu::nv::linear::MatvecTune;
    let saved = nv.options().clone();
    Mode::Exact.set(nv);
    const TS: &[u32] = &[128, 192, 256, 320, 384, 512, 640, 768, 1024];
    println!("== multi-row mat-vec: us per call against threads per CTA ==");
    for &(name, rows, cols) in SHAPES {
        if !wanted(only, name) {
            continue;
        }
        let (w, _) = rand_mat(nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(nv, &mut rng, 16 * cols, 1.0);
        let y = nv.alloc(16 * rows * 4).unwrap();
        println!("{}   T = {:?}", name, TS);
        for r in [3usize, 4, 8, 12, 16] {
            let mut line = format!("  R={:<2}", r);
            let mut best = (f64::MAX, 0);
            for &threads in TS {
                nv.set_rows_tune(MatvecTune { threads, nj: 0, kc: 0, skip: 0 });
                let s = rep.time(nv, if rows > 100000 { 5 } else { 40 }, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), r).unwrap());
                line += &format!(" {:>7.1}", s * 1e6);
                if s < best.0 {
                    best = (s, threads);
                }
            }
            // where the time goes at the best T: 3 = every row reads one block
            // (no DRAM, no bank conflicts), 4 = every k-block reads the first
            // one's rows (weights from L2, real bank conflicts)
            nv.set_rows_tune(MatvecTune { threads: best.1, nj: 0, kc: 0, skip: 0 });
            let mut parts = String::new();
            for skip in [3u32, 4] {
                let p1 = nv.plan_matvec(rows, cols / 128);
                nv.set_matvec_tune(MatvecTune { threads: p1.threads, nj: p1.nj, kc: p1.kc, skip });
                let s = rep.time(nv, if rows > 100000 { 5 } else { 40 }, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), r).unwrap());
                parts += &format!(" skip{}={:.1}", skip, s * 1e6);
            }
            nv.set_matvec_tune(MatvecTune::default());
            println!("{}   best T={} {}", line, best.1, parts);
        }
        nv.set_rows_tune(MatvecTune::default());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    *nv.options_mut() = saved;
}

/// The per-row glue of a batched pass, and what the recurrent ops cost when
/// every sequence gets its own call (its own state view).
fn bench_rows_glue(nv: &mut NvBackend, rep: &mut Report) {
    println!("\n== per-row glue (us per call) ==");
    let mut rng = Rng(17);
    let t = |rep: &mut Report, nv: &mut NvBackend, name: &str, n: usize, reps: usize, f: &mut dyn FnMut(&mut NvBackend)| {
        let s = rep.time(nv, reps, |nv| f(nv));
        rep.add(name, n, s);
        println!("  {:<46} R={:<3} {:>9.1} us", name, n, s * 1e6);
    };
    // RoPE: 24 query heads, positions anywhere in a 4096-position table
    let n_pos = 4096usize;
    let table_v = decodrs_gpu::host::mrope_table(&decodrs_gpu::host::text_positions(0, n_pos), n_pos, [11, 11, 10, 0], 64, 1.0e7);
    let table = nv.alloc_f32(&table_v).unwrap();
    let q = rand_buf(nv, &mut rng, 16 * 6144, 1.0);
    for r in [1usize, 8, 16] {
        let pos: Vec<u32> = (0..r).map(|i| (i * 251 % n_pos) as u32).collect();
        t(rep, nv, "rows_glue/rope_rows 24 heads", r, 300, &mut |nv| nv.rope_rows(q.into(), table.into(), &pos, 24, 256, 64).unwrap());
    }
    t(rep, nv, "rows_glue/rope 24 heads (one sequence)", 1, 300, &mut |nv| nv.rope(q.into(), table.into(), 1, 24, 256, 64).unwrap());
    // logits: arg-max / top-k of every row, one read-back
    let lg = rand_buf(nv, &mut rng, 16 * 248320, 2.5);
    for r in [1usize, 8, 16] {
        t(rep, nv, "rows_glue/argmax_rows 248320", r, 100, &mut |nv| {
            nv.argmax_rows(lg.into(), 248320, r).unwrap();
        });
        t(rep, nv, "rows_glue/argmax x R (one call per row)", r, 100, &mut |nv| {
            for i in 0..r {
                nv.argmax(lg.at_f32(i * 248320), 248320).unwrap();
            }
        });
        t(rep, nv, "rows_glue/top_candidates_rows 248320 k=20", r, 100, &mut |nv| {
            nv.top_candidates_rows(lg.into(), 248320, 20, r).unwrap();
        });
        t(rep, nv, "rows_glue/top_candidates x R k=20", r, 100, &mut |nv| {
            for i in 0..r {
                nv.top_candidates(lg.at_f32(i * 248320), 248320, 20).unwrap();
            }
        });
    }
    // recurrent ops: one call per sequence with that sequence's state
    let (hk, hv, sd, conv) = (16usize, 48usize, 128usize, 10240usize);
    let rmax = 16usize;
    let qkv = rand_buf(nv, &mut rng, rmax * conv, 1.0);
    let gates = rand_buf(nv, &mut rng, rmax * 2 * hv, 1.0);
    let dt = rand_buf(nv, &mut rng, hv, 0.5);
    let a_neg: Vec<f32> = rng.normals(hv, 0.3).iter().map(|v| -v.abs() - 0.05).collect();
    let a = nv.alloc_f32(&a_neg).unwrap();
    let state = rand_buf(nv, &mut rng, rmax * hv * sd * sd, 0.01);
    let go = nv.alloc(rmax * hv * sd * 4).unwrap();
    let cstate = rand_buf(nv, &mut rng, rmax * conv * 3, 1.0);
    let ck = rand_buf(nv, &mut rng, conv * 4, 0.5);
    let cv = nv.alloc(rmax * conv * 4).unwrap();
    for r in [1usize, 2, 4, 8, 16] {
        let l0 = nv.launch_count();
        let f = |nv: &mut NvBackend| {
            for i in 0..r {
                nv.conv_silu(qkv.at_f32(i * conv), cstate.at_f32(i * conv * 3), ck.into(), cv.at_f32(i * conv), 1, conv, 4).unwrap();
                nv.gdn_delta(&GdnArgs {
                    qkv: cv.at_f32(i * conv),
                    alpha: gates.at_f32(i * 2 * hv),
                    beta: gates.at_f32(i * 2 * hv + hv),
                    dt_bias: dt.into(),
                    a: a.into(),
                    state: state.at_f32(i * hv * sd * sd),
                    out: go.at_f32(i * hv * sd),
                    n_tok: 1,
                    hk,
                    hv,
                    s: sd,
                    eps: 1e-6,
                })
                .unwrap();
            }
        };
        f(nv);
        let launches = nv.launch_count() - l0;
        let s = rep.time(nv, 100, |nv| f(nv));
        rep.add("rows_glue/conv_silu + gdn_delta, one call per sequence", r, s);
        println!("  {:<46} R={:<3} {:>9.1} us  ({} launches, {:.1} us per sequence)", "conv_silu + gdn_delta, one call per sequence", r, s * 1e6, launches, s * 1e6 / r as f64);
    }
    for b in [table, q, lg, qkv, gates, dt, a, state, go, cstate, ck, cv] {
        nv.free(b).unwrap();
    }
}
