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
use bonsai_gpu::host::Rng;
use bonsai_gpu::nv::NvBackend;
use bonsai_gpu::Backend;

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
    use bonsai_gpu::nv::linear::MatvecTune;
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
