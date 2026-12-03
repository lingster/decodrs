//! Multi-sequence serving: the fixed-point linear at small row counts.
//!
//! ```text
//! bench -- fxprof [--only SUBSTR]            # where a small fixed-point launch spends its time
//! bench -- fx [--only SUBSTR] [--json F]     # exact / old fixed / new fixed, us per call at R = 1..16
//! ```

use super::{rand_buf, rand_mat, Report, SHAPES};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::batch::FxTune;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;

fn wanted(only: Option<&str>, name: &str) -> bool {
    only.is_none_or(|o| name.contains(o))
}

fn load_avg() -> String {
    std::fs::read_to_string("/proc/loadavg").map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" ")).unwrap_or_default()
}

/// `bench -- fxprof`: the existing batch kernels (`act_s4_p4` + `ptq_s4_p4`)
/// against the row count, with the launch split into its parts.
pub fn profile(nv: &mut NvBackend, rep: &Report, only: Option<&str>) {
    const NS: &[usize] = &[1, 2, 4, 8, 16, 32, 64, 256];
    let saved = nv.options().clone();
    nv.options_mut().fixed_point = true;
    nv.options_mut().fx_max_rows = 0;
    println!("== ptq_s4_p4 + act_s4_p4 against rows per call (us); host load {} ==", load_avg());
    for &(name, rows, cols) in SHAPES {
        if !wanted(only, name) {
            continue;
        }
        let bpr = cols / 128;
        let (w, bytes) = rand_mat(nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(nv, &mut rng, 256 * cols, 1.0);
        let y = nv.alloc(256 * rows * 4).unwrap();
        let reps: usize = if rows > 100000 { 6 } else { 60 };
        println!("{} ({:.1} MB, {} k-blocks)", name, bytes as f64 / 1e6, bpr);
        println!("  {:>5} {:>9} {:>9} {:>9} {:>11} {:>8} {:>8} {:>8} {:>8} {:>8}", "n_tok", "both", "act only", "mma only", "own weights", "w=4", "w=8", "w=12", "w=16", "w=22");
        for &n in NS {
            let t = |nv: &mut NvBackend, tune: FxTune, warps: usize| {
                nv.set_fx_tune(tune);
                nv.set_s4_warps(warps);
                let r = if n >= 64 { reps.div_ceil(4) } else { reps };
                let s = rep.time(nv, r, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), n).unwrap());
                nv.set_fx_tune(FxTune::default());
                nv.set_s4_warps(0);
                s * 1e6
            };
            let both = t(nv, FxTune::default(), 0);
            let act = t(nv, FxTune { skip: 2, ..Default::default() }, 0);
            let mma = t(nv, FxTune { skip: 1, ..Default::default() }, 0);
            let own = t(nv, FxTune { skip: 1, no_wshared: true, ..Default::default() }, 0);
            let mut line = format!("  {:>5} {:>9.1} {:>9.1} {:>9.1} {:>11.1}", n, both, act, mma, own);
            for warps in [4usize, 8, 12, 16, 22] {
                line += &format!(" {:>8.1}", t(nv, FxTune { skip: 1, ..Default::default() }, warps));
            }
            println!("{}", line);
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    *nv.options_mut() = saved;
}

/// `bench -- fx`: per ternary matrix shape and R, us per call of the exact
/// multi-row path, the batch fixed-point kernel and the small-row
/// fixed-point kernel; and a 64-layer sum of the linears of a pass.
/// Record names: `fx_exact/<shape>`, `fx_old/<shape>`, `fx_new/<shape>`,
/// `fx_new_pass/linears` (n_tok = R, us for 48 GDN + 16 attention layers'
/// linears and the head).
pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize], modes: &str) {
    let saved = nv.options().clone();
    println!("== ternary linears against rows per call (us; best of 5 batches); host load {} ==", load_avg());
    // per mode, per R: sum over the pass
    let mut pass = vec![vec![0f64; rs.len()]; 3];
    let mut complete = true;
    for &(name, rows, cols) in SHAPES {
        // per-pass multiplicity of this shape (GDN layers 48, attention 16)
        let mult = match name {
            n if n.starts_with("ffn_up+gate") => 64.0,
            n if n.starts_with("ffn_down") => 64.0,
            n if n.starts_with("gdn qkv") => 48.0,
            n if n.starts_with("ssm_out") => 64.0,
            n if n.starts_with("attn q+k+v") => 16.0,
            n if n.starts_with("lm_head") => 1.0,
            _ => 0.0,
        };
        if mult == 0.0 {
            continue;
        }
        if !wanted(only, name) {
            complete = false;
            continue;
        }
        let (w, bytes) = rand_mat(nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(nv, &mut rng, 16 * cols, 1.0);
        let y = nv.alloc(16 * rows * 4).unwrap();
        let reps = if rows > 100000 { 10 } else { 100 };
        println!("{} ({:.1} MB)", name, bytes as f64 / 1e6);
        for (mi, tag) in ["fx_exact", "fx_old", "fx_new"].into_iter().enumerate() {
            if !modes.contains(&tag[3..]) {
                continue;
            }
            let o = nv.options_mut();
            o.fixed_point = mi > 0;
            o.fx_max_rows = if mi == 2 { 16 } else { 0 };
            o.mma_min_tokens = usize::MAX;
            let mut line = format!("  {:<9}", tag);
            for (ri, &r) in rs.iter().enumerate() {
                let s = rep.time(nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), r).unwrap());
                rep.add(&format!("{}/{}", tag, name), r, s);
                pass[mi][ri] += mult * s;
                line += &format!(" {:>8.1}", s * 1e6);
            }
            println!("{}", line);
            *nv.options_mut() = saved.clone();
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    if complete {
        println!("ternary linears of a 64-layer pass + head (ms):");
        for (mi, tag) in ["fx_exact", "fx_old", "fx_new"].into_iter().enumerate() {
            if !modes.contains(&tag[3..]) {
                continue;
            }
            let mut line = format!("  {:<9}", tag);
            for (ri, &r) in rs.iter().enumerate() {
                rep.add(&format!("{}_pass/linears", tag), r, pass[mi][ri]);
                line += &format!(" {:>8.2}", pass[mi][ri] * 1e3);
            }
            println!("{}", line);
        }
    }
    println!("R = {:?}; host load at the end {}", rs, load_avg());
}
