//! `InklingOps::ink_attn_prep` on the NVIDIA backend against the CPU
//! definition: queries and relative queries (in place), the appended f16
//! key/value rows (the whole pool: nothing else may change), the conv
//! histories (bit for bit: they are copies of raw inputs), then attention
//! after prep end to end.
//!
//! Tolerances: q and r within 1e-6 relative (the kernel sums squares in f32
//! over a fixed tree, the CPU in f64; tau uses lg2.approx); pool values
//! within one f16 step (2^-10 relative: a K or V value within 1e-7 of a
//! rounding boundary may round the other way) plus 1e-6 absolute.

mod common;
#[path = "ink_attn_common/mod.rs"]
mod ink_attn_common;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;
use common::{assert_close, backends, worst};
use ink_attn_common::{attention, pool_f32, prep, upload, Cfg, Host, HD, NH, NREL};

fn check_prep(cpu: &mut CpuBackend, nv: &mut NvBackend, cfg: Cfg, seqs: &[(usize, usize)]) {
    let cfg = Cfg { prefill_rows: false, ..cfg };
    let h = Host::new(cfg, seqs);
    let (dc, dn) = (upload(cpu, &h), upload(nv, &h));
    prep(cpu, &h, &dc).unwrap();
    prep(nv, &h, &dn).unwrap();
    let what = |x: &str| format!("ink_attn_prep {x} {seqs:?} window {} dyn {}", cfg.window, cfg.dyn_taps);
    for (name, v, n) in [("q", dc.q, h.n_rows * NH * HD), ("r", dc.r, h.n_rows * NH * NREL)] {
        let want = cpu.download_f32(v, n).unwrap();
        let got = nv.download_f32(if name == "q" { dn.q } else { dn.r }, n).unwrap();
        eprintln!("{}: worst {:.3} of tolerance", what(name), worst(&got, &want, 1e-6, 1e-7).0);
        assert_close(&what(name), &got, &want, 1e-6, 1e-7);
    }
    let (want, got) = (pool_f32(cpu, &h, &dc), pool_f32(nv, &h, &dn));
    let differ = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())).count();
    eprintln!("{}: {differ} of {} values differ", what("pool"), got.len());
    assert_close(&what("pool"), &got, &want, 1.0 / 1024.0, 1e-6);
    let n = h.conv.len();
    let (want, got) = (cpu.download_f32(dc.conv, n).unwrap(), nv.download_f32(dn.conv, n).unwrap());
    assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "{}", what("conv history"));
}

#[test]
fn decode_rows_of_several_sequences() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let seqs = [(0, 1), (1, 1), (2, 1), (3, 1), (700, 1), (1023, 1), (1024, 1)];
    check_prep(&mut cpu, &mut nv, Cfg::sliding(), &seqs);
    check_prep(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::full() }, &seqs);
}

#[test]
fn prompt_rows_and_histories() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    // spans of 1, 2, 3, 8, 9 and 64 rows: every history case, CTAs of 8 rows
    let seqs = [(100, 64), (5000, 1), (7, 2), (40, 3), (0, 8), (900, 9)];
    check_prep(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::full() }, &seqs);
    check_prep(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::sliding() }, &seqs);
    check_prep(&mut cpu, &mut nv, Cfg { dyn_taps: false, page_rows: 48, ..Cfg::full() }, &seqs);
    check_prep(&mut cpu, &mut nv, Cfg { dyn_taps: true, ..Cfg::sliding() }, &[(1000, 256)]);
}

#[test]
fn tau_past_the_floor() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let seqs = [(8189, 5), (9000, 1), (20000, 1), (65000, 2)];
    check_prep(&mut cpu, &mut nv, Cfg { page_rows: 256, ..Cfg::full() }, &seqs);
}

/// Prep then attention on each backend: the appended rows feed attention.
#[test]
fn prep_then_attention() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    for cfg in [Cfg { page_rows: 32, ..Cfg::full() }, Cfg { page_rows: 16, ..Cfg::sliding() }] {
        let cfg = Cfg { prefill_rows: false, ..cfg };
        let h = Host::new(cfg, &[(300, 20), (0, 1), (1100, 1)]);
        let (dc, dn) = (upload(&mut cpu, &h), upload(&mut nv, &h));
        prep(&mut cpu, &h, &dc).unwrap();
        prep(&mut nv, &h, &dn).unwrap();
        attention(&mut cpu, &h, &dc).unwrap();
        attention(&mut nv, &h, &dn).unwrap();
        let n = h.n_rows * NH * HD;
        let (want, got) = (cpu.download_f32(dc.out, n).unwrap(), nv.download_f32(dn.out, n).unwrap());
        // the two caches may differ by an f16 step in a few values
        assert_close(&format!("prep then attention, window {}", cfg.window), &got, &want, 2e-3, 2e-4);
    }
}
