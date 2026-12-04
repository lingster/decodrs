//! `Qwen4Ops::q4_select` on the NVIDIA backend.
//!
//! * Against a host model of the device arithmetic (`emu::score_dev`: f32
//!   fma chains over the dims in order): the selected pools must be exactly
//!   the model's top `n_top` (ties to the lower pool index), every row.
//! * Against the CPU definition (f64 dot products): the same set, except
//!   where the CPU's scores of the swapped pools lie within the measured
//!   device-vs-CPU score difference of the CPU's own threshold (a near-tie).
//!   The worst score difference and the number of such swaps are printed.
//! * Rows with no more than `n_top` visible pools leave their output alone.

#[path = "q4_attn_common/mod.rs"]
mod q4;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use q4::emu::{scores, top};
use q4::ops::{get_u32, pool_bytes, select, upload};
use q4::{Cfg, Host};

/// Select on both backends; checks; returns the device's selection.
fn run(cpu: &mut CpuBackend, nv: &mut NvBackend, cfg: Cfg, seqs: &[(usize, usize)]) -> Vec<u32> {
    let h = Host::new(cfg, seqs);
    let (dc, dn) = (upload(cpu, &h), upload(nv, &h));
    select(cpu, &h, &dc, None).unwrap();
    select(nv, &h, &dn, None).unwrap();
    let nt = cfg.n_top;
    let (sc, sn) = (get_u32(cpu, dc.sel, h.n_rows * nt), get_u32(nv, dn.sel, h.n_rows * nt));
    let pool = pool_bytes(nv, &h, &dn);
    let (mut worst, mut worst_rel, mut swaps, mut sel_rows) = (0f32, 0f32, 0, 0);
    for (t, s) in scores(&h, &pool, &h.iq).into_iter().enumerate() {
        let (want_c, got) = (&sc[t * nt..][..nt], &sn[t * nt..][..nt]);
        let Some((dev, cpu_s)) = s else {
            assert!(got.iter().all(|&x| x == u32::MAX), "row {t} (p {}): dense row written", h.pos[t]);
            continue;
        };
        sel_rows += 1;
        assert_eq!(got, &top(&dev, nt)[..], "row {t} (p {}): not the device scores' top {nt}", h.pos[t]);
        assert_eq!(want_c, &top(&cpu_s, nt)[..], "row {t}: the CPU backend disagrees with its own model");
        let d = dev.iter().zip(&cpu_s).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let mx = cpu_s.iter().copied().fold(0f32, f32::max);
        worst = worst.max(d);
        worst_rel = worst_rel.max(d / mx.max(f32::MIN_POSITIVE));
        if got != want_c {
            let mut sorted = cpu_s.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let thr = sorted[nt - 1];
            for &j in got.iter().filter(|j| !want_c.contains(j)).chain(want_c.iter().filter(|j| !got.contains(j))) {
                let gap = (cpu_s[j as usize] - thr).abs();
                assert!(gap <= 2.0 * d, "row {t}: pool {j} swapped {gap:e} from the threshold, scores differ by {d:e}");
                swaps += 1;
            }
        }
    }
    eprintln!("{seqs:?} n_top {nt} ties {}: {sel_rows} rows selected, score |dev - cpu| <= {worst:e} ({worst_rel:e} of the row max), {swaps} near-tie swaps", cfg.ties);
    sn
}

#[test]
fn small_budget_rows_and_sequences() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    run(&mut cpu, &mut nv, Cfg::new(8), &[(40, 1)]);
    run(&mut cpu, &mut nv, Cfg::new(8), &[(3, 64)]);
    let seqs = [(40, 1), (100, 5), (3, 30), (31, 2), (1000, 3)];
    for pr in [16, 48, 256] {
        run(&mut cpu, &mut nv, Cfg { page_rows: pr, ..Cfg::new(8) }, &seqs);
    }
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::new(1) }, &seqs);
}

#[test]
fn budget_edge() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    // p = 2046..2056: 511 .. 514 visible pools against 512
    run(&mut cpu, &mut nv, Cfg::new(512), &[(2046, 11)]);
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::new(512) }, &[(2050, 1), (2051, 1), (2046, 3), (2055, 2)]);
    // small budget edge: 8 pools = positions 0..31
    run(&mut cpu, &mut nv, Cfg::new(8), &[(30, 10)]);
}

#[test]
fn exact_ties() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    // keys repeat every 7 pools and every 5th is zero: bit-equal scores
    run(&mut cpu, &mut nv, Cfg { ties: true, ..Cfg::new(8) }, &[(200, 3), (60, 4)]);
    run(&mut cpu, &mut nv, Cfg { ties: true, ..Cfg::new(5) }, &[(39, 2)]);
    run(&mut cpu, &mut nv, Cfg { ties: true, ..Cfg::new(512) }, &[(4000, 2), (2052, 1)]);
}

#[test]
fn long_context() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    run(&mut cpu, &mut nv, Cfg::new(512), &[(20000, 2), (5000, 1)]);
    // 16,384 pools: the top-k's keys in registers; 17,500: from global memory
    run(&mut cpu, &mut nv, Cfg::new(512), &[(65535, 1)]);
    run(&mut cpu, &mut nv, Cfg::new(512), &[(69999, 1)]);
}

/// A row's selection is the same alone as in a call with other rows.
#[test]
fn row_bits_independent_of_the_call() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let cfg = Cfg { page_rows: 16, ..Cfg::new(8) };
    let seqs = [(60, 6), (40, 1), (2, 3), (300, 2)];
    let all = run(&mut cpu, &mut nv, cfg, &seqs);
    let h = Host::new(cfg, &seqs);
    for r in 0..h.n_rows {
        let hr = h.only_row(r);
        let d = upload(&mut nv, &hr);
        select(&mut nv, &hr, &d, None).unwrap();
        assert_eq!(get_u32(&mut nv, d.sel, 8), &all[r * 8..][..8], "row {r} differs alone");
    }
}
