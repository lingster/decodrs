//! `Qwen4Ops::q4_attention` on the NVIDIA backend against the CPU definition
//! on identical inputs (cache rows written, everything else poisoned with
//! NaN; selections chosen on the host), and a row's bits against the same
//! row in other calls.
//!
//! Tolerance: |gpu - cpu| <= 2e-5 + 2e-4 |cpu|, as for the Inkling
//! attention: both read the same f16 keys and values and differ in
//! summation order (the CPU sums the 256-dim dot products in f64, the
//! softmax in f32 over the whole list; the kernel in f32 per chunk of 256
//! entries, merged in order) and in exp (ex2.approx, 2 ulp). A wrong key,
//! position or gate moves outputs by 1e-2 or more.

mod common;
#[path = "q4_attn_common/mod.rs"]
mod q4;

use common::{assert_close, worst};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;
use q4::ops::{attention, get, upload, u32s, Dev};
use q4::{Cfg, Host, Rng, HD, RATIO};

const RTOL: f32 = 2e-4;
const ATOL: f32 = 2e-5;

/// A host selection per row with more than `n_top` visible pools (else
/// u32::MAX): random pools, ascending; never the row's own pool when
/// `skip_own` (the current position's complete pool left out).
fn choose(h: &Host, skip_own: bool) -> Vec<u32> {
    let nt = h.cfg.n_top;
    let mut g = Rng(0x5EED ^ h.n_rows as u64);
    let mut sel = vec![u32::MAX; h.n_rows * nt];
    for t in 0..h.n_rows {
        let p = h.pos[t] as usize;
        let n_vis = (p + 1) / RATIO;
        if n_vis <= nt {
            continue;
        }
        let own = if (p + 1) % RATIO == 0 && skip_own { Some(p / RATIO) } else { None };
        let mut pools: Vec<usize> = (0..n_vis).filter(|&j| Some(j) != own).collect();
        for i in 0..nt {
            let k = i + (g.next() as usize) % (pools.len() - i);
            pools.swap(i, k);
        }
        let mut s: Vec<u32> = pools[..nt].iter().map(|&j| j as u32).collect();
        s.sort_unstable();
        sel[t * nt..][..nt].copy_from_slice(&s);
    }
    sel
}

fn with_sel(be: &mut dyn Backend, h: &Host, sel: &[u32]) -> Dev {
    let d = upload(be, h);
    Dev { sel: u32s(be, sel), ..d }
}

fn run_h(cpu: &mut CpuBackend, nv: &mut NvBackend, h: &Host, sel: Option<&[u32]>) -> Vec<f32> {
    let s = sel.map(|s| s.to_vec()).unwrap_or_else(|| vec![u32::MAX; h.n_rows * h.cfg.n_top]);
    let (dc, dn) = (with_sel(cpu, h, &s), with_sel(nv, h, &s));
    attention(cpu, h, &dc, None, sel.is_some()).unwrap();
    attention(nv, h, &dn, None, sel.is_some()).unwrap();
    let n = h.n_rows * h.cfg.nh * HD;
    let (want, got) = (get(cpu, dc.out, n), get(nv, dn.out, n));
    let (w, i) = worst(&got, &want, RTOL, ATOL);
    eprintln!("{:?} n_top {} sel {}: worst {w:.3} of tolerance at {i}", h.seqs, h.cfg.n_top, sel.is_some());
    assert_close(&format!("q4_attention {:?}", h.seqs), &got, &want, RTOL, ATOL);
    got
}

/// Dense (`sel = false`) or with a host selection.
fn run(cpu: &mut CpuBackend, nv: &mut NvBackend, cfg: Cfg, seqs: &[(usize, usize)], sel: bool) -> Vec<f32> {
    let h = Host::new(cfg, seqs);
    let s = choose(&h, true);
    run_h(cpu, nv, &h, sel.then_some(&s[..]))
}

#[test]
fn dense() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    run(&mut cpu, &mut nv, Cfg::new(512), &[(0, 1)], false);
    run(&mut cpu, &mut nv, Cfg::new(512), &[(700, 1), (2050, 1)], false);
    run(&mut cpu, &mut nv, Cfg::new(512), &[(300, 64)], false);
    let seqs = [(0, 1), (5, 1), (1500, 1), (2047, 3), (300, 17), (4000, 2)];
    for pr in [16, 48] {
        run(&mut cpu, &mut nv, Cfg { page_rows: pr, ..Cfg::new(512) }, &seqs, false);
    }
}

#[test]
fn gathered_small_budget_tails_and_pages() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    // rows at every phase of (p + 1) % 4: tails of 0..3 positions
    run(&mut cpu, &mut nv, Cfg::new(8), &[(100, 8)], true);
    let seqs = [(40, 1), (3, 40), (31, 2), (1000, 3), (257, 5)];
    for pr in [16, 48, 256] {
        run(&mut cpu, &mut nv, Cfg { page_rows: pr, ..Cfg::new(8) }, &seqs, true);
    }
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::new(1) }, &seqs, true);
}

#[test]
fn budget_edge_and_long_context() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    run(&mut cpu, &mut nv, Cfg::new(512), &[(2046, 11)], true);
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::new(512) }, &[(2050, 1), (2051, 1), (2055, 2)], true);
    run(&mut cpu, &mut nv, Cfg::new(512), &[(20000, 2), (5000, 1), (100, 1)], true);
    run(&mut cpu, &mut nv, Cfg::new(512), &[(5000, 2)], false);
}

/// Every cache row a gathered row may not read is poisoned: positions
/// outside its list, including its own complete pool when not selected.
#[test]
fn unselected_rows_are_never_read() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    for (p, nt) in [(103, 8), (102, 8), (2055, 512), (4003, 512)] {
        let mut h = Host::new(Cfg::new(nt), &[(p, 1)]);
        let sel = choose(&h, true);
        let mut keep = vec![false; p + 1];
        sel.iter().for_each(|&j| (0..RATIO).for_each(|i| keep[j as usize * RATIO + i] = true));
        (((p + 1) / RATIO * RATIO)..=p).for_each(|q| keep[q] = true);
        assert!(!keep[p] || (p + 1) % RATIO != 0);
        for q in (0..=p).filter(|&q| !keep[q]) {
            for v in [false, true] {
                let at = h.kv_at(0, q, v);
                h.pool[at..at + q4::KVW * 2].fill(q4::POISON);
            }
        }
        let out = run_h(&mut cpu, &mut nv, &h, Some(&sel));
        assert!(out.iter().all(|x| x.is_finite()));
    }
}

/// A row's output is the same bits alone as in a call with other rows.
#[test]
fn row_bits_independent_of_the_call() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    for (cfg, sel) in [(Cfg { page_rows: 16, ..Cfg::new(8) }, true), (Cfg { page_rows: 48, ..Cfg::new(512) }, false)] {
        let seqs = [(60, 6), (40, 1), (2, 3), (700, 2)];
        let h = Host::new(cfg, &seqs);
        let s = choose(&h, false);
        let all = run_h(&mut cpu, &mut nv, &h, sel.then_some(&s[..]));
        let w = cfg.nh * HD;
        for r in 0..h.n_rows {
            let hr = h.only_row(r);
            let d = with_sel(&mut nv, &hr, &s[r * cfg.n_top..][..cfg.n_top]);
            attention(&mut nv, &hr, &d, None, sel).unwrap();
            let got = get(&mut nv, d.out, w);
            assert!(got.iter().zip(&all[r * w..][..w]).all(|(a, b)| a.to_bits() == b.to_bits()), "row {r} differs alone");
        }
    }
}

/// Block offsets past 4 GiB: the same rows at low and high block ids.
#[test]
fn pool_beyond_4_gib() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let (free, _) = nv.mem_info().unwrap();
    if free < (5usize << 30) {
        eprintln!("skipped: {} MiB free", free >> 20);
        return;
    }
    let h = Host::new(Cfg::new(512), &[(2100, 3)]);
    let s = choose(&h, true);
    let d = with_sel(&mut nv, &h, &s);
    attention(&mut nv, &h, &d, None, true).unwrap();
    let low = get(&mut nv, d.out, 3 * h.cfg.nh * HD);
    let shift = ((17usize << 28) / h.block_bytes) as u32 + 1;
    let big = nv.alloc(h.pool.len() + shift as usize * h.block_bytes).unwrap();
    nv.upload(big.at(shift as usize * h.block_bytes), &h.pool).unwrap();
    let table: Vec<u32> = h.table.iter().map(|b| b + shift).collect();
    let tb: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
    nv.upload(d.table, &tb).unwrap();
    let d2 = Dev { pool: big.into(), ..d };
    attention(&mut nv, &h, &d2, None, true).unwrap();
    let high = get(&mut nv, d2.out, 3 * h.cfg.nh * HD);
    assert!(low.iter().zip(&high).all(|(a, b)| a.to_bits() == b.to_bits()), "blocks past 4 GiB differ");
}

/// Qwen4-35B-A3B: 16 query heads over 2 KV heads (8 per KV head).
#[test]
fn sixteen_query_heads() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let c16 = |n_top| Cfg { nh: 16, ..Cfg::new(n_top) };
    run(&mut cpu, &mut nv, c16(512), &[(0, 1), (700, 1), (2050, 1), (300, 17)], false);
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..c16(8) }, &[(100, 8), (40, 1), (3, 40)], true);
    run(&mut cpu, &mut nv, c16(512), &[(2046, 11), (20000, 2)], true);
    // unselected rows poisoned
    let mut h = Host::new(c16(8), &[(103, 1)]);
    let sel = choose(&h, true);
    let mut keep = vec![false; 104];
    sel.iter().for_each(|&j| (0..RATIO).for_each(|i| keep[j as usize * RATIO + i] = true));
    for q in (0..=103).filter(|&q| !keep[q]) {
        for v in [false, true] {
            let at = h.kv_at(0, q, v);
            h.pool[at..at + q4::KVW * 2].fill(q4::POISON);
        }
    }
    run_h(&mut cpu, &mut nv, &h, Some(&sel));
    // a row alone gives the same bits
    let h = Host::new(Cfg { page_rows: 16, ..c16(8) }, &[(60, 6), (40, 1), (700, 2)]);
    let s = choose(&h, false);
    let all = run_h(&mut cpu, &mut nv, &h, Some(&s));
    let w = 16 * HD;
    for r in 0..h.n_rows {
        let hr = h.only_row(r);
        let d = with_sel(&mut nv, &hr, &s[r * 8..][..8]);
        attention(&mut nv, &hr, &d, None, true).unwrap();
        let got = get(&mut nv, d.out, w);
        assert!(got.iter().zip(&all[r * w..][..w]).all(|(a, b)| a.to_bits() == b.to_bits()), "16 heads: row {r} differs alone");
    }
}
