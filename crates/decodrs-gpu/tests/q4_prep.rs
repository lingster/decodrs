//! `Qwen4Ops::q4_attn_prep` on the NVIDIA backend against the CPU definition
//! on identical inputs: the queries, the indexer queries and every byte of
//! the cache pool afterwards (K, V, raw keys, completed pools; untouched
//! bytes stay poisoned).
//!
//! The kernel repeats the CPU's operations with explicit rounding; the one
//! difference is the order of the f64 sum of squares in each RMS norm (a
//! tree instead of left to right), which can move the f32 mean by an ulp in
//! rare cases. So: f32 outputs within 1 ulp, f16 cache values within 1 ulp,
//! and the counts of differing values are printed.

#[path = "q4_attn_common/mod.rs"]
mod q4;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;
use q4::ops::{get, pool_bytes, prep, set_pool, upload};
use q4::{Cfg, Host, HD, IH, IHD};

fn ulps(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() || b.is_nan() || (a.is_sign_negative() != b.is_sign_negative() && a != b) {
        return u32::MAX;
    }
    (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
}

/// (max ulps, values differing) of two f32 arrays.
fn diff_f32(a: &[f32], b: &[f32]) -> (u32, usize) {
    a.iter().zip(b).fold((0, 0), |(m, n), (&x, &y)| {
        let u = ulps(x, y);
        (m.max(u), n + (u > 0) as usize)
    })
}

/// (max ulps, values differing) of two pools read as f16 pairs.
fn diff_f16(a: &[u8], b: &[u8]) -> (u32, usize) {
    a.chunks_exact(2).zip(b.chunks_exact(2)).fold((0, 0), |(m, n), (x, y)| {
        let (x, y) = (u16::from_le_bytes([x[0], x[1]]), u16::from_le_bytes([y[0], y[1]]));
        let nan = |v: u16| v & 0x7c00 == 0x7c00 && v & 0x3ff != 0;
        let u = if x == y || (nan(x) && nan(y)) { 0 } else if (x ^ y) & 0x8000 != 0 { u32::MAX } else { (x as i32 - y as i32).unsigned_abs() };
        (m.max(u), n + (u > 0) as usize)
    })
}

/// Prep on both backends; returns the device's (queries, indexer queries, pool).
fn run(cpu: &mut CpuBackend, nv: &mut NvBackend, cfg: Cfg, seqs: &[(usize, usize)]) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let h = Host::new(Cfg { prefill_rows: false, ..cfg }, seqs);
    let (dc, dn) = (upload(cpu, &h), upload(nv, &h));
    prep(cpu, &h, &dc).unwrap();
    prep(nv, &h, &dn).unwrap();
    let (nq, ni) = (h.n_rows * h.cfg.nh * HD, h.n_rows * IH * IHD);
    let (qc, qn) = (get(cpu, dc.q_out, nq), get(nv, dn.q_out, nq));
    let (ic, inn) = (get(cpu, dc.iq_out, ni), get(nv, dn.iq_out, ni));
    let (pc, pn) = (pool_bytes(cpu, &h, &dc), pool_bytes(nv, &h, &dn));
    let (dq, di, dp) = (diff_f32(&qn, &qc), diff_f32(&inn, &ic), diff_f16(&pn, &pc));
    eprintln!("{seqs:?} pages {}: q {dq:?}, iq {di:?}, pool {dp:?} (max ulps, values differing)", cfg.page_rows);
    assert!(qn.iter().chain(&inn).all(|x| x.is_finite()), "unwritten output");
    assert!(dq.0 <= 1 && di.0 <= 1 && dp.0 <= 1, "{seqs:?}: q {dq:?} iq {di:?} pool {dp:?}");
    (qn, inn, pn)
}

#[test]
fn one_row_and_pool_phases() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    for p in [0, 1, 2, 3, 4, 7, 700, 703, 2050, 2051] {
        run(&mut cpu, &mut nv, Cfg::new(512), &[(p, 1)]);
    }
}

#[test]
fn rows_of_one_sequence() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    run(&mut cpu, &mut nv, Cfg::new(512), &[(0, 64)]);
    run(&mut cpu, &mut nv, Cfg::new(512), &[(5, 256)]);
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::new(512) }, &[(2042, 37)]);
}

#[test]
fn several_sequences_and_pages() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    // every phase of (p + 1) % 4 at the call's start and end
    let seqs = [(0, 4), (1, 4), (2, 3), (3, 1), (4, 2), (6, 5), (1500, 7), (2047, 4), (301, 17)];
    for pr in [16, 48, 256] {
        run(&mut cpu, &mut nv, Cfg { page_rows: pr, ..Cfg::new(512) }, &seqs);
    }
}

/// A row's outputs and cache bytes are the same alone as in a call with
/// other rows: the pool after the whole call, then each row alone again.
#[test]
fn row_bits_independent_of_the_call() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let cfg = Cfg { page_rows: 16, prefill_rows: false, ..Cfg::new(512) };
    let seqs = [(6, 9), (0, 1), (1023, 5)];
    let (q_all, iq_all, pool) = run(&mut cpu, &mut nv, cfg, &seqs);
    let h = Host::new(cfg, &seqs);
    for r in 0..h.n_rows {
        let mut hr = h.only_row(r);
        hr.pool = pool.clone();
        let d = upload(&mut nv, &hr);
        set_pool(&mut nv, &d, &pool);
        prep(&mut nv, &hr, &d).unwrap();
        let q = get(&mut nv, d.q_out, h.cfg.nh * HD);
        let iq = get(&mut nv, d.iq_out, IH * IHD);
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same(&q, &q_all[r * h.cfg.nh * HD..][..h.cfg.nh * HD]), "row {r}: queries differ alone");
        assert!(same(&iq, &iq_all[r * IH * IHD..][..IH * IHD]), "row {r}: indexer queries differ alone");
        assert!(pool_bytes(&mut nv, &hr, &d) == pool, "row {r}: the cache differs alone");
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
    let h = Host::new(Cfg { prefill_rows: false, ..Cfg::new(512) }, &[(2045, 7)]);
    let d = upload(&mut nv, &h);
    prep(&mut nv, &h, &d).unwrap();
    let low = (get(&mut nv, d.q_out, 7 * h.cfg.nh * HD), pool_bytes(&mut nv, &h, &d));
    let shift = ((17usize << 28) / h.block_bytes) as u32 + 1;
    let big = nv.alloc(h.pool.len() + shift as usize * h.block_bytes).unwrap();
    let big_at = big.at(shift as usize * h.block_bytes);
    nv.upload(big_at, &h.pool).unwrap();
    let table: Vec<u32> = h.table.iter().map(|b| b + shift).collect();
    let tb: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
    nv.upload(d.table, &tb).unwrap();
    let d2 = q4::ops::Dev { pool: big.into(), ..d };
    prep(&mut nv, &h, &d2).unwrap();
    let mut high = vec![0u8; h.pool.len()];
    nv.download(big_at, &mut high).unwrap();
    assert!(get(&mut nv, d2.q_out, 7 * h.cfg.nh * HD) == low.0, "queries differ");
    assert!(high == low.1, "blocks past 4 GiB differ");
}

/// Qwen4-35B-A3B: 16 query heads over 2 KV heads, the same indexer.
#[test]
fn sixteen_query_heads() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let cfg = Cfg { nh: 16, page_rows: 48, ..Cfg::new(512) };
    run(&mut cpu, &mut nv, cfg, &[(0, 4), (3, 9), (2047, 4), (301, 17)]);
}
