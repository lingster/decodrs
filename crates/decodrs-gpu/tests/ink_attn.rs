//! `InklingOps::ink_attention` on the NVIDIA backend against the CPU
//! definition, on identical inputs (keys and values already in the paged
//! pool, everything a row may not see poisoned with NaN), and a row's bits
//! against the same row in other calls.
//!
//! Tolerance: |gpu - cpu| <= 2e-5 + 2e-4 |cpu|. Both read the same f16 keys
//! and values; they differ in summation order (the CPU sums the 128-dim
//! dot products and the softmax denominator in f64, the kernel in f32 over
//! chunks of 256 keys merged in order) and in exp (ex2.approx, 2 ulp). Over
//! up to 20,000 keys that is ~1e-5 relative; the bound leaves room without
//! hiding a wrong bias, sink or window edge, each of which moves outputs by
//! 1e-2 or more.

mod common;
#[path = "ink_attn_common/mod.rs"]
mod ink_attn_common;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::Backend;
use common::{assert_close, backends, worst};
use ink_attn_common::{attention, upload, Cfg, Host, HD, NH};

const RTOL: f32 = 2e-4;
const ATOL: f32 = 2e-5;

fn run(cpu: &mut CpuBackend, nv: &mut NvBackend, cfg: Cfg, seqs: &[(usize, usize)]) -> Vec<f32> {
    let h = Host::new(cfg, seqs);
    let (dc, dn) = (upload(cpu, &h), upload(nv, &h));
    attention(cpu, &h, &dc).unwrap();
    attention(nv, &h, &dn).unwrap();
    let want = cpu.download_f32(dc.out, h.n_rows * NH * HD).unwrap();
    let got = nv.download_f32(dn.out, h.n_rows * NH * HD).unwrap();
    let (w, i) = worst(&got, &want, RTOL, ATOL);
    eprintln!("{seqs:?} window {}: worst {w:.3} of tolerance at {i}", cfg.window);
    assert_close(&format!("ink_attention {seqs:?} window {}", cfg.window), &got, &want, RTOL, ATOL);
    got
}

#[test]
fn one_row() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    run(&mut cpu, &mut nv, Cfg::sliding(), &[(700, 1)]);
    run(&mut cpu, &mut nv, Cfg::full(), &[(700, 1)]);
    run(&mut cpu, &mut nv, Cfg { gate: false, ..Cfg::full() }, &[(0, 1)]);
}

#[test]
fn rows_of_one_sequence() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    run(&mut cpu, &mut nv, Cfg::full(), &[(300, 64)]);
    run(&mut cpu, &mut nv, Cfg::sliding(), &[(1900, 128)]);
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::sliding() }, &[(0, 256)]);
}

#[test]
fn several_sequences_pages_and_ring() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let seqs = [(0, 1), (5, 1), (1500, 1), (2047, 3), (300, 17), (4000, 2)];
    // pages of 16 rows: a row's keys cross many pages, the ring wraps
    run(&mut cpu, &mut nv, Cfg { page_rows: 16, ..Cfg::sliding() }, &seqs);
    run(&mut cpu, &mut nv, Cfg { page_rows: 32, ..Cfg::full() }, &seqs);
    // pages that are not a power of two
    run(&mut cpu, &mut nv, Cfg { page_rows: 48, ..Cfg::sliding() }, &seqs);
    run(&mut cpu, &mut nv, Cfg { page_rows: 48, ..Cfg::full() }, &seqs);
}

#[test]
fn window_and_extent_edges() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let seqs: Vec<(usize, usize)> = [1021, 1022, 1023, 1024, 1025, 1279, 1280, 2048].iter().map(|&p| (p, 1)).collect();
    run(&mut cpu, &mut nv, Cfg::sliding(), &seqs);
    run(&mut cpu, &mut nv, Cfg { page_rows: 64, ..Cfg::sliding() }, &seqs);
    // full slots: keys 1024 and more back carry -sink only
    run(&mut cpu, &mut nv, Cfg::full(), &seqs);
}

#[test]
fn long_full_context() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    run(&mut cpu, &mut nv, Cfg::full(), &[(20000, 2), (511, 1)]);
}

/// A row's output is the same bits alone, with its own sequence, and in a
/// call with other sequences and other row counts.
#[test]
fn row_bits_independent_of_the_call() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    for cfg in [Cfg { page_rows: 16, ..Cfg::sliding() }, Cfg { page_rows: 32, ..Cfg::full() }] {
        let seqs = [(3000, 5), (10, 1), (1023, 40), (0, 2)];
        let all = run(&mut cpu, &mut nv, cfg, &seqs);
        let w = NH * HD;
        let mut row = 0;
        for &(start, n) in &seqs {
            for i in 0..n {
                // the same sequence and pool, this row alone in the call
                let mut h = Host::new(cfg, &seqs);
                let s = h.seqs.iter().position(|x| *x == (start, n)).unwrap();
                h.n_rows = 1;
                h.pos = vec![(start + i) as u32];
                h.seq = vec![s as u32];
                h.span = h.seqs.iter().enumerate().flat_map(|(j, _)| if j == s { [0, 1] } else { [0, 0] }).collect();
                for (x, wd) in [(&mut h.q, w), (&mut h.gate, w), (&mut h.r, NH * 16), (&mut h.sink, NH)] {
                    *x = x[(row + i) * wd..][..wd].to_vec();
                }
                let d = upload(&mut nv, &h);
                let d = ink_attn_common::Dev { rows: decodrs_gpu::ink::InkRows { max_kv: start + i + 1, max_seq_rows: 1, ..d.rows }, ..d };
                attention(&mut nv, &h, &d).unwrap();
                let got = nv.download_f32(d.out, w).unwrap();
                let want = &all[(row + i) * w..][..w];
                assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "row {} of ({start}, {n}) differs alone", i);
            }
            row += n;
        }
    }
}

/// Block offsets past 4 GiB: the same rows at low and at high block ids
/// give the same bits.
#[test]
fn pool_beyond_4_gib() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let (free, _) = nv.mem_info().unwrap();
    if free < (5usize << 30) {
        eprintln!("skipped: {} MiB free", free >> 20);
        return;
    }
    let cfg = Cfg::full();
    let seqs = [(2100, 3)];
    let h = Host::new(cfg, &seqs);
    let d = upload(&mut nv, &h);
    attention(&mut nv, &h, &d).unwrap();
    let low = nv.download_f32(d.out, 3 * NH * HD).unwrap();
    // a second pool with every block moved up by 4.25 GiB worth of blocks
    let shift = ((17usize << 28) / h.block_bytes) as u32 + 1;
    let big = nv.alloc(h.pool.len() + shift as usize * h.block_bytes).unwrap();
    nv.copy(d.pool, big.at(shift as usize * h.block_bytes), h.pool.len()).unwrap();
    let table: Vec<u32> = h.table.iter().map(|b| b + shift).collect();
    let tb: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
    nv.upload(d.table, &tb).unwrap();
    let d2 = ink_attn_common::Dev { pool: big.into(), ..d };
    attention(&mut nv, &h, &d2).unwrap();
    let high = nv.download_f32(d2.out, 3 * NH * HD).unwrap();
    assert!(low.iter().zip(&high).all(|(a, b)| a.to_bits() == b.to_bits()), "blocks past 4 GiB differ");
}
