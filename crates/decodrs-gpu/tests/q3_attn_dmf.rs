//! The few-row variant of the decode attention kernel (`q3_attn_dmf`,
//! `NvBackend::set_q3_attn_few`): it changes loads only (the page table read
//! once per chunk, the next block's K | V copies in flight during the
//! current block's arithmetic), so every decode row must have the bits of
//! `q3_attn_dm`:
//!
//! * every position 0..2047 in calls of 1 to 16 rows over one pool;
//! * rows past a shared prefix (groups on shared chunks), beside prompt rows;
//! * with the SMs' registers poisoned, and call after call (a copy still in
//!   flight when its buffer is read, or a buffer reused too early, would
//!   show as different bits here).

mod common;
#[path = "q3_common/mod.rs"]
mod q3_common;

use common::backends;
use decodrs_gpu::ink::InkRows;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q3::{Q3Attn, Qwen3Ops};
use decodrs_gpu::Backend;
use q3_common::*;

/// `DECODRS_Q3_DMF_QUICK=1`: a reduced run for the (slow) compute-sanitizer:
/// calls around every chunk and block edge instead of every position, few repetitions.
fn quick() -> bool {
    std::env::var("DECODRS_Q3_DMF_QUICK").is_ok_and(|v| v == "1")
}

fn attn(nv: &mut NvBackend, d: &Dev, n_rows: usize, shared_keys: usize, decode_rows: usize, few: bool, poison: bool) -> Vec<f32> {
    nv.set_q3_attn_dec(Some(true));
    nv.set_q3_attn_few(Some(few));
    let out = nv.alloc_f32(&vec![f32::NAN; n_rows * QW]).unwrap();
    let a = Q3Attn { rows: &d.rows, q: d.x, kv: d.kv, out: out.into(), n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / (HD as f32).sqrt(), shared_keys, decode_rows, carry: None };
    if poison {
        nv.poison_registers_for_tests().unwrap();
    }
    nv.q3_attention(&a).unwrap();
    let v = nv.download_f32(out.into(), n_rows * QW).unwrap();
    nv.free(out).unwrap();
    v
}

/// Make the first `n` positions of every sequence the same pages (a shared prefix).
fn share_prefix(h: &mut Host, n: usize) {
    let t0 = 2 * h.n_rows + 2 * h.seqs.len();
    for s in 1..h.seqs.len() {
        for e in 0..n / h.page_rows {
            h.words[t0 + s * h.stride + e] = h.words[t0 + e];
        }
    }
}

#[test]
fn every_position_in_calls_of_1_to_16_rows_has_the_bits_of_q3_attn_dm() {
    let Some((_, mut nv)) = backends() else { return };
    // one pool of 16 sequences' pages for positions 0..2047, uploaded once;
    // each call brings its own positions and queries
    let base = Host::new(&[(2047, 1); 16], 16, QW, 51);
    let pool = upload(&mut nv, &base);
    let table = &base.words[2 * 16 + 2 * 16..];
    let mut rng = decodrs_gpu::host::Rng(52);
    let mut calls = 0u64;
    let mut call = |nv: &mut NvBackend, pos: &[usize]| {
        let n = pos.len();
        let mut words: Vec<u32> = pos.iter().map(|&p| p as u32).collect();
        words.extend(0..n as u32);
        words.extend((0..n as u32).flat_map(|i| [i, 1]));
        words.extend(&table[..n * base.stride]);
        let meta = nv.alloc(words.len() * 4).unwrap();
        nv.upload(meta.into(), decodrs_gpu::host::u32_bytes(&words)).unwrap();
        let x = nv.alloc_f32(&rng.normals(n * QW, 1.0)).unwrap();
        let rows = InkRows { n_rows: n, n_seqs: n, pos: meta.at(0), seq: meta.at(4 * n), span: meta.at(8 * n), max_kv: pos.iter().max().unwrap() + 1, max_seq_rows: 1 };
        let mut kv = pool.kv;
        kv.table = meta.at(16 * n);
        let d = Dev { rows, kv, x: x.into() };
        let want = attn(nv, &d, n, 0, n, false, false);
        let got = attn(nv, &d, n, 0, n, true, false);
        assert!(want.iter().all(|v| v.is_finite()), "positions {pos:?}: q3_attn_dm left NaN");
        assert!(got == want, "positions {pos:?}: q3_attn_dmf differs from q3_attn_dm");
        nv.free(meta).unwrap();
        nv.free(x).unwrap();
        calls += 1;
    };
    for n in [1usize, 2, 3, 5, 8, 9, 15, 16] {
        if quick() {
            // rows straddling position 0, a block edge and the chunk edges
            for edge in [0usize, 64, 512, 1024, 2047] {
                let p0 = edge.saturating_sub(n / 2);
                call(&mut nv, &(p0..(p0 + n).min(2048)).collect::<Vec<_>>());
            }
            continue;
        }
        let mut p0 = 0;
        while p0 < 2048 {
            let pos: Vec<usize> = (p0..(p0 + n).min(2048)).collect();
            call(&mut nv, &pos);
            p0 += n;
        }
    }
    // positions far apart in one call (rows of 1 to 4 chunks together)
    let mut r2 = decodrs_gpu::host::Rng(53);
    for _ in 0..if quick() { 6 } else { 200 } {
        let n = 1 + (r2.next_u64() % 16) as usize;
        let pos: Vec<usize> = (0..n).map(|_| (r2.next_u64() % 2048) as usize).collect();
        call(&mut nv, &pos);
    }
    eprintln!("{calls} calls");
    assert_eq!(nv.q3_attn_few_calls(), calls, "every call of at most 16 decode rows takes the variant when it is on");
}

#[test]
fn shared_prefix_groups_and_prompt_rows_beside() {
    let Some((_, mut nv)) = backends() else { return };
    for (nd, shared) in [(12usize, 1024usize), (16, 512), (3, 1024), (9, 0)] {
        let mut seqs: Vec<(usize, usize)> = (0..nd).map(|i| (1100 + 53 * i, 1)).collect();
        seqs.extend([(1500, 5), (1030, 3)]);
        let mut h = Host::new(&seqs, 16, QW, 54 + nd as u64);
        share_prefix(&mut h, shared);
        let d = upload(&mut nv, &h);
        let want = attn(&mut nv, &d, h.n_rows, shared, nd, false, false);
        let got = attn(&mut nv, &d, h.n_rows, shared, nd, true, false);
        assert!(got == want, "{nd} decode rows, shared {shared}: q3_attn_dmf differs (decode or prompt rows)");
    }
}

#[test]
fn poisoned_registers_and_repetition_change_nothing() {
    let Some((_, mut nv)) = backends() else { return };
    for (k, shared) in [0usize, 512].into_iter().enumerate() {
        let mut seqs: Vec<(usize, usize)> = vec![(600, 1), (513, 1), (700, 1), (1999, 1), (800, 1), (901, 1), (530, 1), (640, 1), (777, 1), (1023, 1), (1024, 1)];
        if shared == 0 {
            seqs.extend([(5, 1), (0, 1), (63, 1), (64, 1)]);
        }
        let mut h = Host::new(&seqs, 16, QW, 60 + k as u64);
        share_prefix(&mut h, shared);
        let nd = seqs.len();
        let d = upload(&mut nv, &h);
        let want = attn(&mut nv, &d, h.n_rows, shared, nd, false, false);
        assert!(want.iter().all(|x| x.is_finite()));
        assert!(attn(&mut nv, &d, h.n_rows, shared, nd, true, true) == want, "shared {shared}: poisoned registers change q3_attn_dmf");
        for rep in 0..if quick() { 9 } else { 200 } {
            assert!(attn(&mut nv, &d, h.n_rows, shared, nd, true, rep % 50 == 7 || (quick() && rep == 4)) == want, "shared {shared}: repetition {rep} of q3_attn_dmf differs");
        }
    }
}
