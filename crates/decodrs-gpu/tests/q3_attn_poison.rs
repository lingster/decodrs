//! The prompt-row attention kernel (`q3_attn_pf`) against stale state: the
//! registers of every SM are filled with NaN before the call
//! (`poison_registers_for_tests`) and the output starts as NaN. A register
//! read before it is written, or an output element left unwritten, gives NaN
//! or different bits; ragged spans (positions not multiples of 32 or 64,
//! single rows, warps without rows) are where such reads hide. The result
//! must equal the unpoisoned call bit for bit.

mod common;
#[path = "q3_common/mod.rs"]
mod q3_common;

use common::backends;
use decodrs_gpu::q3::{Q3Attn, Qwen3Ops};
use decodrs_gpu::Backend;
use q3_common::*;

fn run(nv: &mut decodrs_gpu::nv::NvBackend, h: &Host, poison: bool) -> Vec<f32> {
    let d = upload(nv, h);
    let nan: Vec<f32> = vec![f32::NAN; h.n_rows * QW];
    let out = nv.alloc_f32(&nan).unwrap();
    let a = Q3Attn { rows: &d.rows, q: d.x, kv: d.kv, out: out.into(), n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / (HD as f32).sqrt(), shared_keys: 0, decode_rows: 0, carry: None };
    if poison {
        nv.poison_registers_for_tests().unwrap();
    }
    nv.q3_attention(&a).unwrap();
    let v = nv.download_f32(out.into(), h.n_rows * QW).unwrap();
    nv.free(out).unwrap();
    release(nv, d);
    v
}

#[test]
fn prompt_rows_against_poisoned_registers() {
    let Some((_, mut nv)) = backends() else { return };
    nv.set_q3_attn_pf(Some(true));
    for (k, seqs) in [vec![(0, 1)], vec![(3, 5), (63, 2), (64, 1), (100, 61)], vec![(31, 33), (0, 129), (1999, 3)]].into_iter().enumerate() {
        let h = Host::new(&seqs, 16, QW, 20 + k as u64);
        let clean = run(&mut nv, &h, false);
        assert!(clean.iter().all(|x| x.is_finite()), "{seqs:?}: unwritten or non-finite output");
        let poisoned = run(&mut nv, &h, true);
        assert!(poisoned == clean, "{seqs:?}: poisoned registers change the result");
    }
}

#[test]
fn decode_rows_against_poisoned_registers() {
    let Some((_, mut nv)) = backends() else { return };
    nv.set_q3_attn_dec(Some(true));
    // decode rows (some past a shared prefix of 512 positions, ragged groups), then a prompt row
    for shared in [0usize, 512] {
        // the row at 5 only without the prefix (shared keys lie below every row)
        let mut seqs: Vec<(usize, usize)> = vec![(600, 1), (513, 1), (700, 1), (1999, 1), (800, 1), (901, 1), (530, 1), (640, 1), (777, 1)];
        if shared == 0 {
            seqs.push((5, 1));
        }
        seqs.push((520, 1));
        let mut h = Host::new(&seqs, 16, QW, 40);
        if shared > 0 {
            let t0 = 2 * h.n_rows + 2 * h.seqs.len();
            for s in 1..h.seqs.len() {
                for e in 0..shared / 16 {
                    h.words[t0 + s * h.stride + e] = h.words[t0 + e];
                }
            }
        }
        let nd = seqs.len() - 1;
        let run_dec = |nv: &mut decodrs_gpu::nv::NvBackend, poison: bool| {
            let d = upload(nv, &h);
            let out = nv.alloc_f32(&vec![f32::NAN; h.n_rows * QW]).unwrap();
            let a = Q3Attn { rows: &d.rows, q: d.x, kv: d.kv, out: out.into(), n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / (HD as f32).sqrt(), shared_keys: shared, decode_rows: nd, carry: None };
            if poison {
                nv.poison_registers_for_tests().unwrap();
            }
            nv.q3_attention(&a).unwrap();
            let v = nv.download_f32(out.into(), h.n_rows * QW).unwrap();
            nv.free(out).unwrap();
            release(nv, d);
            v
        };
        let clean = run_dec(&mut nv, false);
        assert!(clean.iter().all(|x| x.is_finite()), "shared {shared}: unwritten or non-finite output");
        assert!(run_dec(&mut nv, true) == clean, "shared {shared}: poisoned registers change the result");
    }
}
