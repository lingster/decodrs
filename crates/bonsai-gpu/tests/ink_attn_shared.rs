//! `InkAttn::shared_keys` on the NVIDIA backend: the chunks of a prefix every
//! sequence shares are read once per group of rows of different sequences.
//! It must not change any bit: a row's output is the same with
//! shared_keys = 0, with any valid shared_keys, and alone in its call; and it
//! matches the CPU definition (which ignores the field) within the tolerance
//! of tests/ink_attn.rs.

mod common;
#[path = "ink_attn_common/mod.rs"]
mod ink_common;

use bonsai_gpu::ink::InkRows;
use bonsai_gpu::nv::NvBackend;
use bonsai_gpu::Backend;
use common::{assert_close, backends};
use ink_common::{attention, upload, Cfg, Dev, Host, HD, NH};

/// Decode rows of several sequences (and a few prompt rows), positions past
/// a 1,536-position prefix in pages every sequence shares.
const SEQS: [(usize, usize); 6] = [(2100, 1), (3000, 2), (1600, 4), (5000, 1), (2047, 3), (1536, 1)];

fn cfg(shared: usize, page_rows: usize) -> Cfg {
    Cfg { shared, page_rows, ..Cfg::full() }
}

fn out(nv: &mut NvBackend, h: &Host) -> Vec<f32> {
    let d = upload(nv, h);
    attention(nv, h, &d).unwrap();
    nv.download_f32(d.out, h.n_rows * NH * HD).unwrap()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn shared_prefix_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    for (shared, pr) in [(1536, 256), (1024, 512), (512, 256)] {
        let h = Host::new(cfg(shared, pr), &SEQS);
        let (dc, dn) = (upload(&mut cpu, &h), upload(&mut nv, &h));
        attention(&mut cpu, &h, &dc).unwrap();
        attention(&mut nv, &h, &dn).unwrap();
        let n = h.n_rows * NH * HD;
        let (want, got) = (cpu.download_f32(dc.out, n).unwrap(), nv.download_f32(dn.out, n).unwrap());
        assert_close(&format!("shared_keys {shared}"), &got, &want, 2e-4, 2e-5);
    }
}

#[test]
fn shared_keys_do_not_change_bits() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    for pr in [256, 512] {
        // the same pool and inputs (the seed and page sharing fixed), only the hint changes
        let base = out(&mut nv, &Host::new(cfg(1536, pr), &SEQS));
        for hint in [0, 512, 1024] {
            let mut h = Host::new(cfg(1536, pr), &SEQS);
            h.cfg.shared = hint;
            assert!(same_bits(&out(&mut nv, &h), &base), "shared_keys {hint} vs 1536 (pages of {pr})");
        }
    }
}

#[test]
fn row_alone_equals_row_in_a_shared_call() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let all = out(&mut nv, &Host::new(cfg(1536, 256), &SEQS));
    let w = NH * HD;
    let mut row = 0;
    for (s, &(start, n)) in SEQS.iter().enumerate() {
        for i in 0..n {
            for hint in [0, 1536] {
                let mut h = Host::new(cfg(1536, 256), &SEQS);
                h.cfg.shared = hint;
                h.n_rows = 1;
                h.pos = vec![(start + i) as u32];
                h.seq = vec![s as u32];
                h.span = (0..SEQS.len()).flat_map(|j| if j == s { [0, 1] } else { [0, 0] }).collect();
                for (x, wd) in [(&mut h.q, w), (&mut h.gate, w), (&mut h.r, NH * 16), (&mut h.sink, NH)] {
                    *x = x[(row + i) * wd..][..wd].to_vec();
                }
                let d = upload(&mut nv, &h);
                let d = Dev { rows: InkRows { max_kv: start + i + 1, max_seq_rows: 1, ..d.rows }, ..d };
                attention(&mut nv, &h, &d).unwrap();
                let got = nv.download_f32(d.out, w).unwrap();
                assert!(same_bits(&got, &all[(row + i) * w..][..w]), "row {i} of sequence {s} alone (hint {hint})");
            }
        }
        row += n;
    }
}
