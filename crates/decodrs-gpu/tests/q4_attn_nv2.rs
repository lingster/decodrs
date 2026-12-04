//! The attention ops through the two-card backend (`Nv2Backend`, forwarding
//! in `src/nv2/ops_q4.rs`): the block's gammas loaded with `q4_load_dense`
//! for a part on card 0 and for one on card 1, then prep, select and
//! attention as the pass runs them, against the CPU backend. Each call runs
//! on the card of its block; the single-card kernels keep nothing global,
//! so both cards give the CPU's queries bit for bit, the same selection and
//! outputs within the attention tolerance. Skipped without two devices.

mod common;
#[path = "q4_attn_common/mod.rs"]
mod q4;

use common::assert_close;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::View;
use q4::ops::{attention, free, get, get_u32, prep, select, upload, Dev};
use q4::{Cfg, Host, HD};

fn dense<B: Qwen4Ops>(be: &mut B, x: &[f32]) -> View {
    let b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    be.q4_load_dense(&b).unwrap().into()
}

/// (queries, selection, output) of the chain on `be`, gammas placed as `part`.
fn chain<B: Qwen4Ops>(be: &mut B, h: &Host, part: usize) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    be.place_hint(part, 49).unwrap();
    let (qn, kn, ikn, iqn) = (dense(be, &h.qn), dense(be, &h.kn), dense(be, &h.ikn), dense(be, &h.iqn));
    let d = Dev { qn, kn, ikn, iqn, ..upload(be, h) };
    prep(be, h, &d).unwrap();
    select(be, h, &d, Some(d.iq_out)).unwrap();
    attention(be, h, &d, Some(d.q_out), true).unwrap();
    let q = get(be, d.q_out, h.n_rows * h.cfg.nh * HD);
    let r = (q, get_u32(be, d.sel, h.n_rows * h.cfg.n_top), get(be, d.out, h.n_rows * h.cfg.nh * HD));
    free(be, &d);
    r
}

#[test]
fn both_cards_match_the_cpu() {
    let Some(mut nv2) = Nv2Backend::try_new() else {
        eprintln!("skipped: two devices needed");
        return;
    };
    let mut cpu = CpuBackend::new();
    let cases = [
        (Cfg { page_rows: 16, ..Cfg::new(8) }, vec![(40, 1), (103, 2), (0, 9)]),
        (Cfg::new(512), vec![(2049, 5), (3000, 1)]),
        // Qwen4-35B-A3B: 16 query heads
        (Cfg { nh: 16, page_rows: 16, ..Cfg::new(8) }, vec![(40, 1), (103, 2), (0, 9)]),
        (Cfg { nh: 16, ..Cfg::new(512) }, vec![(2049, 5), (3000, 1)]),
    ];
    for (cfg, seqs) in cases {
        let h = Host::new(Cfg { prefill_rows: false, ..cfg }, &seqs);
        let (qc, sc, oc) = chain(&mut cpu, &h, 0);
        for part in [5, 40] {
            let (qn, sn, on) = chain(&mut nv2, &h, part);
            assert!(qn.iter().zip(&qc).all(|(a, b)| a.to_bits() == b.to_bits()), "part {part}: queries differ");
            assert_eq!(sn, sc, "part {part}: selections differ");
            assert_close(&format!("nv2 part {part} {seqs:?}"), &on, &oc, 2e-4, 2e-5);
            eprintln!("part {part} {seqs:?}: as the CPU");
        }
    }
}
