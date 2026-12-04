//! The attention block's three ops in sequence, as the pass runs them
//! (`q4_attn_prep`, `q4_select` on the prep's indexer queries and the pools
//! it completed, `q4_attention` on its queries), on the NVIDIA and CPU
//! backends independently, and once more on the device with every register
//! poisoned before each op (`poison_registers_for_tests`): a kernel reading
//! a register or shared word before writing it turns its output into NaN.
//!
//! Prep is bit-exact against the CPU (`tests/q4_prep.rs`), so the selection
//! sees identical inputs and must pick the same pools (no near-tie at these
//! seeds); outputs within the attention tolerance of `tests/q4_attention.rs`.

mod common;
#[path = "q4_attn_common/mod.rs"]
mod q4;

use common::assert_close;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::nv::NvBackend;
use q4::ops::{attention, get, get_u32, prep, select, upload};
use q4::{Cfg, Host, HD};

trait Poison: Qwen4Ops {
    fn poison(&mut self) {}
}
impl Poison for decodrs_gpu::cpu::CpuBackend {}
impl Poison for NvBackend {
    fn poison(&mut self) {
        self.poison_registers_for_tests().unwrap();
    }
}

/// (selection, output) of the chain on `be`.
fn chain<B: Poison>(be: &mut B, h: &Host) -> (Vec<u32>, Vec<f32>) {
    let d = upload(be, h);
    be.poison();
    prep(be, h, &d).unwrap();
    be.poison();
    select(be, h, &d, Some(d.iq_out)).unwrap();
    be.poison();
    attention(be, h, &d, Some(d.q_out), true).unwrap();
    (get_u32(be, d.sel, h.n_rows * h.cfg.n_top), get(be, d.out, h.n_rows * h.cfg.nh * HD))
}

fn run(cfg: Cfg, seqs: &[(usize, usize)]) {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = decodrs_gpu::cpu::CpuBackend::new();
    let h = Host::new(Cfg { prefill_rows: false, ..cfg }, seqs);
    let (sc, oc) = chain(&mut cpu, &h);
    let (sn, on) = chain(&mut nv, &h);
    assert_eq!(sn, sc, "{seqs:?}: selections differ");
    assert_close(&format!("chain {seqs:?}"), &on, &oc, 2e-4, 2e-5);
    eprintln!("{seqs:?} n_top {}: same selection, outputs within tolerance", cfg.n_top);
}

#[test]
fn decode_rows_of_several_sequences() {
    run(Cfg { page_rows: 16, ..Cfg::new(8) }, &[(40, 1), (103, 1), (2, 1), (500, 1), (31, 1)]);
    run(Cfg::new(512), &[(2050, 1), (2051, 1), (2054, 1), (6000, 1)]);
}

#[test]
fn prompt_rows() {
    // 64 rows crossing the budget edge, plus decode rows of other sequences
    run(Cfg::new(512), &[(2020, 64), (3000, 1), (7, 3)]);
    run(Cfg { page_rows: 48, ..Cfg::new(8) }, &[(0, 130), (61, 7)]);
}

/// Qwen4-35B-A3B: 16 query heads over 2 KV heads.
#[test]
fn sixteen_query_heads() {
    run(Cfg { nh: 16, page_rows: 16, ..Cfg::new(8) }, &[(40, 1), (103, 1), (0, 70), (31, 1)]);
    run(Cfg { nh: 16, ..Cfg::new(512) }, &[(2040, 30), (6000, 1)]);
}
