//! `q4_gdn` on the NVIDIA backend, bit for bit against itself:
//!
//! * a row's output and its sequence's state do not depend on the other
//!   sequences of the call;
//! * a sequence's outputs and state after n rows do not depend on how the
//!   rows are cut into calls (1 + 16 + 100 + 140 rows == 257 in one call;
//!   one row per call == 20 in one);
//! * the state blocks of sequences not in the call (NaN here) are neither
//!   read nor written, and permuting the blocks only moves the states;
//! * with every register of the card poisoned with NaN before the call,
//!   nothing changes (no register or shared word is read before written).
mod q4_gdn_common;
use q4_gdn_common::{ink::bits, no_poison, out_rows, run, Block, Inputs, Pools, PAD};

use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;

fn nv() -> Option<NvBackend> {
    NvBackend::try_new()
}

fn poison(be: &mut NvBackend) {
    be.poison_registers_for_tests().unwrap();
}

#[test]
fn q4_gdn_rows_independent_of_other_sequences() {
    let Some(mut be) = nv() else { return };
    let mut rng = Rng(21);
    let b = Block::new(&mut rng, 16, 48);
    let pools = Pools::new(&mut rng, &b, 6, 0.1);
    let a = Inputs::new(&mut rng, &b, 17);
    let (alone, pa) = run(&mut be, &b, &a, &[17], &[2], &pools, no_poison);
    for (others, blocks) in [(&[3usize, 1, 1][..], [5u32, 2, 0, 1]), (&[64, 1, 2], [0, 2, 4, 3])] {
        let pre = Inputs::new(&mut rng, &b, others[0]);
        let post = Inputs::new(&mut rng, &b, others[1] + others[2]);
        let x = Inputs::concat(&[&pre, &a, &post]);
        let rows = [others[0], 17, others[1], others[2]];
        let (out, p) = run(&mut be, &b, &x, &rows, &blocks, &pools, no_poison);
        assert_eq!(bits(&out_rows(&b, &out, others[0], 17)), bits(&alone), "out with others {others:?}");
        assert_eq!(bits(p.state_of(&b, 2)), bits(pa.state_of(&b, 2)), "state with others {others:?}");
        assert_eq!(bits(p.conv_of(&b, 2)), bits(pa.conv_of(&b, 2)), "conv with others {others:?}");
    }
}

/// Runs `x` (one sequence in block 1) cut into calls of `cuts` rows.
fn in_calls(be: &mut NvBackend, b: &Block, x: &Inputs, cuts: &[usize], pools: &Pools) -> (Vec<f32>, Pools) {
    let (mut out, mut p, mut r0) = (Vec::new(), pools.clone(), 0);
    for &n in cuts {
        let (o, q) = run(be, b, &x.slice(b, r0, n), &[n], &[1], &p, no_poison);
        out.extend(o);
        (p, r0) = (q, r0 + n);
    }
    (out, p)
}

#[test]
fn q4_gdn_independent_of_cuts() {
    let Some(mut be) = nv() else { return };
    let mut rng = Rng(22);
    let b = Block::new(&mut rng, 16, 48);
    let pools = Pools::new(&mut rng, &b, 3, 0.1);
    for (total, cuts) in [(257usize, vec![1usize, 16, 100, 140]), (20, vec![1; 20]), (40, vec![2, 1, 17, 3, 17])] {
        let x = Inputs::new(&mut rng, &b, total);
        let (whole, pw) = in_calls(&mut be, &b, &x, &[total], &pools);
        let (cut, pc) = in_calls(&mut be, &b, &x, &cuts, &pools);
        assert_eq!(bits(&cut), bits(&whole), "out, {total} rows cut {cuts:?}");
        assert_eq!(bits(&pc.state), bits(&pw.state), "state, {total} rows cut {cuts:?}");
        assert_eq!(bits(&pc.conv), bits(&pw.conv), "conv, {total} rows cut {cuts:?}");
    }
}

#[test]
fn q4_gdn_other_blocks_untouched_and_permutable() {
    let Some(mut be) = nv() else { return };
    let mut rng = Rng(23);
    let b = Block::new(&mut rng, 16, 48);
    let rows = [5usize, 1, 33];
    let x = Inputs::new(&mut rng, &b, rows.iter().sum());
    let clean = Pools::new(&mut rng, &b, 6, 0.1);
    // blocks 1, 3, 5 hold NaN and are not in the call
    let mut poisoned = clean.clone();
    for k in [1usize, 3, 5] {
        let (s, c) = (PAD + k * Pools::state_block(&b), PAD + k * Pools::conv_block(&b));
        poisoned.state[s..s + Pools::state_block(&b)].fill(f32::NAN);
        poisoned.conv[c..c + Pools::conv_block(&b)].fill(f32::NAN);
    }
    let (o1, p1) = run(&mut be, &b, &x, &rows, &[0, 2, 4], &clean, no_poison);
    let (o2, p2) = run(&mut be, &b, &x, &rows, &[0, 2, 4], &poisoned, no_poison);
    assert_eq!(bits(&o2), bits(&o1), "out with NaN in other blocks");
    for k in [0usize, 2, 4] {
        assert_eq!(bits(p2.state_of(&b, k)), bits(p1.state_of(&b, k)), "state of block {k}");
        assert_eq!(bits(p2.conv_of(&b, k)), bits(p1.conv_of(&b, k)), "conv of block {k}");
    }
    let untouched = |after: &Pools, before: &Pools, k: usize| {
        let (s, c) = (PAD + k * Pools::state_block(&b), PAD + k * Pools::conv_block(&b));
        let (ss, cs) = (Pools::state_block(&b), Pools::conv_block(&b));
        bits(&after.state[s..s + ss]) == bits(&before.state[s..s + ss]) && bits(&after.conv[c..c + cs]) == bits(&before.conv[c..c + cs])
    };
    for k in [1usize, 3, 5] {
        assert!(untouched(&p2, &poisoned, k), "block {k} not in the call was written");
    }
    assert_eq!(bits(&p2.state[..PAD]), bits(&poisoned.state[..PAD]), "pool padding written");
    // the same sequences in permuted blocks: same outputs, states moved
    let perm = [5u32, 1, 3];
    let mut moved = clean.clone();
    for (&from, &to) in [0u32, 2, 4].iter().zip(&perm) {
        let (fs, ts, ss) = (PAD + from as usize * Pools::state_block(&b), PAD + to as usize * Pools::state_block(&b), Pools::state_block(&b));
        moved.state[ts..ts + ss].copy_from_slice(&clean.state[fs..fs + ss]);
        let (fc, tc, cs) = (PAD + from as usize * Pools::conv_block(&b), PAD + to as usize * Pools::conv_block(&b), Pools::conv_block(&b));
        moved.conv[tc..tc + cs].copy_from_slice(&clean.conv[fc..fc + cs]);
    }
    let (o3, p3) = run(&mut be, &b, &x, &rows, &perm, &moved, no_poison);
    assert_eq!(bits(&o3), bits(&o1), "out with permuted blocks");
    for (&from, &to) in [0u32, 2, 4].iter().zip(&perm) {
        assert_eq!(bits(p3.state_of(&b, to as usize)), bits(p1.state_of(&b, from as usize)), "state moved {from} -> {to}");
        assert_eq!(bits(p3.conv_of(&b, to as usize)), bits(p1.conv_of(&b, from as usize)), "conv moved {from} -> {to}");
    }
}

#[test]
fn q4_gdn_poisoned_registers() {
    let Some(mut be) = nv() else { return };
    let mut rng = Rng(24);
    for (hk, hv) in [(16usize, 48usize), (2, 6), (1, 3)] {
        let b = Block::new(&mut rng, hk, hv);
        for rows in [&[1usize][..], &[3, 1, 1], &[17], &[257], &[0, 9, 1]] {
            let pools = Pools::new(&mut rng, &b, rows.len() + 1, 0.1);
            let x = Inputs::new(&mut rng, &b, rows.iter().sum());
            let blocks: Vec<u32> = (0..rows.len() as u32).rev().collect();
            let (o1, p1) = run(&mut be, &b, &x, rows, &blocks, &pools, no_poison);
            let (o2, p2) = run(&mut be, &b, &x, rows, &blocks, &pools, poison);
            assert!(o1.iter().all(|v| v.is_finite()), "hk {hk} hv {hv} rows {rows:?}: non-finite output");
            assert_eq!(bits(&o2), bits(&o1), "hk {hk} hv {hv} rows {rows:?}: out after poisoning");
            assert_eq!(bits(&p2.state), bits(&p1.state), "hk {hk} hv {hv} rows {rows:?}: state after poisoning");
            assert_eq!(bits(&p2.conv), bits(&p1.conv), "hk {hk} hv {hv} rows {rows:?}: conv after poisoning");
        }
    }
}
