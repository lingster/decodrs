//! `q4_gdn` on the NVIDIA backend against the CPU definition: one row,
//! several sequences, 3 / 17 / 257 rows of one sequence, a mix, conv
//! history carried across calls, a zero and a large decay.
//!
//! Tolerance: outputs and states within `RTOL * (|want| + rms(want))`. The
//! CPU sums dots and squares in f64, the device in f32 with fixed trees;
//! exp / softplus / sigmoid are `ex2.approx` / `lg2.approx` on the device;
//! the CPU adds the delta with two roundings, the device with one fma. The
//! differences compound through the recurrence; measured worst cases are
//! printed (`--nocapture`). The conv history is a copy of raw inputs and
//! must match bit for bit.
mod q4_gdn_common;
use q4_gdn_common::{ink, no_poison, run, Block, Inputs, Pools};

use decodrs_gpu::host::Rng;

/// Bound on |gpu - cpu| relative to |want| + rms(want) (outputs and states).
const RTOL: f32 = 2e-5;

fn check(what: &str, b: &Block, x: &Inputs, rows: &[usize], blocks: &[u32], pools: &Pools) -> (Pools, Pools) {
    let Some((mut cpu, mut nv)) = ink::backends() else { return (pools.clone(), pools.clone()) };
    let (want, pc) = run(&mut cpu, b, x, rows, blocks, pools, no_poison);
    let (got, pn) = run(&mut nv, b, x, rows, blocks, pools, no_poison);
    ink::assert_rel(&format!("{what}: out"), &got, &want, RTOL);
    for (s, &k) in blocks.iter().enumerate() {
        ink::assert_rel(&format!("{what}: state of sequence {s}"), pn.state_of(b, k as usize), pc.state_of(b, k as usize), RTOL);
    }
    assert_eq!(ink::bits(&pn.conv), ink::bits(&pc.conv), "{what}: conv history");
    (pc, pn)
}

fn case(what: &str, rng: &mut Rng, b: &Block, rows: &[usize], state_scale: f32) {
    let n_blocks = rows.len() + 2;
    let pools = Pools::new(rng, b, n_blocks, state_scale);
    let x = Inputs::new(rng, b, rows.iter().sum());
    // sequence s in block n_blocks - 1 - s: not the identity
    let blocks: Vec<u32> = (0..rows.len()).map(|s| (n_blocks - 1 - s) as u32).collect();
    check(what, b, &x, rows, &blocks, &pools);
}

#[test]
fn q4_gdn_matches_cpu() {
    let mut rng = Rng(11);
    for (hk, hv) in [(16usize, 48usize), (2, 6)] {
        let b = Block::new(&mut rng, hk, hv);
        for rows in [&[1usize][..], &[1; 8], &[3], &[17], &[257], &[1, 64, 1, 3, 0, 2]] {
            case(&format!("hk {hk} hv {hv} rows {rows:?}"), &mut rng, &b, rows, 0.1);
        }
    }
}

#[test]
fn q4_gdn_decay_extremes() {
    let mut rng = Rng(12);
    let mut b = Block::new(&mut rng, 4, 12);
    // a = 0: g = 0, the state is not decayed; a = -1e4: e^g = 0 for every
    // row (softplus > 0), the state is forgotten before each delta
    for (name, av) in [("zero decay", 0.0f32), ("large decay", -1e4)] {
        b.a = vec![av; b.hv];
        for rows in [&[1usize][..], &[17], &[2, 5]] {
            case(&format!("{name} rows {rows:?}"), &mut rng, &b, rows, 0.1);
        }
    }
}

/// Two calls in a row with the pools carried over (conv history and state
/// across the call boundary), compared with the CPU doing the same.
#[test]
fn q4_gdn_across_calls() {
    let Some((mut cpu, mut nv)) = ink::backends() else { return };
    let mut rng = Rng(13);
    let b = Block::new(&mut rng, 16, 48);
    let pools = Pools::new(&mut rng, &b, 3, 0.1);
    let (mut pc, mut pn) = (pools.clone(), pools);
    for (i, rows) in [&[2usize, 1][..], &[1, 5], &[19, 1]].iter().enumerate() {
        let x = Inputs::new(&mut rng, &b, rows.iter().sum());
        let blocks = [2u32, 0];
        let (want, c) = run(&mut cpu, &b, &x, rows, &blocks, &pc, no_poison);
        let (got, n) = run(&mut nv, &b, &x, rows, &blocks, &pn, no_poison);
        ink::assert_rel(&format!("call {i}: out"), &got, &want, RTOL);
        for k in blocks {
            ink::assert_rel(&format!("call {i}: state of block {k}"), n.state_of(&b, k as usize), c.state_of(&b, k as usize), RTOL);
        }
        assert_eq!(ink::bits(&n.conv), ink::bits(&c.conv), "call {i}: conv history");
        (pc, pn) = (c, n);
    }
}
