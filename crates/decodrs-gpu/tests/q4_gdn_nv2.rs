//! `q4_gdn` through the two-card backend: a block's weights and its state
//! pool on the card of the block (part 0 of 49 on card 0, part 30 on card
//! 1), the result bit for bit that of the one-card backend. Skipped without
//! two NVIDIA devices.
mod q4_gdn_common;
use q4_gdn_common::{ink::bits, no_poison, run_placed, Block, Inputs, Pools};

use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::nv2::Nv2Backend;

#[test]
fn q4_gdn_on_two_cards_matches_one() {
    let Some(mut two) = Nv2Backend::try_new() else { return };
    let Some(mut one) = NvBackend::try_new() else { return };
    let mut rng = Rng(31);
    let b = Block::new(&mut rng, 16, 48);
    for part in [0usize, 30] {
        for rows in [&[1usize, 1, 1][..], &[33, 1]] {
            let pools = Pools::new(&mut rng, &b, rows.len() + 1, 0.1);
            let x = Inputs::new(&mut rng, &b, rows.iter().sum());
            let blocks: Vec<u32> = (1..=rows.len() as u32).collect();
            let (o1, p1) = run_placed(&mut one, &b, &x, rows, &blocks, &pools, None, no_poison);
            let (o2, p2) = run_placed(&mut two, &b, &x, rows, &blocks, &pools, Some((part, 49)), no_poison);
            assert_eq!(bits(&o2), bits(&o1), "part {part} rows {rows:?}: out");
            assert_eq!(bits(&p2.state), bits(&p1.state), "part {part} rows {rows:?}: state");
            assert_eq!(bits(&p2.conv), bits(&p1.conv), "part {part} rows {rows:?}: conv");
        }
    }
}
