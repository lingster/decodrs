//! The two forms of the recurrence (`DECODRS_Q4_GDN=split`: 4 CTAs per
//! head + a norm launch; default: one CTA per head) give the same bits, so
//! the backend may pick either per call without breaking the invariance of
//! a sequence's results to how its rows are cut into calls. One test in
//! this binary: it sets the environment variable.
mod q4_gdn_common;
use q4_gdn_common::{ink::bits, no_poison, run, Block, Inputs, Pools};

use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;

#[test]
fn q4_gdn_split_equals_one_cta_per_head() {
    let Some(mut be) = NvBackend::try_new() else { return };
    let mut rng = Rng(41);
    for (hk, hv) in [(16usize, 48usize), (2, 6)] {
        let b = Block::new(&mut rng, hk, hv);
        for rows in [&[1usize][..], &[1; 8], &[17], &[257], &[1, 64, 0, 3, 2]] {
            let pools = Pools::new(&mut rng, &b, rows.len() + 1, 0.1);
            let x = Inputs::new(&mut rng, &b, rows.iter().sum());
            let blocks: Vec<u32> = (1..=rows.len() as u32).collect();
            std::env::set_var("DECODRS_Q4_GDN", "one");
            let (o1, p1) = run(&mut be, &b, &x, rows, &blocks, &pools, no_poison);
            std::env::set_var("DECODRS_Q4_GDN", "split");
            let (o2, p2) = run(&mut be, &b, &x, rows, &blocks, &pools, |be: &mut NvBackend| be.poison_registers_for_tests().unwrap());
            assert_eq!(bits(&o2), bits(&o1), "hk {hk} hv {hv} rows {rows:?}: out");
            assert_eq!(bits(&p2.state), bits(&p1.state), "hk {hk} hv {hv} rows {rows:?}: state");
            assert_eq!(bits(&p2.conv), bits(&p1.conv), "hk {hk} hv {hv} rows {rows:?}: conv");
        }
    }
    std::env::remove_var("DECODRS_Q4_GDN");
}
