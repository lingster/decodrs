//! State handling of the Inkling-2 CPU reference on the real model: how a
//! prompt is split over `eval` calls must not change anything (conv
//! history, sliding-window trimming, chunking), and `Forward` snapshots
//! must restore exactly. These checks are exact (bit-identical logits):
//! every token's arithmetic is independent of how the tokens are batched.
//! Skipped unless `DECODRS_INKLING_MODEL` is set.

use std::sync::Arc;

use decodrs_api::Forward;
use decodrs_model::inkling::{InklingForward, InklingModel};

/// A deterministic prompt of `n` ordinary token ids.
fn prompt(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7919) % 150000 + 1000) as u32).collect()
}

#[test]
fn split_and_snapshot_are_exact() {
    let Some(path) = std::env::var_os("DECODRS_INKLING_MODEL") else {
        eprintln!("DECODRS_INKLING_MODEL not set; skipping");
        return;
    };
    let model = Arc::new(InklingModel::load(path).expect("load"));
    // past the 1024-token window, with chunk boundaries (128) not aligned to the splits
    let p = prompt(1100);

    let mut whole = model.new_state();
    let want = model.eval(&mut whole, &p);

    let mut fw = InklingForward::new(model.clone(), 4096);
    fw.eval(&p[..700]).unwrap();
    let snap = fw.snapshot().unwrap();
    fw.eval(&p[700..701]).unwrap();
    fw.eval(&p[701..1000]).unwrap();
    let got = fw.eval(&p[1000..]).unwrap();
    assert_eq!(fw.n_past(), 1100);
    assert_eq!(got, want, "splitting the prompt changed the logits");
    for (il, s) in fw.state().slots.iter().enumerate() {
        let full = !model.hparams().is_swa(model.hparams().slot_phys(il));
        let rows = s.len(model.hparams().n_embd_kv());
        assert_eq!(rows, if full { 1100 } else { 1023 }, "slot {il}");
    }

    // something else, then back to the snapshot and the same continuation
    fw.eval(&[11, 12, 13]).unwrap();
    fw.restore(snap).unwrap();
    assert_eq!(fw.n_past(), 700);
    let again = fw.eval(&p[700..]).unwrap();
    assert_eq!(again, want, "restore did not return to the snapshot's state");
}
