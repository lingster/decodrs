//! The qwen4exp state: a prompt evaluated in one call and in pieces gives
//! bit-identical logits (every piece of state carried between calls: GDN
//! states and conv inputs, PLE conv input and n-gram window, K/V, raw and
//! pooled indexer keys), the caches have the documented sizes, and
//! `Forward::snapshot` / `restore` reproduce the same logits. Skipped
//! unless `DECODRS_QWEN4_MODEL` is set.

// not in common/mod.rs: other crates' tests include that module by path
#[path = "common/qwen4.rs"]
mod q4;

use std::sync::Arc;

use decodrs_api::Forward;
use decodrs_model::qwen4::state::BlockState;
use decodrs_model::qwen4::{Qwen4Forward, Qwen4Model};

fn prompt() -> Vec<u32> {
    let c = q4::case("next_token_top20", "p700_prose");
    let mut t = q4::ids(&c["prompt_ids"]);
    // an EOS of the n-gram window inside the prompt, and 3 positions past a pool boundary
    t.splice(50..50, [248044u32, 13257]);
    t.truncate(103);
    t
}

#[test]
fn pieces_equal_one_call_and_snapshots_restore() {
    let Some(m) = q4::model() else { return };
    let toks = prompt();
    let mut one = m.new_state();
    let want = m.eval(&mut one, &toks);

    let mut st = m.new_state();
    m.eval(&mut st, &toks[..61]);
    m.eval(&mut st, &toks[61..62]);
    let got = m.eval(&mut st, &toks[62..]);
    assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "pieces differ from one call");

    let hp = m.hparams();
    for (il, b) in st.blocks.iter().enumerate() {
        if let BlockState::Attn(a) = b {
            assert_eq!(a.k.len(), 103 * hp.n_head_kv * hp.head_dim, "block {il} keys");
            assert_eq!(a.idx_raw.len(), 103 * hp.idx_head_dim);
            assert_eq!(a.idx_pooled.len(), 103 / 4 * hp.idx_head_dim, "block {il}: 25 complete pools");
        }
    }
    assert_eq!(st.recent, toks[101..].to_vec());
    eprintln!("state: {} B fixed, {} B growing at 103 tokens", st.fixed_bytes(), st.growing_bytes());
    assert_eq!(st.fixed_bytes() - 8, 118_038_528);

    // snapshot after 70 tokens, run on, restore, rerun
    let model = Arc::new(Qwen4Model::load(std::env::var_os("DECODRS_QWEN4_MODEL").unwrap()).unwrap());
    let mut f = Qwen4Forward::new(model, 4096);
    f.eval(&toks[..70]).unwrap();
    let id = f.snapshot().unwrap();
    let a = f.eval(&toks[70..]).unwrap();
    f.restore(id).unwrap();
    assert_eq!(f.n_past(), 70);
    let b = f.eval(&toks[70..]).unwrap();
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "restore differs");
    assert!(a.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "forward differs from model");
}
