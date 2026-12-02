//! Model-free Gemma 4 tests: tiny random `gemma4` GGUFs (see
//! `common/gemma.rs`) with both layer kinds and a sliding window (5)
//! shorter than the sequences. They check what does not need real
//! weights: batch / stepwise / chunked equivalence across the window
//! (cache trimming, positions), the exact extent of the sliding-window
//! mask, causality, soft-capping, the [`Forward`] contract (snapshots,
//! reset, limits) and the trace contract. Each runs in well under a second.

mod common;

use bonsai_api::Forward;
use bonsai_gguf::GgufFile;
use bonsai_model::gemma4::{Gemma4Forward, Gemma4Hparams, Gemma4Model};
use bonsai_model::ModelHparams;
use common::gemma::*;
use common::{max_abs_diff, TempModel};
use std::sync::Arc;

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32)
        .map(|i| (i.wrapping_mul(2654435761).wrapping_add(seed * 97) >> 7) % G_VOCAB as u32)
        .collect()
}

#[test]
fn hparams_of_synthetic_model() {
    let file = TempModel(gemma_model(1));
    let g = GgufFile::open(&file.0).unwrap();
    let hp = Gemma4Hparams::from_gguf(&g).unwrap();
    assert_eq!((hp.n_vocab, hp.n_embd, hp.n_layer), (G_VOCAB, G_EMBD, 6));
    assert_eq!(hp.is_swa, G_PATTERN.to_vec());
    assert_eq!(hp.n_head, vec![G_HEAD; 6]);
    assert_eq!(hp.n_head_kv, vec![2, 2, 1, 2, 2, 1]);
    assert_eq!((hp.head_dim(0), hp.head_dim(2)), (G_HD_SWA, G_HD_FULL));
    assert_eq!((hp.n_rot(0), hp.n_rot(2)), (G_HD_SWA, G_HD_FULL));
    assert_eq!((hp.rope_base(0), hp.rope_base(2)), (1e4, 1e6));
    assert_eq!((hp.n_embd_q(0), hp.n_embd_kv(0)), (256, 128));
    assert_eq!((hp.n_embd_q(2), hp.n_embd_kv(2)), (512, 128));
    assert_eq!(hp.n_swa, G_SWA);
    assert_eq!(hp.final_logit_softcapping, Some(30.0));
    assert_eq!(hp.f_attention_scale, 1.0);
    assert_eq!((hp.kv_keep(0), hp.kv_keep(2)), (Some(G_SWA - 1), None));
    assert_eq!(hp.embd_scale(), 16.0);
    assert!(hp.add_bos_token);
    // the dispatcher picks the gemma4 loader
    match ModelHparams::from_gguf(&g).unwrap() {
        ModelHparams::Gemma4(h) => assert_eq!(h, hp),
        other => panic!("dispatched to {}", other.arch()),
    }

    // final_logit_softcapping absent: the reference's default (30) applies
    let spec = GemmaSpec {
        softcap_key: false,
        ..Default::default()
    };
    let file = TempModel(gemma_model_with(2, &spec));
    let hp = Gemma4Hparams::from_gguf(&GgufFile::open(&file.0).unwrap()).unwrap();
    assert_eq!(hp.final_logit_softcapping, Some(30.0));
}

#[test]
fn loads_both_layer_kinds() {
    let file = TempModel(gemma_model(3));
    let model = Gemma4Model::load(&file.0).unwrap();
    // full layers carry the rope factors, sliding-window layers none
    assert!(model.rope_freq_factors(0).is_none());
    let ff = model.rope_freq_factors(2).unwrap();
    assert_eq!(ff.len(), G_HD_FULL / 2);
    assert_eq!((ff[0], ff[G_ROT_PAIRS_FULL]), (1.0, 1e30));
    for il in 0..6 {
        let s = model.layer_output_scale(il);
        assert!((0.6..=1.0).contains(&s), "layer {il}: {s}");
    }
}

/// One batch, token by token and uneven chunks agree, across the window
/// (13 tokens, window 5): positions, cache appends and cache trimming.
#[test]
fn stepwise_and_chunked_match_batch() {
    let file = TempModel(gemma_model(4));
    let model = Gemma4Model::load(&file.0).unwrap();
    let t = toks(13, 1);

    let mut s_batch = model.new_state();
    let h_batch = model.eval_hidden(&mut s_batch, &t);
    assert!(h_batch.iter().all(|v| v.is_finite()));

    let mut s_step = model.new_state();
    let mut h_step = Vec::new();
    for &tok in &t {
        h_step.extend(model.eval_hidden(&mut s_step, &[tok]));
    }
    // relative to the hidden-state scale: only the f32 summation order differs
    let tol = 1e-5 * h_batch.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    let d = max_abs_diff(&h_batch, &h_step);
    assert!(
        d < tol,
        "stepwise differs from batch by {d} (tolerance {tol})"
    );

    let mut s_chunk = model.new_state();
    let mut h_chunk = Vec::new();
    for c in [&t[..1], &t[1..3], &t[3..10], &t[10..]] {
        h_chunk.extend(model.eval_hidden(&mut s_chunk, c));
    }
    let d = max_abs_diff(&h_batch, &h_chunk);
    assert!(
        d < tol,
        "chunked differs from batch by {d} (tolerance {tol})"
    );

    // caches: sliding-window layers keep the last n_swa - 1 rows, full layers all
    for st in [&s_batch, &s_step, &s_chunk] {
        assert_eq!(st.n_past, 13);
        for (il, c) in st.layers.iter().enumerate() {
            let w = model.hparams().n_embd_kv(il);
            let rows = if G_PATTERN[il] { G_SWA - 1 } else { 13 };
            assert_eq!((c.k.len(), c.v.len()), (rows * w, rows * w), "layer {il}");
            assert_eq!(c.pos0, 13 - rows, "layer {il}");
        }
    }
    for (a, b) in s_batch.layers.iter().zip(&s_step.layers) {
        assert!(max_abs_diff(&a.k, &b.k) < 1e-5 && max_abs_diff(&a.v, &b.v) < 1e-5);
    }

    // eval() = soft-capped logits of the last hidden state
    let logits = model.eval(&mut model.new_state(), &t);
    let want = model.logits(&h_batch[h_batch.len() - G_EMBD..]);
    assert_eq!(logits.len(), G_VOCAB);
    assert!(max_abs_diff(&logits, &want) < 1e-6);
    assert!(logits.iter().all(|v| v.abs() < G_SOFTCAP));
}

/// With one sliding-window layer the output at position `p` depends on the
/// tokens at `p - n_swa + 1 ..= p` and on nothing earlier; with one full
/// layer it depends on every earlier token. This pins the mask exactly
/// (`is_masked_swa`: hidden iff `p - j >= n_swa`).
#[test]
fn sliding_window_mask_is_exact() {
    let n = 12;
    let p = n - 1;
    for (pattern, name) in [(vec![true], "swa"), (vec![false], "full")] {
        let spec = GemmaSpec {
            pattern: pattern.clone(),
            ..Default::default()
        };
        let file = TempModel(gemma_model_with(5, &spec));
        let model = Gemma4Model::load(&file.0).unwrap();
        let base = toks(n, 2);
        let h0 = model.eval_hidden(&mut model.new_state(), &base);
        let last = |h: &[f32]| h[p * G_EMBD..].to_vec();
        for j in 0..p {
            let mut t = base.clone();
            t[j] = (t[j] + 1 + j as u32) % G_VOCAB as u32;
            let h = model.eval_hidden(&mut model.new_state(), &t);
            let d = max_abs_diff(&last(&h0), &last(&h));
            let visible = !pattern[0] || p - j < G_SWA;
            if visible {
                assert!(
                    d > 1e-4,
                    "{name}: token {j} should be visible from {p} (d = {d})"
                );
            } else {
                assert_eq!(d, 0.0, "{name}: token {j} must be masked from {p}");
            }
            // causality: earlier positions never see a later change
            assert_eq!(
                max_abs_diff(&h0[..j * G_EMBD], &h[..j * G_EMBD]),
                0.0,
                "{name}: future leaked"
            );
        }
    }
}

/// Over several sliding-window layers the receptive field grows, and the
/// full layers carry information from anywhere: a change at position 0
/// must reach the last of 13 tokens.
#[test]
fn full_layers_see_past_the_window() {
    let file = TempModel(gemma_model(6));
    let model = Gemma4Model::load(&file.0).unwrap();
    let a = toks(13, 3);
    let mut b = a.clone();
    b[0] = (b[0] + 5) % G_VOCAB as u32;
    let la = model.eval(&mut model.new_state(), &a);
    let lb = model.eval(&mut model.new_state(), &b);
    assert!(max_abs_diff(&la, &lb) > 1e-4);
}

#[test]
fn forward_snapshot_restore_reset() {
    let file = TempModel(gemma_model(7));
    let model = Arc::new(Gemma4Model::load(&file.0).unwrap());
    let mut f = Gemma4Forward::new(model.clone(), 32);
    assert_eq!((f.n_ctx(), f.n_vocab(), f.n_past()), (32, G_VOCAB, 0));
    let t = toks(20, 4);

    let l_all = f.eval(&t[..14]).unwrap();
    let snap = f.snapshot().unwrap();
    let l_a = f.eval(&t[14..]).unwrap();
    assert_eq!(f.n_past(), 20);

    // restore to 14 tokens (past the window), continue differently, restore again
    f.restore(snap).unwrap();
    assert_eq!(f.n_past(), 14);
    f.eval(&[1, 2, 3]).unwrap();
    f.restore(snap).unwrap();
    let l_b = f.eval(&t[14..]).unwrap();
    assert_eq!(l_a, l_b, "restore did not return to the snapshot's state");

    // the same as a fresh one-batch evaluation
    let l_fresh = model.eval(&mut model.new_state(), &t);
    assert!(max_abs_diff(&l_fresh, &l_a) < 1e-4);

    f.reset();
    assert_eq!(f.n_past(), 0);
    assert_eq!(f.eval(&t[..14]).unwrap(), l_all);
    f.drop_snapshot(snap);
    assert!(f.restore(snap).is_err());

    // limits
    assert!(f.eval(&[]).is_err());
    assert!(f.eval(&[G_VOCAB as u32]).is_err());
    assert!(f.eval(&toks(19, 5)).is_err(), "n_ctx overflow accepted");
    assert_eq!(f.n_past(), 14, "a refused eval changed the state");
}

/// Trace checkpoints: names, order and widths are part of the contract
/// the device pass is compared against.
#[test]
fn trace_checkpoints() {
    let file = TempModel(gemma_model(8));
    let model = Gemma4Model::load(&file.0).unwrap();
    let mut seen: Vec<(Option<usize>, &'static str, usize)> = Vec::new();
    model.eval_traced(&mut model.new_state(), &toks(3, 6), &mut |it| {
        assert_eq!(it.data.len() % it.n_tokens, 0);
        seen.push((it.layer, it.name, it.data.len() / it.n_tokens));
    });
    let layer = |il: usize| -> Vec<(&'static str, usize)> {
        seen.iter()
            .filter(|s| s.0 == Some(il))
            .map(|s| (s.1, s.2))
            .collect()
    };
    let want = |q: usize, kv: usize| {
        vec![
            ("attn_norm", G_EMBD),
            ("Qcur", q),
            ("Qcur_normed", q),
            ("Kcur", kv),
            ("Vcur", kv),
            ("Kcur_normed", kv),
            ("Vcur_normed", kv),
            ("Qcur_pos", q),
            ("Kcur_pos", kv),
            ("kqv_out", q),
            ("attn_wo", G_EMBD),
            ("attn_post_norm", G_EMBD),
            ("attn_out", G_EMBD),
            ("ffn_norm", G_EMBD),
            ("ffn_geglu", G_FF),
            ("ffn_out", G_EMBD),
            ("ffn_post_norm", G_EMBD),
            ("l_out", G_EMBD),
        ]
    };
    assert_eq!(layer(0), want(256, 128));
    assert_eq!(layer(2), want(512, 128));
    assert_eq!(seen[0], (None, "inp_scaled", G_EMBD));
    let n = seen.len();
    assert_eq!(seen[n - 2], (None, "result_norm", G_EMBD));
    assert_eq!(seen[n - 1], (None, "result_output", G_VOCAB));
}

/// On a full layer V is the raw K projection, normed without a weight.
#[test]
fn full_layer_value_is_normed_key_projection() {
    let file = TempModel(gemma_model(9));
    let model = Gemma4Model::load(&file.0).unwrap();
    let (mut k, mut v, mut vn) = (Vec::new(), Vec::new(), Vec::new());
    model.eval_traced(&mut model.new_state(), &toks(4, 7), &mut |it| {
        if it.layer == Some(2) {
            match it.name {
                "Kcur" => k = it.data.to_vec(),
                "Vcur" => v = it.data.to_vec(),
                "Vcur_normed" => vn = it.data.to_vec(),
                _ => {}
            }
        }
    });
    assert_eq!(k, v);
    for (head, raw) in vn.chunks_exact(G_HD_FULL).zip(v.chunks_exact(G_HD_FULL)) {
        let rms = (head.iter().map(|x| x * x).sum::<f32>() / G_HD_FULL as f32).sqrt();
        assert!((rms - 1.0).abs() < 1e-3, "rms {rms}");
        let s = raw[0] / head[0];
        assert!(raw
            .iter()
            .zip(head)
            .all(|(r, h)| (r - s * h).abs() < 1e-4 * s.abs().max(1.0)));
    }
}

/// Teacher forcing: logits of every position from one batch equal those
/// of incremental evaluation.
#[test]
fn all_position_logits_match_incremental() {
    let file = TempModel(gemma_model(10));
    let model = Gemma4Model::load(&file.0).unwrap();
    let t = toks(9, 8);
    let all = model.logits(&model.eval_hidden(&mut model.new_state(), &t));
    let mut s = model.new_state();
    for (i, &tok) in t.iter().enumerate() {
        let l = model.eval(&mut s, &[tok]);
        let d = max_abs_diff(&l, &all[i * G_VOCAB..(i + 1) * G_VOCAB]);
        assert!(d < 1e-4, "position {i}: {d}");
    }
}

#[test]
#[should_panic(expected = "out of range")]
fn rejects_out_of_range_token() {
    let file = TempModel(gemma_model(11));
    let model = Gemma4Model::load(&file.0).unwrap();
    model.eval(&mut model.new_state(), &[G_VOCAB as u32]);
}
