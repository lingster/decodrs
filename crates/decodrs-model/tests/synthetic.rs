//! Model-free tests: build tiny random `qwen35` GGUFs on disk and check the
//! properties that do not need the real weights — batch/stepwise/chunked
//! equivalence (KV cache, conv state, delta-net state), causality, and that
//! the Hadamard fold is exactly undone by the forward pass.

mod common;

use common::*;

use decodrs_model::{CpuModel, Hparams, LayerState, Numerics};

#[test]
fn hparams_of_synthetic_model() {
    let file = TempModel(ternary_model(1));
    let g = decodrs_gguf::GgufFile::open(&file.0).unwrap();
    let hp = Hparams::from_gguf(&g).unwrap();
    assert_eq!((hp.n_vocab, hp.n_embd, hp.n_ff), (N_VOCAB, N_EMBD, N_FF));
    assert_eq!(
        (hp.n_layer, hp.n_layer_all, hp.n_layer_nextn),
        (N_LAYER, N_LAYER + 1, 1)
    );
    assert_eq!(
        (hp.n_head, hp.n_head_kv, hp.n_embd_head_k, hp.n_rot),
        (N_HEAD, N_HEAD_KV, HEAD_DIM, N_ROT)
    );
    assert_eq!(hp.rope_sections, [3, 3, 2, 0]);
    assert_eq!(
        hp.recurrent,
        vec![true, true, true, false, true, true, true, false]
    );
    assert_eq!(hp.gdn_conv_dim(), CONV_DIM);
    assert_eq!(hp.conv_state_len(), (D_CONV - 1) * CONV_DIM);
    assert_eq!(hp.gdn_state_len(), GDN_NV * GDN_D * GDN_D);
    assert!(hp.hadamard.is_none());
}

/// One batch, token-by-token and uneven chunks must agree: this exercises the
/// KV cache, RoPE positions, the conv window and the delta-net memory.
#[test]
fn stepwise_and_chunked_match_batch() {
    let (unused_plain, folded) = dense_pair(3);
    let _unused_plain = TempModel(unused_plain); // removed on drop
    for (path, tol) in [(ternary_model(2), 2e-4f32), (folded, 2e-4)] {
        let file = TempModel(path);
        let model = CpuModel::load(&file.0).unwrap();
        let toks = tokens(13, 77);

        let mut s_batch = model.new_state();
        let h_batch = model.eval_hidden(&mut s_batch, &toks);
        assert!(h_batch.iter().all(|v| v.is_finite()));

        let mut s_step = model.new_state();
        let mut h_step = Vec::new();
        for &t in &toks {
            h_step.extend(model.eval_hidden(&mut s_step, &[t]));
        }
        let d = max_abs_diff(&h_batch, &h_step);
        assert!(d < tol, "stepwise hidden states differ from batch by {d}");

        let mut s_chunk = model.new_state();
        let mut h_chunk = Vec::new();
        for chunk in [&toks[..1], &toks[1..3], &toks[3..10], &toks[10..]] {
            h_chunk.extend(model.eval_hidden(&mut s_chunk, chunk));
        }
        let d = max_abs_diff(&h_batch, &h_chunk);
        assert!(d < tol, "chunked hidden states differ from batch by {d}");

        // the states themselves must agree too
        assert_eq!(s_batch.n_past, 13);
        assert_eq!(s_step.n_past, 13);
        for (a, b) in s_batch.layers.iter().zip(&s_step.layers) {
            match (a, b) {
                (LayerState::Attn { k: ka, v: va }, LayerState::Attn { k: kb, v: vb }) => {
                    assert_eq!(ka.len(), 13 * KV_W);
                    assert!(max_abs_diff(ka, kb) < tol && max_abs_diff(va, vb) < tol);
                }
                (LayerState::Gdn { conv: ca, s: sa }, LayerState::Gdn { conv: cb, s: sb }) => {
                    assert!(max_abs_diff(ca, cb) < tol && max_abs_diff(sa, sb) < tol);
                    assert!(
                        sa.iter().any(|&v| v != 0.0),
                        "delta-net state never written"
                    );
                }
                _ => panic!("layer kinds differ"),
            }
        }

        // eval() returns the logits of the last token
        let logits = model.eval(&mut model.new_state(), &toks);
        let want = model.logits(&h_batch[h_batch.len() - N_EMBD..]);
        assert_eq!(logits.len(), N_VOCAB);
        assert!(max_abs_diff(&logits, &want) < 1e-6);
    }
}

/// A token's output must not depend on later tokens, and must depend on
/// earlier ones (through attention *and* through the recurrent layers).
#[test]
fn causal_and_history_dependent() {
    let file = TempModel(ternary_model(4));
    let model = CpuModel::load(&file.0).unwrap();
    let a = tokens(8, 5);
    let mut b = a.clone();
    b[7] = (b[7] + 1) % N_VOCAB as u32; // change the last token only
    let ha = model.eval_hidden(&mut model.new_state(), &a);
    let hb = model.eval_hidden(&mut model.new_state(), &b);
    assert!(
        max_abs_diff(&ha[..7 * N_EMBD], &hb[..7 * N_EMBD]) < 1e-6,
        "future token leaked"
    );
    assert!(max_abs_diff(&ha[7 * N_EMBD..], &hb[7 * N_EMBD..]) > 1e-3);

    let mut c = a.clone();
    c[0] = (c[0] + 1) % N_VOCAB as u32; // change the first token only
    let hc = model.eval_hidden(&mut model.new_state(), &c);
    assert!(
        max_abs_diff(&ha[7 * N_EMBD..], &hc[7 * N_EMBD..]) > 1e-3,
        "last token ignores history"
    );
}

/// A snapshot of the state can be resumed independently.
#[test]
fn state_clone_forks_the_sequence() {
    let file = TempModel(ternary_model(6));
    let model = CpuModel::load(&file.0).unwrap();
    let toks = tokens(10, 9);
    let mut s = model.new_state();
    model.eval(&mut s, &toks[..6]);
    let mut fork = s.clone();
    let l1 = model.eval(&mut s, &toks[6..]);
    model.eval(&mut fork.clone(), &[1, 2, 3]); // must not disturb `fork`
    let l2 = model.eval(&mut fork, &toks[6..]);
    assert_eq!(l1, l2);
}

/// The folded model must compute the same function as the plain one: the
/// forward pass has to undo signs, block Hadamard, head regrouping and the
/// latent embedding exactly as the fold applied them.
#[test]
fn hadamard_fold_is_undone() {
    let (plain, folded) = dense_pair(11);
    let (plain, folded) = (TempModel(plain), TempModel(folded));
    let m_plain = CpuModel::load(&plain.0).unwrap();
    let m_fold = CpuModel::load(&folded.0).unwrap();
    assert!(m_plain.hparams().hadamard.is_none());
    let h = m_fold.hparams().hadamard.as_ref().unwrap();
    assert_eq!(h.block_size, HAD_BLOCK);
    assert_eq!(h.signs.len(), 3);
    assert!(h.gdn_v_grouped);

    let toks = tokens(9, 21);
    assert!(max_abs_diff(&m_plain.embed(&toks), &m_fold.embed(&toks)) < 1e-5);

    // compare every checkpoint of every layer
    let mut trace_plain = Vec::new();
    let l_plain = m_plain.eval_traced(&mut m_plain.new_state(), &toks, &mut |it| {
        trace_plain.push((it.layer, it.name, it.data.to_vec()));
    });
    let mut i = 0;
    let l_fold = m_fold.eval_traced(&mut m_fold.new_state(), &toks, &mut |it| {
        let (layer, name, data) = &trace_plain[i];
        assert_eq!((it.layer, it.name), (*layer, *name));
        let d = max_abs_diff(it.data, data);
        assert!(
            d < 2e-3,
            "layer {layer:?} {name}: folded differs from plain by {d}"
        );
        i += 1;
    });
    assert_eq!(i, trace_plain.len());
    assert!(max_abs_diff(&l_plain, &l_fold) < 2e-3);
    // and the output is not trivially constant
    let spread = l_plain.iter().cloned().fold(f32::MIN, f32::max)
        - l_plain.iter().cloned().fold(f32::MAX, f32::min);
    assert!(spread > 0.1, "degenerate logits (spread {spread})");
}

/// Trace checkpoints: names, order and widths are part of the public contract.
#[test]
fn trace_checkpoints() {
    let file = TempModel(ternary_model(8));
    let model = CpuModel::load(&file.0).unwrap();
    let toks = tokens(3, 4);
    let mut seen: Vec<(Option<usize>, &'static str, usize)> = Vec::new();
    let logits = model.eval_traced(&mut model.new_state(), &toks, &mut |it| {
        assert_eq!(it.data.len() % it.n_tokens, 0);
        seen.push((it.layer, it.name, it.data.len() / it.n_tokens));
    });
    let layer = |il: usize| -> Vec<(&'static str, usize)> {
        seen.iter()
            .filter(|s| s.0 == Some(il))
            .map(|s| (s.1, s.2))
            .collect()
    };
    let tail = [
        ("attn_residual", N_EMBD),
        ("attn_post_norm", N_EMBD),
        ("ffn_swiglu", N_FF),
        ("ffn_out", N_EMBD),
        ("l_out", N_EMBD),
    ];
    let mut gdn = vec![
        ("attn_norm", N_EMBD),
        ("linear_attn_qkv_mixed", CONV_DIM),
        ("z", VALUE_DIM),
        ("beta", GDN_NV),
        ("alpha", GDN_NV),
        ("conv_output_raw", CONV_DIM),
        ("conv_output_silu", CONV_DIM),
        ("q_conv_predelta", KEY_DIM),
        ("k_conv_predelta", KEY_DIM),
        ("v_conv_predelta", VALUE_DIM),
        ("gdn_output", VALUE_DIM),
        ("final_output", VALUE_DIM),
        ("linear_attn_out", N_EMBD),
    ];
    gdn.extend(tail);
    let mut attn = vec![
        ("attn_norm", N_EMBD),
        ("Qcur_full", 2 * ATTN_W),
        ("Qcur_normed", ATTN_W),
        ("Kcur_normed", KV_W),
        ("Qcur", ATTN_W),
        ("Kcur", KV_W),
        ("Vcur", KV_W),
        ("attn_pregate", ATTN_W),
        ("attn_gated", ATTN_W),
        ("attn_output", N_EMBD),
    ];
    attn.extend(tail);
    assert_eq!(layer(0), gdn);
    assert_eq!(layer(3), attn);
    assert_eq!(seen.first().unwrap(), &(None, "input_embed", N_EMBD));
    let n = seen.len();
    assert_eq!(seen[n - 2], (None, "result_norm", N_EMBD));
    assert_eq!(seen[n - 1], (None, "result_output", N_VOCAB));
    assert_eq!(logits.len(), N_VOCAB);
}

/// The ggml-CPU emulation only adds rounding noise.
#[test]
fn ggml_cpu_numerics_stay_close_to_exact() {
    let file = TempModel(ternary_model(10));
    let exact = CpuModel::load(&file.0).unwrap();
    let emu = CpuModel::load_with(&file.0, Numerics::GgmlCpu).unwrap();
    assert_eq!(emu.numerics(), Numerics::GgmlCpu);
    let toks = tokens(6, 3);
    let a = exact.eval(&mut exact.new_state(), &toks);
    let b = emu.eval(&mut emu.new_state(), &toks);
    let d = max_abs_diff(&a, &b);
    let scale = a.iter().map(|v| v.abs()).fold(0.0, f32::max);
    assert!(d > 0.0, "emulation had no effect");
    assert!(
        d < 0.25 * scale.max(1.0),
        "emulation diverged: {d} (logit scale {scale})"
    );
}

#[test]
#[should_panic(expected = "out of range")]
fn rejects_out_of_range_token() {
    let file = TempModel(ternary_model(12));
    let model = CpuModel::load(&file.0).unwrap();
    model.eval(&mut model.new_state(), &[N_VOCAB as u32]);
}
