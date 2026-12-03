//! Unit tests of [`super`] on Inkling-2-Mini's values (no model file needed).

use super::*;

/// The values of Inkling-2-Mini.
fn mini() -> InklingHparams {
    InklingHparams {
        n_vocab_padded: 201024,
        n_vocab: 200058,
        n_ctx_train: 1 << 20,
        n_embd: 2304,
        n_layer: 24,
        n_head: 24,
        n_head_kv: 8,
        head_dim: 128,
        f_norm_rms_eps: 1e-6,
        f_qk_clip: 22.627417,
        n_relative: 16,
        n_relative_extent: 1024,
        f_relative_clip: 8.0,
        n_log_scale_floor: 8192,
        f_log_scale_alpha: 0.1,
        n_swa: 1024,
        swa: (0..24).map(|i| i % 6 != 5).collect(),
        n_conv: 4,
        attn_res_block: 6,
        n_expert: 128,
        n_expert_used: 8,
        n_ff_exp: 1152,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        expert_weights_scale: 8.0,
        f_final_logit_softcapping: 30.0,
        loop_start: 6,
        loop_end: 18,
        n_passes: 3,
        gate_rank: 64,
        eos_token_id: None,
    }
}

#[test]
fn slots() {
    let hp = mini();
    hp.validate().unwrap();
    assert_eq!(hp.n_slot(), 48);
    assert_eq!(hp.slot_of(6, 1), 24);
    assert_eq!(hp.slot_of(17, 2), 47);
    for pass in 0..3 {
        for il in 6..18 {
            assert_eq!(hp.slot_phys(hp.slot_of(il, pass)), il);
        }
    }
    let full: Vec<usize> = (0..48).filter(|&s| !hp.is_swa(hp.slot_phys(s))).collect();
    assert_eq!(full, [5, 11, 17, 23, 29, 35, 41, 47]);
    assert_eq!(hp.n_conv_channels(), 6656);
}

#[test]
fn log_scale() {
    let hp = mini();
    assert_eq!(hp.tau(0), 1.0);
    assert_eq!(hp.tau(8191), 1.0);
    assert!((hp.tau(16383) - (1.0 + 0.1 * 2f32.ln())).abs() < 1e-6);
}
