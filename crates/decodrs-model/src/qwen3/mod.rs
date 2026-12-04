//! The `qwen3` architecture (Qwen3-0.6B and its family): a plain pre-norm
//! transformer. Specification and port notes: `docs/qwen3-port.md`.
//!
//! ```text
//! x = token_embd[tok]
//! for each of n_layer layers:
//!     h = rms_norm(x; attn_norm)
//!     q = rope(rms_norm_hd(attn_q h; attn_q_norm))     k = rope(rms_norm_hd(attn_k h; attn_k_norm))
//!     v = attn_v h;  append k, v at the row's position
//!     x = x + attn_output(softmax(q K^T / sqrt(hd)) V)   (causal, GQA)
//!     h = rms_norm(x; ffn_norm)
//!     x = x + ffn_down(silu(ffn_gate h) * ffn_up h)
//! logits = output(rms_norm(x; output_norm))           (output = token_embd when tied)
//! ```
//!
//! RoPE is NeoX-paired over the whole head (`rope_type NEOX`), theta
//! `rope.freq_base`.
//!
//! | module | what |
//! |---|---|
//! | [`hparams`] | hyper-parameters |
//! | [`weights`] | the tensors (packed, decoded row by row) |
//! | [`model`] | the CPU reference pass and its state (K/V rows only) |
//! | [`forward`] | [`decodrs_api::Forward`] over it |
//! | [`batch`] | the device pass for many sequences |

pub mod batch;
pub mod forward;
pub mod hparams;
pub mod model;
pub mod weights;

pub use forward::Qwen3Forward;
pub use hparams::{Qwen3Hparams, ARCH};
pub use model::{Q3Numerics, Qwen3Model, Qwen3State};
