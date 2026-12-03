//! Plain-f32 CPU reference forward pass for the `inkling2_loop`
//! architecture (Inkling-2-Mini). The specification is
//! `docs/inkling2-architecture.md`; these modules transcribe it.
//!
//! ```no_run
//! use decodrs_model::inkling::InklingModel;
//! let model = InklingModel::load("Inkling-2-Mini-UD-Q4_K_XL.gguf").unwrap();
//! let mut state = model.new_state();
//! let logits = model.eval(&mut state, &[9906]);
//! # let _ = logits;
//! ```
//!
//! | module | what |
//! |---|---|
//! | [`hparams`] | hyper-parameters and the cache-slot (layer visit) numbering |
//! | [`mat`] | packed weights, decoded row by row (Q8_0, NVFP4, BF16, F32) |
//! | [`weights`] | the tensors of the file |
//! | [`kernels`], [`conv`], [`mix`] | norms/clips/activations, short convolutions, depth attention and loop controllers |
//! | [`attention`], [`moe`] | the two sub-blocks of a layer |
//! | [`state`] | per-sequence state: key/value cache and conv history per slot |
//! | [`model`] | the layer schedule (prelude, 3 passes of the core, coda) and the output |
//! | [`forward`] | [`decodrs_api::Forward`] with snapshots |

pub mod attention;
pub mod batch;
pub mod conv;
pub mod forward;
pub mod hparams;
pub mod kernels;
pub mod mat;
pub mod mix;
pub mod model;
pub mod moe;
pub mod state;
pub mod weights;

pub use forward::InklingForward;
pub use hparams::InklingHparams;
pub use model::InklingModel;
pub use state::{InklingState, SlotState};

/// Which arithmetic the pass uses where the reference llama.cpp is lossy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Numerics {
    /// Plain f32 everywhere: the specification.
    #[default]
    Exact,
    /// Round like ggml's CPU backend (`llama-eval-callback -ngl 0`): Q8_0
    /// activations in front of Q8_0 and NVFP4 matmuls, bf16 activations in
    /// front of BF16 matmuls, f16 keys, values and queries in attention.
    /// For debugging against tensor dumps layer by layer.
    GgmlCpu,
    /// Plain f32 with the keys and values rounded to f16 as the device
    /// cache stores them (`inkling::batch`): the reference the batched pass
    /// is checked against to rounding level.
    F16Cache,
}

/// One intermediate activation handed to a trace callback.
pub struct TraceItem<'a> {
    /// Cache slot (layer visit, upstream's `il` in `cb(.., il)`), or `None` for model-level tensors.
    pub slot: Option<usize>,
    pub name: &'static str,
    /// Tokens in this chunk; `data.len() / n_tokens` is the row width.
    pub n_tokens: usize,
    /// `[n_tokens][width]`, token-major.
    pub data: &'a [f32],
}

/// Hands checkpoints to an optional callback, tagged with the current slot.
pub struct Tracer<'a> {
    cb: Option<&'a mut dyn FnMut(TraceItem<'_>)>,
    slot: Option<usize>,
    n_tokens: usize,
}

impl<'a> Tracer<'a> {
    pub fn new(cb: Option<&'a mut dyn FnMut(TraceItem<'_>)>) -> Self {
        Tracer { cb, slot: None, n_tokens: 0 }
    }

    /// Set the slot and token count of the following checkpoints.
    pub fn at(&mut self, slot: Option<usize>, n_tokens: usize) -> &mut Self {
        self.slot = slot;
        self.n_tokens = n_tokens;
        self
    }

    /// A callback is attached (worth building trace-only data).
    pub fn on(&self) -> bool {
        self.cb.is_some()
    }

    pub fn emit(&mut self, name: &'static str, data: &[f32]) {
        if let Some(cb) = self.cb.as_mut() {
            cb(TraceItem { slot: self.slot, name, n_tokens: self.n_tokens, data });
        }
    }
}
