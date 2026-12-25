//! The `muse-glimmer` architecture (Meta Muse Glimmer 1.5 30B): dense GQA
//! transformer with embedding RMS norm, QK-norm, 3:1 sliding-window RoPE /
//! full-attention NoPE layers, sigmoid attention output gate, post-attention
//! and post-FFN RMS norms (`eps = 1e-8`), SwiGLU FFN, and final logit scale
//! + tanh softcapping.

pub mod forward;
pub mod gpu;
pub mod hparams;
pub mod model;
pub mod weights;

pub use forward::MuseForward;
pub use gpu::MuseGpu;
pub use hparams::{MuseHparams, ARCH};
pub use model::{MuseModel, MuseNumerics, MuseState};
pub use weights::{MuseLayerWeights, MuseWeights};
