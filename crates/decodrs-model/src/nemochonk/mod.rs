//! `nemochonk` architecture (NemoChonk-Nano-95B-A7B-Preview):
//! 3-stream static mHC hyper-connections + Householder-3 Gated DeltaNet
//! recurrent layers + MQA (NoPE, `head_dim=256`) with Lightning Indexer top-k
//! sparse attention + latent-space ReLU²-softcapped 512-expert MoE + shared expert.

pub mod forward;
pub mod gpu;
pub mod hparams;
pub mod model;
pub mod weights;

pub use forward::NemoChonkState;
pub use gpu::NemoChonkGpu;
pub use hparams::{NemoChonkHparams, ARCH};
pub use model::NemoChonkModel;
pub use weights::NemoChonkWeights;
