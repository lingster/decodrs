//! Plain-f32 CPU reference forward pass for the `qwen4exp` architecture
//! (Qwen3.8-Flash-Next). The specification is
//! `docs/qwen4exp-architecture.md`; these modules transcribe it.
//!
//! ```no_run
//! use decodrs_model::qwen4::Qwen4Model;
//! // the first shard; the second (the n-gram table) is found by its name
//! let model = Qwen4Model::load("Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf").unwrap();
//! let mut state = model.new_state();
//! let logits = model.eval(&mut state, &[760]);
//! # let _ = logits;
//! ```
//!
//! | module | what |
//! |---|---|
//! | [`hparams`] | hyper-parameters (`general.architecture = qwen4exp`) |
//! | [`split`] | the shards of a split GGUF, all memory-mapped |
//! | [`weights`] | the tensors (packed, rows decoded on demand by [`crate::inkling::mat::Mat`]) |
//! | [`norm`], [`hc`] | grouped / L2 norms; hyper-connection mixers and combines |
//! | [`ple`] | the n-gram hash embedding: host-side hash, table rows, the PLE block |
//! | [`gdn`] | the recurrent (gated delta net) blocks |
//! | [`attn`], [`qsa`] | full attention and its indexer (pooled keys, top-k pool selection) |
//! | [`moe`] | routed experts plus the gated shared expert |
//! | [`state`] | what a sequence carries |
//! | [`model`] | the block schedule and the output head |
//! | [`forward`] | [`decodrs_api::Forward`] with snapshots |
//! | [`batch`] | the many-sequence pass on a `decodrs_gpu` backend |

pub mod attn;
pub mod batch;
pub mod dflash;
pub mod forward;
pub mod gdn;
pub mod hc;
pub mod hparams;
pub mod model;
pub mod moe;
pub mod mtp;
pub mod norm;
pub mod ple;
pub mod qsa;
pub mod record;
pub mod split;
pub mod state;
pub mod weights;

pub use forward::Qwen4Forward;
pub use hparams::Qwen4Hparams;
pub use model::Qwen4Model;
pub use state::Qwen4State;
