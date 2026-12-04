//! Agentic serving, the pure-logic half (`docs/agentic-serving.md`,
//! sections 3-6): the [`BatchForward`] contract, the page [`alloc`]ator,
//! the prefix [`tree`] of checkpoints, the [`sched`]uler with its pure
//! [`pass`] builder, a thin threaded [`engine`] adapter implementing
//! [`decodrs_api::Engine`], and a checking [`fake`] model. No GPU here.
//!
//! # Modules
//!
//! | module | what |
//! |---|---|
//! | [`forward`] | `BatchForward`, ids, `BatchCaps`, `SeqRows` / `SeqOut` |
//! | [`alloc`] | pages + state slots from one byte budget, refcounts, page tables, fork |
//! | [`tree`] | radix tree of checkpoints, lookup, placement plan, eviction order |
//! | [`pass`] | `build_pass`: phases in, rows of the next pass out (pure) |
//! | [`sched`] | `Scheduler`: admission, waiting, passes, sampling, checkpoints, preemption |
//! | [`engine`] | `SchedThread` (the loop on a thread), `SchedEngine` (`Engine::generate`) |
//! | [`gpu`] | `GpuBatch`: `BatchForward` over `decodrs-model`'s multi-sequence passes |
//! | [`ink`] | `InkBatch`: `BatchForward` over the Inkling-2 pass (`inkling::batch`) |
//! | [`fake`] | `FakeBatchForward` (checks the contract loudly), `FakeForward` (the reference) |
//! | [`clock`] | wall clock / virtual clock for counters and the simulator |
//!
//! # Decisions where the design is silent or had to be refined
//!
//! 1. **The scheduler owns memory; the model gets explicit page tables and
//!    state slots.** The sketch's `seq_create(from: Option<CheckpointId>)`
//!    and `checkpoint(seq) -> CheckpointId` put pages and checkpoints behind
//!    the model. Then the scheduler cannot account memory (admission,
//!    eviction, "one byte budget" all need it) without mirroring the model's
//!    allocator, and a fake could only check itself. Now the model exposes
//!    primitives (`seq_open` from a slot, `save_state`, `copy_page`,
//!    `eval_batch` with a page table per entry, `release`) and promises that
//!    any mix of pages and slots within the budget fits. Sequences keep an id
//!    on the model side because draft-and-verify needs per-sequence device
//!    state (pending guess, lagging fold, last hidden state).
//! 2. **Drafts are part of a pass entry** (`SeqRows::draft`): the model
//!    guesses and evaluates the guess in the same pass and returns both
//!    logits; the scheduler resolves it (`draft_resolve`) right after
//!    sampling, so no draft is ever pending across a pass boundary or a
//!    checkpoint. A draft never evicts or preempts: it is dropped from the
//!    entry when its page does not fit.
//! 3. **Each entry says its row kind** (prefill / decode) so the model can
//!    pick the arithmetic regime per row (section 4's correctness rule).
//! 4. **A finished request's state is adopted as a checkpoint without a
//!    copy** (`seq_close` leaves the state at rest in the slot).
//! 5. **Placement = `Session::plan` exactly** (System, Chunk, Tail, End),
//!    plus Branch points: (a) a request whose prompt shares at least
//!    `branch_min_gain` more tokens with a request *prefilling right now*
//!    than with any checkpoint waits, and that request gets a Branch point
//!    at the divergence; (b) if the other request has already passed the
//!    point, the new request takes the Branch checkpoint itself on its way
//!    (it computes the prefix again; with recurrent state there is no way
//!    back); (c) if the other request sits exactly at the point between two
//!    passes, it is checkpointed on the spot. Without recurrent state (b) is
//!    unnecessary: a sequence forks from another live sequence's pages at any
//!    position.
//! 6. **Eviction** (`tree/evict.rs`): the checkpoint that saves the fewest
//!    prompt tokens over the nearest checkpoint above it goes first, and a
//!    checkpoint not used again is overtaken by newer ones once the pool has
//!    given up as many tokens as it saves (GreedyDual). No kind is special
//!    and no checkpoint is excluded for having live descendants: as an
//!    exclusion that makes every Chunk checkpoint on a long prefill
//!    unevictable, which deadlocks admission in exactly the 6 x 15K case.
//!    Only the checkpoint an admission is forking from is pinned.
//! 7. **Admission** reserves the prompt plus `decode_reserve` generated
//!    tokens (not `max_tokens`, which agent harnesses set to tens of
//!    thousands). Admission is first-come-first-served: when the oldest
//!    request does not fit, nothing younger is admitted (no starvation of
//!    big requests); a request *waiting for an in-flight prefix* does not
//!    block the queue. A request that cannot fit even with nothing else held
//!    fails with an error.
//! 8. **Preemption**: a sequence that outgrows its reservation when nothing
//!    can be evicted preempts the youngest live request, which is requeued
//!    with its generated tokens appended to its prompt (recompute; the
//!    tokens already sent are not re-sent, its RNG continues). With the fake
//!    the output is identical; on a GPU the recomputed positions go through
//!    the prefill regime instead of the decode one (section 4), so a
//!    preempted request may diverge slightly from the unpreempted run. A
//!    request alone that outgrows the pool stops with `Length`.
//! 9. **Cancellation**: `TokenSink::token` returning false (as `on_token`)
//!    stops at once, like `Session`; `TokenSink::cancelled` is polled at every
//!    pass boundary. A cancelled decoding request keeps its Finish
//!    checkpoint (Session keeps its live state); a request cancelled during
//!    prefill keeps only the checkpoints it already made.
//! 10. **Device errors** fail every live request and drop every checkpoint
//!     (the device state is unknown); queued requests stay queued.
//! 11. **Caps on rows**: live sequences are capped at the row cap so every
//!     decoder gets a row in every pass; a mixed pass (decode + prefill) has
//!     its own, smaller cap (`mixed_row_cap`), since prefill rows in a pass
//!     lengthen every decoder's step.

pub mod alloc;
pub mod clock;
pub mod engine;
mod evict_trace;
pub mod fake;
pub mod forward;
pub mod gauges;
pub mod gpu;
pub mod ink;
pub mod null;
pub mod pass;
pub mod profile;
pub mod q3;
pub mod q4;
pub mod sched;
pub mod tree;

pub use alloc::{Allocator, PageCopy, PageTable};
pub use clock::{Clock, VirtualClock, WallClock};
pub use gauges::SchedGauges;
pub use engine::{ChannelSink, Event, SchedEngine, SchedThread, Vocab};
pub use gpu::GpuBatch;
pub use ink::InkBatch;
pub use null::NullForward;
pub use q3::Q3Batch;
pub use q4::Q4Batch;
pub use forward::{BatchCaps, BatchForward, PageId, RowKind, SeqId, SeqOut, SeqRows, SlotId};
pub use pass::{build_pass, PassLimits, RowPlan, SeqPhase, SeqState};
pub use sched::{Finished, ReqCounters, SchedConfig, SchedStats, Scheduler, StepReport, StepTiming, TokenSink};
pub use tree::{placement, CkptKind, PrefixTree};
