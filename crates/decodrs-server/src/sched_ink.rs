//! Inkling-2 (`general.architecture = inkling2_loop`) behind the scheduler:
//! `inkling::batch::InklingBatch` through `decodrs_sched::InkBatch`, one
//! replica per card. Every `-np` (1 included) goes through this path: the
//! model has no single-sequence engine of its own.

use std::sync::Arc;

use decodrs_api::Engine;
use decodrs_gpu::ink::InklingOps;
use decodrs_model::inkling::batch::{InkBatchOptions, InklingBatch};
use decodrs_sched::{InkBatch, SchedConfig, SchedEngine};

use crate::sched_engine::{vocab, SchedArgs};

const MIB: usize = 1 << 20;

/// Rows per pass, and rows of one sequence per pass (the sliding rings hold
/// the window plus this many positions).
const MAX_ROWS: usize = 256;

/// Device memory left free after the pool (kernel scratch, driver).
const KEEP_FREE: usize = 512 * MIB;

/// Is the GGUF at `path` an Inkling-2 model?
pub fn is_inkling(path: &str) -> bool {
    decodrs_gguf::GgufFile::open(std::path::Path::new(path)).is_ok_and(|g| g.meta_str("general.architecture") == Some(decodrs_model::inkling::hparams::ARCH))
}

fn options(a: &SchedArgs, budget_bytes: usize) -> InkBatchOptions {
    InkBatchOptions { n_ctx: a.n_ctx, page_rows: 256, max_rows: MAX_ROWS, max_seq_rows: MAX_ROWS, max_seqs: a.parallel.max(1), budget_bytes, keep_free: KEEP_FREE }
}

/// One replica on `be`; `what` names the device in the log.
pub fn replica<B: InklingOps + Send + 'static>(a: &SchedArgs, be: B, what: &str, budget_bytes: usize) -> Result<Arc<dyn Engine>, String> {
    let b = InklingBatch::load(a.path, be, &options(a, budget_bytes))?;
    eprintln!("srv    load_model: {what}: inkling2_loop, {}", b.memory_plan());
    eprintln!("srv    load_model: {what}: {} sequences at once, {} rows per pass, context up to {} positions per sequence", a.parallel.max(1), MAX_ROWS, a.n_ctx);
    let v = vocab(a.path)?;
    let boundary = v.eog_ids();
    let cfg = SchedConfig { mixed_row_cap: a.mixed_rows.min(MAX_ROWS), row_cap: MAX_ROWS, max_live: a.parallel.max(1), snapshot_interval: a.snapshot_interval, boundary, ..SchedConfig::default() };
    Ok(Arc::new(SchedEngine::new(Box::new(InkBatch::new(b)), v, cfg)))
}

/// The NVIDIA replica on `device`: every byte the card has left as the pool.
pub fn nv_replica(a: &SchedArgs, device: i32) -> Result<Arc<dyn Engine>, String> {
    use decodrs_gpu::nv::{NvBackend, NvOptions};
    let be = NvBackend::with_options(NvOptions { device, ..NvOptions::default() }).map_err(|e| e.to_string())?;
    replica(a, be, &format!("device {device}"), 0)
}

/// The scalar CPU backend (smoke tests of the serving path; about 10 s per token).
pub fn cpu_replica(a: &SchedArgs) -> Result<Arc<dyn Engine>, String> {
    let budget = (a.parallel.max(1) * 27 + a.n_ctx.div_ceil(256) * a.parallel.max(1)) * 8 * MIB;
    replica(a, decodrs_gpu::cpu::CpuBackend::new(), "cpu", budget)
}
