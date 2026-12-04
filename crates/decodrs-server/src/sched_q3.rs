//! Qwen3 (`general.architecture = qwen3`) behind the scheduler:
//! `qwen3::batch::Qwen3Batch` through `decodrs_sched::Q3Batch`, one replica
//! per card. Every `-np` (1 included) goes through this path.
//!
//! Limits raised for this model (it is small and stateless): up to
//! [`MAX_ROWS`] rows per pass, so `-np 256` decodes 256 rows per pass and
//! still has room for prompt rows; the rows per pass while sequences decode
//! are at least `-np` plus [`PREFILL_ROOM`].

use std::sync::Arc;

use decodrs_api::Engine;
use decodrs_gpu::q3::Qwen3Ops;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Qwen3Batch};
use decodrs_sched::{Q3Batch, SchedConfig, SchedEngine};

use crate::sched_engine::{vocab, SchedArgs};

const MIB: usize = 1 << 20;

/// Rows per pass.
const MAX_ROWS: usize = 512;
/// Prompt rows a pass keeps for prefill while every live sequence decodes.
const PREFILL_ROOM: usize = 128;
/// Positions per page: the scheduler's sharing granularity; 16 keeps the
/// half-empty last page of each of hundreds of short sequences cheap
/// (0.9 MiB on average) and the per-pass page tables short.
const PAGE_ROWS: usize = 16;
/// Device memory left free after the pool (kernel scratch, driver).
const KEEP_FREE: usize = 1024 * MIB;

/// Is the GGUF at `path` a Qwen3 model?
pub fn is_qwen3(path: &str) -> bool {
    decodrs_gguf::GgufFile::open(std::path::Path::new(path)).is_ok_and(|g| g.meta_str("general.architecture") == Some(decodrs_model::qwen3::ARCH))
}

fn options(a: &SchedArgs, budget_bytes: usize) -> Q3BatchOptions {
    Q3BatchOptions { n_ctx: a.n_ctx, page_rows: PAGE_ROWS, max_rows: MAX_ROWS, max_seqs: MAX_ROWS.min(a.parallel.max(1) + PREFILL_ROOM), budget_bytes, keep_free: KEEP_FREE }
}

/// One replica on `be`; `what` names the device in the log.
pub fn replica<B: Qwen3Ops + Send + 'static>(a: &SchedArgs, be: B, what: &str, budget_bytes: usize) -> Result<Arc<dyn Engine>, String> {
    let o = options(a, budget_bytes);
    let b = Qwen3Batch::load(a.path, be, &o)?;
    eprintln!("srv    load_model: {what}: qwen3, {}", b.memory_plan());
    let live = a.parallel.max(1).min(MAX_ROWS);
    let mixed = a.mixed_rows.max(live + PREFILL_ROOM).min(MAX_ROWS);
    eprintln!("srv    load_model: {what}: {live} sequences at once, {MAX_ROWS} rows per pass ({mixed} while sequences decode), context up to {} positions per sequence", a.n_ctx);
    let v = vocab(a.path)?;
    let boundary = v.eog_ids();
    let cfg = SchedConfig { row_cap: MAX_ROWS, mixed_row_cap: mixed, max_live: live, snapshot_interval: a.snapshot_interval, boundary, ..SchedConfig::default() };
    Ok(Arc::new(SchedEngine::new(Box::new(Q3Batch::new(b)), v, cfg)))
}

/// The NVIDIA replica on `device`: every byte the card has left as the pool.
pub fn nv_replica(a: &SchedArgs, device: i32) -> Result<Arc<dyn Engine>, String> {
    use decodrs_gpu::nv::{NvBackend, NvOptions};
    let be = NvBackend::with_options(NvOptions { device, ..NvOptions::default() }).map_err(|e| e.to_string())?;
    replica(a, be, &format!("device {device}"), 0)
}

/// The scalar CPU backend (smoke tests of the serving path).
pub fn cpu_replica(a: &SchedArgs) -> Result<Arc<dyn Engine>, String> {
    let budget = (a.n_ctx.div_ceil(PAGE_ROWS) + 1) * a.parallel.max(1) * PAGE_ROWS * 28 * 4096;
    replica(a, decodrs_gpu::cpu::CpuBackend::new(), "cpu", budget)
}
