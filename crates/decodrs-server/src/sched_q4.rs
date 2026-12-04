//! Qwen3.8-Flash-Next (`general.architecture = qwen4exp`) behind the
//! scheduler: `qwen4::batch::Qwen4Batch` through `decodrs_sched::Q4Batch`.
//! The model does not fit one 24 GB card: one replica split across two
//! cards (`Nv2Backend`, blocks `0..n/2` on the first). Every `-np` (1
//! included) goes through this path. Chat format: detected from the GGUF's
//! template (`decodrs_chat::Qwen4Format`).

use std::sync::Arc;

use decodrs_api::Engine;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Qwen4Batch};
use decodrs_model::qwen4::Qwen4Model;
use decodrs_sched::{Q4Batch, SchedConfig, SchedEngine};

use crate::sched_engine::{vocab, SchedArgs};

const MIB: usize = 1 << 20;

/// Rows per pass, and rows of one sequence per pass.
const MAX_ROWS: usize = 256;

/// Chunk checkpoints every this many positions unless `--snapshot-interval`
/// says otherwise: a checkpoint is a 124 MiB state slot, as much memory as the
/// pages of about 4,600 positions, so 4,096 would double a long prompt's cost.
pub const SNAPSHOT_INTERVAL: usize = 8192;

/// Device memory left free on each card after the pool (kernel scratch, driver).
const KEEP_FREE: usize = 768 * MIB;

/// Is the GGUF at `path` a qwen4exp model?
pub fn is_qwen4(path: &str) -> bool {
    decodrs_gguf::GgufFile::open(std::path::Path::new(path)).is_ok_and(|g| g.meta_str("general.architecture") == Some("qwen4exp"))
}

fn options(a: &SchedArgs, budget_bytes: usize) -> Q4BatchOptions {
    Q4BatchOptions { n_ctx: a.n_ctx, page_rows: 256, max_rows: MAX_ROWS, max_seq_rows: MAX_ROWS, max_seqs: a.parallel.max(1), split: None, budget_bytes, keep_free: KEEP_FREE }
}

/// The replica on `be`; `what` names the device(s) in the log.
pub fn replica<B: Qwen4Ops + Send + 'static>(a: &SchedArgs, be: B, what: &str, budget_bytes: usize) -> Result<Arc<dyn Engine>, String> {
    let m = Qwen4Model::load(a.path).map_err(|e| e.to_string())?;
    let b = Qwen4Batch::new(be, Arc::new(m), &options(a, budget_bytes))?;
    eprintln!("srv    load_model: {what}: qwen4exp, {}", b.memory_plan());
    eprintln!("srv    load_model: {what}: {} sequences at once, {} rows per pass, context up to {} positions per sequence, chunk checkpoints every {} positions", a.parallel.max(1), MAX_ROWS, a.n_ctx, a.snapshot_interval);
    let v = vocab(a.path)?;
    let boundary = v.eog_ids();
    let cfg = SchedConfig { mixed_row_cap: a.mixed_rows.min(MAX_ROWS), row_cap: MAX_ROWS, max_live: a.parallel.max(1), snapshot_interval: a.snapshot_interval, boundary, ..SchedConfig::default() };
    Ok(Arc::new(SchedEngine::new(Box::new(Q4Batch::new(b)), v, cfg)))
}

/// The two-card replica on `devices` (`DECODRS_NV2_DEVICES` otherwise).
pub fn nv2_replica(a: &SchedArgs) -> Result<Arc<dyn Engine>, String> {
    use decodrs_gpu::nv2::{Nv2Backend, Nv2Options};
    let mut o = Nv2Options::default();
    if a.devices.len() == 2 {
        o.devices = [a.devices[0], a.devices[1]];
    }
    let what = format!("devices {} + {}", o.devices[0], o.devices[1]);
    let be = Nv2Backend::with_options(o).map_err(|e| e.to_string())?;
    replica(a, be, &what, 0)
}

/// The scalar CPU backend (smoke tests of the serving path; minutes per token).
pub fn cpu_replica(a: &SchedArgs) -> Result<Arc<dyn Engine>, String> {
    let budget = (a.parallel.max(1) * 40 + a.n_ctx.div_ceil(256) * a.parallel.max(1)) * 4 * MIB;
    replica(a, decodrs_gpu::cpu::CpuBackend::new(), "cpu", budget)
}
