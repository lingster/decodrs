//! Qwen3 (`general.architecture = qwen3`) behind the scheduler:
//! `qwen3::batch::Qwen3Batch` through `decodrs_sched::Q3Batch`, one replica
//! per card. Every `-np` (1 included) goes through this path.
//!
//! Limits raised for this model (it is small and stateless): up to
//! [`DEFAULT_ROWS`] rows per pass (`DECODRS_Q3_ROWS`), so `-np 256` decodes 256 rows per pass and
//! still has room for prompt rows; the rows per pass while sequences decode
//! are at least `-np` plus [`PREFILL_ROOM`].

use std::sync::Arc;

use decodrs_api::Engine;
use decodrs_gpu::q3::Qwen3Ops;
use decodrs_model::qwen3::batch::{Q3BatchOptions, Qwen3Batch};
use decodrs_sched::{Q3Batch, SchedConfig, SchedEngine};

use crate::sched_engine::{vocab, SchedArgs};

const MIB: usize = 1 << 20;

/// Rows per pass unless `DECODRS_Q3_ROWS` says otherwise.
const DEFAULT_ROWS: usize = 512;

/// Rows per pass (`DECODRS_Q3_ROWS`, default [`DEFAULT_ROWS`]): more rows
/// make prompt passes more efficient and the first token come sooner, and
/// every decode step of a mixed pass slower.
fn max_rows() -> usize {
    std::env::var("DECODRS_Q3_ROWS").ok().and_then(|v| v.parse().ok()).filter(|&r: &usize| r >= 16).unwrap_or(DEFAULT_ROWS)
}
/// Prompt rows a pass keeps for prefill while every live sequence decodes.
const PREFILL_ROOM: usize = 128;
/// Positions per page: the scheduler's sharing granularity; 16 keeps the
/// half-empty last page of each of hundreds of short sequences cheap
/// (0.9 MiB on average) and the per-pass page tables short.
const PAGE_ROWS: usize = 16;
/// Device memory left free after the pool (kernel scratch, driver), when
/// the pool takes what is free (`DECODRS_Q3_POOL_MIB=0`).
const KEEP_FREE: usize = 1024 * MIB;
/// The page pool when `DECODRS_Q3_POOL_MIB` is not set: 4 GiB = 37,449
/// positions of 114,688 B (e.g. 256 sequences of 146), more than the
/// throughput workload keeps live at once. The card is shared; the pool is
/// sized explicitly, never from what happens to be free.
const DEFAULT_POOL_MIB: usize = 4096;

/// Generated positions reserved at admission when `DECODRS_Q3_RESERVE` is
/// not set: pages past it are taken as needed, preempting the youngest
/// request when the pool runs out. The scheduler's default (256) admits a
/// third fewer sequences into a 6 GiB pool; with the null model
/// (1.5 ms + 30 us/row, c128, 6 GiB) 16-64 halved the median time to first
/// token (0.19 -> 0.08-0.10 s) at the same throughput
/// (`q06-logs/null_policy.txt`). A per-model setting: the scheduler and the
/// other models are unchanged.
const DEFAULT_RESERVE: usize = 32;

fn decode_reserve() -> usize {
    std::env::var("DECODRS_Q3_RESERVE").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_RESERVE)
}

/// Prefill-first while a prompt backlog exists (on by default for Qwen3;
/// `DECODRS_Q3_PREFILL_FIRST=0` restores decode-first). Measured on RTX 3090:
/// cuts c=128/256 median TTFT by 2.2-2.7x (0.16->0.073 s, 1.77->0.65 s) and
/// lifts c=128/256 aggregate throughput to 6,553 / 6,401 tok/s (4,562 / 4,476
/// with a 1,000-token shared prefix).
fn prefill_first() -> bool {
    !std::env::var("DECODRS_Q3_PREFILL_FIRST").is_ok_and(|v| v == "0")
}

/// The recorded pass (`decodrs_gpu::nv::replay`), on unless
/// `DECODRS_Q3_REPLAY=0`: the kernel launches of a pass of few rows (up to
/// `DECODRS_Q3_REPLAY_ROWS`, 16) are replayed as one driver-API graph per
/// pass shape: the same kernels, arguments and order, so the same bits.
/// Measured on one RTX 3090: a one-row pass 2.81 -> 2.63 ms, c1 +5-7%,
/// c8 +2-4%, no change at 128-256 concurrent requests.
fn pass_replay() -> bool {
    !std::env::var("DECODRS_Q3_REPLAY").is_ok_and(|v| v == "0")
}

/// The pool budget in bytes (0 = what is free, less [`KEEP_FREE`]).
fn pool_bytes() -> usize {
    std::env::var("DECODRS_Q3_POOL_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_POOL_MIB) * MIB
}

/// Is the GGUF at `path` a Qwen3 model?
pub fn is_qwen3(path: &str) -> bool {
    decodrs_gguf::GgufFile::open(std::path::Path::new(path)).is_ok_and(|g| g.meta_str("general.architecture") == Some(decodrs_model::qwen3::ARCH))
}

fn options(a: &SchedArgs, budget_bytes: usize) -> Q3BatchOptions {
    Q3BatchOptions { n_ctx: a.n_ctx, page_rows: PAGE_ROWS, max_rows: max_rows(), max_seqs: max_rows().min(a.parallel.max(1) + PREFILL_ROOM), budget_bytes, keep_free: KEEP_FREE }
}

/// One replica on `be`; `what` names the device in the log.
pub fn replica<B: Qwen3Ops + Send + 'static>(a: &SchedArgs, be: B, what: &str, budget_bytes: usize) -> Result<Arc<dyn Engine>, String> {
    let o = options(a, budget_bytes);
    let b = Qwen3Batch::load(a.path, be, &o)?;
    eprintln!("srv    load_model: {what}: qwen3, {}", b.memory_plan());
    let rows = max_rows();
    let live = a.parallel.max(1).min(rows);
    let mixed = a.mixed_rows.max(live + PREFILL_ROOM).min(rows);
    eprintln!("srv    load_model: {what}: {live} sequences at once, {rows} rows per pass ({mixed} while sequences decode), context up to {} positions per sequence", a.n_ctx);
    let v = vocab(a.path)?;
    let boundary = v.eog_ids();
    let cfg = SchedConfig { row_cap: rows, mixed_row_cap: mixed, max_live: live, snapshot_interval: a.snapshot_interval, boundary, decode_reserve: decode_reserve(), prefill_first: prefill_first(), ..SchedConfig::default() };
    Ok(Arc::new(SchedEngine::new(Box::new(Q3Batch::new(b)), v, cfg)))
}

/// The NVIDIA replica on `device`, its pool `DECODRS_Q3_POOL_MIB` (default
/// [`DEFAULT_POOL_MIB`]). `DECODRS_Q3_NULL="a,b"`: no device at all, a model
/// that takes `a + b * rows` microseconds per pass and computes nothing
/// (measuring the host path, `decodrs_sched::NullForward`).
pub fn nv_replica(a: &SchedArgs, device: i32) -> Result<Arc<dyn Engine>, String> {
    use decodrs_gpu::nv::{NvBackend, NvOptions};
    if let Some((ta, tb)) = std::env::var("DECODRS_Q3_NULL").ok().and_then(|v| decodrs_sched::NullForward::parse_times(&v)) {
        return null_replica(a, ta, tb);
    }
    let mut be = NvBackend::with_options(NvOptions { device, ..NvOptions::default() }).map_err(|e| e.to_string())?;
    if pass_replay() {
        be.set_pass_replay(true).map_err(|e| e.to_string())?;
        eprintln!("srv    load_model: device {device}: recorded pass on (DECODRS_Q3_REPLAY=0 turns it off): the launches of a pass of few rows replayed as one driver-API graph per shape");
    }
    replica(a, be, &format!("device {device}"), pool_bytes())
}

/// The scheduler and server around [`decodrs_sched::NullForward`], with this
/// model's caps (vocabulary, pages) and no weights.
fn null_replica(a: &SchedArgs, ta: f64, tb: f64) -> Result<Arc<dyn Engine>, String> {
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(a.path)).map_err(|e| e.to_string())?;
    let hp = decodrs_model::qwen3::Qwen3Hparams::from_gguf(&g).map_err(|e| e.to_string())?;
    let page_bytes = (PAGE_ROWS * hp.kv_bytes_per_pos()) as u64;
    let rows = max_rows();
    let caps = decodrs_sched::BatchCaps { n_ctx: a.n_ctx, n_vocab: hp.n_vocab, max_rows: rows, page_size: PAGE_ROWS, page_bytes, state_bytes: 0, budget_bytes: pool_bytes() as u64 / page_bytes * page_bytes, draft: false };
    eprintln!("srv    load_model: NULL model ({ta} + {tb} x rows us per pass), qwen3 caps: {caps:?}");
    let live = a.parallel.max(1).min(rows);
    let mixed = a.mixed_rows.max(live + PREFILL_ROOM).min(rows);
    let v = vocab(a.path)?;
    let boundary = v.eog_ids();
    let cfg = SchedConfig { row_cap: rows, mixed_row_cap: mixed, max_live: live, snapshot_interval: a.snapshot_interval, boundary, decode_reserve: decode_reserve(), prefill_first: prefill_first(), ..SchedConfig::default() };
    Ok(Arc::new(SchedEngine::new(Box::new(decodrs_sched::NullForward::new(caps, ta, tb)), v, cfg)))
}

/// The scalar CPU backend (smoke tests of the serving path).
pub fn cpu_replica(a: &SchedArgs) -> Result<Arc<dyn Engine>, String> {
    let budget = (a.n_ctx.div_ceil(PAGE_ROWS) + 1) * a.parallel.max(1) * PAGE_ROWS * 28 * 4096;
    replica(a, decodrs_gpu::cpu::CpuBackend::new(), "cpu", budget)
}
