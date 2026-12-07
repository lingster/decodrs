//! `general.architecture = qwen4exp` (Qwen3.8-Flash-Next, Qwen4-35B-A3B)
//! behind the scheduler: `qwen4::batch::Qwen4Batch` through
//! `decodrs_sched::Q4Batch`. Every `-np` (1 included) goes through this
//! path; the chat format is detected from the GGUF's template.
//!
//! **Placement** (`--placement auto|replica|split`):
//! * `replica`: one whole model per card (`--backend gpu`: one card;
//!   `gpu2`: two, behind the request router as for Inkling), all blocks in
//!   one part, pages of 128 positions; the replicas share one host model
//!   (`token_embd` and the n-gram table mapped once).
//! * `split`: one model over two cards (`Nv2Backend`, blocks `0..n/2` on the
//!   first; `DECODRS_NV2_DEVICES` or 0,1 unless `--backend gpu2` names them),
//!   pages of 256 positions; with any GPU backend, as before.
//! * `auto` (default): `replica` when the device weights, the activations, the
//!   memory kept free and a minimum pool fit the tighter card's free memory,
//!   else `split` (Flash-Next: 35 GiB of weights, split; 35B-A3B: 18.2 GiB,
//!   a replica per card). The choice and the numbers behind it are logged.

use std::sync::Arc;

use decodrs_api::Engine;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::Backend;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Qwen4Batch};
use decodrs_model::qwen4::Qwen4Model;
use decodrs_sched::{Q4Batch, SchedConfig, SchedEngine};

use crate::sched_engine::{route_over, vocab, SchedArgs};

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;

/// Rows per pass, and rows of one sequence per pass.
const MAX_ROWS: usize = 256;

/// Chunk checkpoints every this many positions unless `--snapshot-interval`
/// says otherwise: a checkpoint is a whole state slot (124 MiB on
/// Flash-Next, as much memory as the pages of about 4,600 positions).
pub const SNAPSHOT_INTERVAL: usize = 8192;

/// Device memory left free on each card after the pool (kernel scratch, driver).
const KEEP_FREE: usize = 768 * MIB;

/// What a replica needs beside its weights for `auto` to choose it:
/// activations and tables, plus a pool worth having.
const REPLICA_EXTRA: usize = 512 * MIB;
const MIN_POOL: usize = 3 * GIB / 2;

/// Is the GGUF at `path` a qwen4exp model?
pub fn is_qwen4(path: &str) -> bool {
    decodrs_gguf::GgufFile::open(std::path::Path::new(path)).is_ok_and(|g| g.meta_str("general.architecture") == Some("qwen4exp"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    Replica,
    Split,
}

fn mtp_weight_bytes(m: &Qwen4Model) -> usize {
    let n_layer = m.hparams().n_layer;
    let prefix = format!("blk.{n_layer}.");
    m.shards().meta().tensors().iter().filter(|t| t.name.starts_with(&prefix)).map(|t| t.nbytes as usize).sum()
}

fn options(a: &SchedArgs, m: &Qwen4Model, p: Placement, budget_bytes: usize, dflash: bool, mtp_n_max: Option<usize>, kv_q4: bool) -> Q4BatchOptions {
    let (page_rows, split) = match p {
        // Under planar Q4_0 KV (112 KiB/layer per 128 tokens), 256-row pages (2.19 MiB across 10
        // layers) exceed one GDN state (2.0 MiB) so unit_bytes carries zero padding waste.
        Placement::Replica => (if kv_q4 { 256 } else { 128 }, Some(usize::MAX)),
        Placement::Split => (256, None),
    };
    let max_seqs = if dflash {
        a.parallel.max(8)
    } else if let Some(n) = mtp_n_max {
        a.parallel.max(n + 1)
    } else {
        a.parallel.max(1)
    };
    let keep_free = if dflash {
        1280 * MIB
    } else if mtp_n_max.is_some() {
        let w = mtp_weight_bytes(m);
        let kv = decodrs_model::qwen4::mtp::MtpDevice::kv_budget_bytes(m.hparams(), a.n_ctx, page_rows, kv_q4);
        // Reserve MTP weights + MTP 1-layer KV + scratch + runtime headroom.
        w + kv + 640 * MIB
    } else {
        KEEP_FREE
    };
    Q4BatchOptions { n_ctx: a.n_ctx, page_rows, max_rows: MAX_ROWS, max_seq_rows: MAX_ROWS, max_seqs, split, budget_bytes, keep_free, kv_q4 }
}

/// Bytes of the weights a device holds: shard 1 without `token_embd` (host)
/// and without the MTP blocks after the last forward block, scaled for
/// `DECODRS_Q4_EXPERT_CACHE` when active.
fn device_weight_bytes(m: &Qwen4Model) -> usize {
    let hp = m.hparams();
    let n_layer = hp.n_layer;
    let skip = |name: &str| name == "token_embd.weight" || name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok()).is_some_and(|i| i >= n_layer);
    let cache = decodrs_model::qwen4::batch::paged_exp::env_expert_cache_slots().filter(|&s| s >= hp.n_expert_used && s < hp.n_expert);
    m.shards()
        .meta()
        .tensors()
        .iter()
        .filter(|t| !skip(&t.name))
        .map(|t| {
            let b = t.nbytes as usize;
            if let Some(slots) = cache {
                if t.name.contains("_exps.") && hp.n_expert > 0 {
                    return b * slots / hp.n_expert;
                }
            }
            b
        })
        .sum()
}

/// `auto` resolved against the cards' free memory.
fn choose(m: &Qwen4Model, devices: &[i32], asked: &str) -> Result<Placement, String> {
    match asked {
        "replica" => return Ok(Placement::Replica),
        "split" => return Ok(Placement::Split),
        "auto" => {}
        other => return Err(format!("--placement {other}: auto, replica or split")),
    }
    let weights = device_weight_bytes(m);
    let mut free = usize::MAX;
    for &d in devices {
        let be = decodrs_gpu::nv::NvBackend::with_options(decodrs_gpu::nv::NvOptions { device: d, ..Default::default() }).map_err(|e| e.to_string())?;
        free = free.min(be.mem_info().map_err(|e| e.to_string())?.0);
    }
    let need = weights + REPLICA_EXTRA + KEEP_FREE + MIN_POOL;
    let p = if need <= free { Placement::Replica } else { Placement::Split };
    eprintln!(
        "srv    load_model: qwen4exp placement {p:?} (auto): device weights {} MiB + {} MiB activations + {} MiB kept free + {} MiB minimum pool = {} MiB {} the tighter card's {} MiB free",
        weights / MIB,
        REPLICA_EXTRA / MIB,
        KEEP_FREE / MIB,
        MIN_POOL / MIB,
        need / MIB,
        if p == Placement::Replica { "fit in" } else { "exceed" },
        free / MIB
    );
    Ok(p)
}

/// One pass on `be` as a scheduler engine; `what` names the device(s).
fn engine<B: Qwen4Ops + Send + 'static>(
    a: &SchedArgs,
    b: Qwen4Batch<B>,
    what: &str,
    dflash_path: Option<&str>,
    mtp_n_max: Option<usize>,
) -> Result<Arc<dyn Engine>, String> {
    eprintln!("srv    load_model: {what}: qwen4exp, {}", b.memory_plan());
    let v = vocab(a.path)?;
    if let Some(dp) = dflash_path {
        let dm = decodrs_model::qwen4::dflash::DFlashModel::load(dp)?;
        let sess = decodrs_model::qwen4::dflash::session::DFlashSession::new(b, dm)?;
        eprintln!(
            "srv    load_model: {what}: DFlash2 speculative decoding enabled ({dp}, {:.1} MiB GPU weights, block_size={})",
            sess.draft.bytes as f64 / MIB as f64,
            sess.draft.hp.block_size
        );
        return Ok(Arc::new(crate::dflash_q4::Q4DFlashEngine::new(sess, v)));
    }
    if let Some(n_max) = mtp_n_max {
        let cache = decodrs_model::qwen4::batch::paged_exp::env_expert_cache_slots();
        let sess = decodrs_model::qwen4::mtp::session::MtpSession::new(b, n_max, cache)?;
        eprintln!(
            "srv    load_model: {what}: built-in MTP (blk.{}) speculative decoding enabled (n_max={}, {:.1} MiB GPU)",
            sess.target.hparams().n_layer,
            sess.n_max,
            sess.mtp.bytes as f64 / MIB as f64,
        );
        return Ok(Arc::new(crate::mtp_q4::Q4MtpEngine::new(sess, v)));
    }
    eprintln!("srv    load_model: {what}: {} sequences at once, {} rows per pass, context up to {} positions per sequence, chunk checkpoints every {} positions", a.parallel.max(1), MAX_ROWS, a.n_ctx, a.snapshot_interval);
    let boundary = v.eog_ids();
    let cfg = SchedConfig { mixed_row_cap: a.mixed_rows.min(MAX_ROWS), row_cap: MAX_ROWS, max_live: a.parallel.max(1), snapshot_interval: a.snapshot_interval, boundary, ..SchedConfig::default() };
    Ok(Arc::new(SchedEngine::new(Box::new(Q4Batch::new(b)), v, cfg)))
}

/// The model on the cards of `a.devices` as `placement` (`auto`, `replica`, `split`) says.
pub fn load(a: &SchedArgs, placement: &str, mtp_n_max: Option<usize>, kv_q4: bool) -> Result<Arc<dyn Engine>, String> {
    let dflash_path = std::env::var("DECODRS_Q4_DFLASH").ok().filter(|s| !s.is_empty());
    let dflash = dflash_path.is_some();
    let kv_q4 = kv_q4 || std::env::var("DECODRS_Q4_KV").ok().is_some_and(|v| v.eq_ignore_ascii_case("q4_0") || v == "1");
    if kv_q4 {
        eprintln!("srv    load_model: qwen4exp planar Q4_0 KV cache enabled (144 B/head, sparse QSA active)");
    }
    let mtp_env = std::env::var("DECODRS_Q4_MTP").ok().and_then(|v| match v.as_str() {
        "" | "0" | "false" | "off" => None,
        "1" | "true" | "on" => Some(2usize),
        other => other.parse::<usize>().ok().filter(|&n| n > 0),
    });
    let mtp_n_max = if dflash { None } else { mtp_n_max.or(mtp_env) };
    let model = Arc::new(Qwen4Model::load(a.path).map_err(|e| e.to_string())?);
    let mtp_n_max = mtp_n_max.filter(|_| model.hparams().nextn_predict_layers > 0);
    let devices: Vec<i32> = if a.devices.is_empty() { vec![decodrs_gpu::nv::NvOptions::default().device] } else { a.devices.to_vec() };
    match choose(&model, &devices, placement)? {
        Placement::Replica => {
            let replay = !std::env::var("DECODRS_Q4_REPLAY").is_ok_and(|v| v == "0");
            let mut batches = Vec::new();
            for &d in &devices {
                let mut be = decodrs_gpu::nv::NvBackend::with_options(decodrs_gpu::nv::NvOptions { device: d, ..Default::default() }).map_err(|e| e.to_string())?;
                if replay {
                    be.set_pass_replay(true).map_err(|e| e.to_string())?;
                }
                batches.push((d, Qwen4Batch::new(be, model.clone(), &options(a, &model, Placement::Replica, 0, dflash, mtp_n_max, kv_q4))?));
            }
            // every replica uploaded: now the host keeps only what it reads
            batches[0].1.settle_host_cache();
            let engines = batches.into_iter().map(|(d, b)| engine(a, b, &format!("device {d}"), dflash_path.as_deref(), mtp_n_max)).collect::<Result<Vec<_>, _>>()?;
            Ok(route_over(engines, a))
        }
        Placement::Split => {
            use decodrs_gpu::nv2::{Nv2Backend, Nv2Options};
            // a model that does not fit one card takes two even without --backend gpu2
            let mut o = Nv2Options::default();
            if devices.len() == 2 {
                o.devices = [devices[0], devices[1]];
            }
            let what = format!("devices {} + {}", o.devices[0], o.devices[1]);
            let mut be = Nv2Backend::with_options(o).map_err(|e| e.to_string())?;
            if !std::env::var("DECODRS_Q4_REPLAY").is_ok_and(|v| v == "0") {
                be.set_pass_replay(true).map_err(|e| e.to_string())?;
            }
            let b = Qwen4Batch::new(be, model.clone(), &options(a, &model, Placement::Split, 0, dflash, mtp_n_max, kv_q4))?;
            b.settle_host_cache();
            engine(a, b, &what, dflash_path.as_deref(), mtp_n_max)
        }
    }
}

/// The scalar CPU backend (smoke tests of the serving path; minutes per token).
pub fn cpu_replica(a: &SchedArgs, mtp_n_max: Option<usize>, kv_q4: bool) -> Result<Arc<dyn Engine>, String> {
    let budget = (a.parallel.max(1) * 40 + a.n_ctx.div_ceil(256) * a.parallel.max(1)) * 4 * MIB;
    let model = Arc::new(Qwen4Model::load(a.path).map_err(|e| e.to_string())?);
    let mtp_n_max = mtp_n_max.filter(|_| model.hparams().nextn_predict_layers > 0);
    let b = Qwen4Batch::new(decodrs_gpu::cpu::CpuBackend::new(), model.clone(), &options(a, &model, Placement::Split, budget, false, mtp_n_max, kv_q4))?;
    engine(a, b, "cpu", None, mtp_n_max)
}
