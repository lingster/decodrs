//! `bonsai-server` binary: OpenAI-compatible server for Ternary-Bonsai-2-27B
//! (`general.architecture = qwen35`) and Gemma 4 (`gemma4`); the forward pass
//! is picked from the GGUF's architecture ([`make_forward`]).
//!
//! Accepts the llama-server flags the runbook launchers pass (`-ngl`, `-fa`,
//! `-ctk`, `-ctv`, `--jinja`, `-np`, `--spec-*`, ...) so the same launch line
//! works; the ones that have no meaning here are ignored.

use std::sync::Arc;

use bonsai_api::{Engine, Forward, GenParams};
use bonsai_chat::ChatDefaults;
use bonsai_engine::{load_cpu_forward, CacheConfig, ModelEngine};
use bonsai_server::mock::MockEngine;
use bonsai_server::{router, ServerConfig};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "bonsai-server",
    about = "OpenAI-compatible server (llama-server --jinja compatible subset)"
)]
struct Args {
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to listen on.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Path to the GGUF model.
    #[arg(short = 'm', long)]
    model: Option<String>,
    /// Context size in tokens (one slot, so this is also n_ctx_slot).
    #[arg(short = 'c', long = "ctx", alias = "ctx-size", default_value_t = 4096)]
    ctx: usize,
    /// Forward-pass backend.
    #[arg(long, default_value = "gpu", value_parser = ["cpu", "gpu"])]
    backend: String,
    /// CPU threads for the CPU backend (sets RAYON_NUM_THREADS; default: all cores).
    #[arg(short = 't', long)]
    threads: Option<usize>,
    /// Maximum number of prompt-cache snapshots (qwen35: recurrent states,
    /// ~157 MB of VRAM each on the GPU backend; gemma4: copies of the KV
    /// cache, which grow with the prompt). 0 = only reuse the live state.
    #[arg(long, default_value_t = 8)]
    snapshots: usize,
    /// Snapshot every N absolute positions during long prefills (0 = off).
    #[arg(long, default_value_t = 4096)]
    snapshot_interval: usize,
    /// Tokens per forward call during prompt processing.
    #[arg(long, default_value_t = 512)]
    prefill_chunk: usize,
    /// Reasoning effort given to the chat template ("default" keeps the
    /// template default; this template accepts low / medium / xhigh).
    #[arg(long, default_value = "medium")]
    reasoning_effort: String,
    /// Thinking on|off|auto (like llama-server --reasoning).
    #[arg(long, default_value = "auto")]
    reasoning: String,
    /// Reasoning extraction: deepseek (reasoning_content) | none (inline in content).
    #[arg(long, default_value = "deepseek")]
    reasoning_format: String,
    /// Model name reported by /v1/models (defaults to the GGUF file name).
    #[arg(short = 'a', long)]
    alias: Option<String>,
    /// Serve the scripted MockEngine instead of a real model.
    #[arg(long)]
    mock: bool,
    /// Per-token delay for --mock, in milliseconds.
    #[arg(long, default_value_t = 0)]
    mock_delay_ms: u64,
    /// Log request bodies and rendered prompts to stderr.
    #[arg(long)]
    log_requests: bool,

    // --- sampling defaults (requests may override) ---
    /// Default temperature.
    #[arg(long)]
    temp: Option<f32>,
    /// Default top-p.
    #[arg(long)]
    top_p: Option<f32>,
    /// Default top-k (0 = disabled).
    #[arg(long)]
    top_k: Option<usize>,
    /// Default min-p (0 = disabled).
    #[arg(long)]
    min_p: Option<f32>,

    // --- llama-server flags accepted for launch-line compatibility ---
    /// Slots (-np). Only 1 is supported.
    #[arg(long = "parallel", default_value_t = 1)]
    parallel: usize,
    /// (-ngl) ignored.
    #[arg(long = "n-gpu-layers", alias = "gpu-layers", hide = true)]
    n_gpu_layers: Option<String>,
    /// (-fa [on|off|auto]) ignored.
    #[arg(long = "flash-attn", num_args = 0..=1, hide = true)]
    flash_attn: Option<Option<String>>,
    /// (-ctk) ignored.
    #[arg(long = "cache-type-k", hide = true)]
    cache_type_k: Option<String>,
    /// (-ctv) ignored.
    #[arg(long = "cache-type-v", hide = true)]
    cache_type_v: Option<String>,
    /// Ignored (the chat template is always applied with Jinja).
    #[arg(long, hide = true)]
    jinja: bool,
    /// Speculative decoding: `draft-mtp` drafts one token per step with the
    /// model's MTP head and verifies it in the same pass (the default when
    /// the model has such a head; the output is the same either way);
    /// `none` turns drafting off and does not load the head.
    #[arg(long)]
    spec_type: Option<String>,
    /// Tokens drafted per step: 0 turns drafting off; one token is drafted
    /// whatever larger value is given.
    #[arg(long)]
    spec_draft_n_max: Option<String>,
    /// Same as `--spec-type none`.
    #[arg(long)]
    no_draft: bool,
}

/// Whether to draft, from `--spec-type` / `--spec-draft-n-max` / `--no-draft`
/// (with a note for requests this server does not implement).
fn want_draft(args: &Args) -> (bool, Vec<String>) {
    let mut notes = Vec::new();
    let mut on = !args.no_draft;
    match args.spec_type.as_deref() {
        None | Some("draft-mtp") => {}
        Some("none") | Some("off") => on = false,
        Some(other) => notes.push(format!("--spec-type {other} is not implemented (only draft-mtp); drafting with the model's MTP head if it has one")),
    }
    if let Some(v) = &args.spec_draft_n_max {
        match v.parse::<usize>() {
            Ok(0) => on = false,
            Ok(1) => {}
            Ok(n) => notes.push(format!("--spec-draft-n-max {n}: one token is drafted per step")),
            Err(_) => notes.push(format!("--spec-draft-n-max {v}: not a number, ignored")),
        }
    }
    (on, notes)
}

/// Map llama-server's multi-letter single-dash flags to long options clap
/// understands (`-ngl 99` -> `--n-gpu-layers 99`, `-fa=on` -> `--flash-attn=on`).
fn normalize_args(args: impl IntoIterator<Item = String>) -> Vec<String> {
    const MAP: &[(&str, &str)] = &[
        ("-ngl", "--n-gpu-layers"),
        ("-fa", "--flash-attn"),
        ("-ctk", "--cache-type-k"),
        ("-ctv", "--cache-type-v"),
        ("-np", "--parallel"),
    ];
    args.into_iter()
        .map(|a| {
            for (short, long) in MAP {
                if a == *short {
                    return long.to_string();
                }
                if let Some(v) = a.strip_prefix(&format!("{short}=")) {
                    return format!("{long}={v}");
                }
            }
            a
        })
        .collect()
}

// ============================================================================
// INTEGRATION POINT (GPU): construct the GPU forward pass here.
// To target another GPU, construct `GpuModel` with a different `bonsai_gpu::Backend`.
// Everything else (tokenizer, prompt cache, sampler) is backend-independent.
// ============================================================================
fn gpu_forward(path: &str, n_ctx: usize, draft: bool) -> Result<Box<dyn Forward>, String> {
    use bonsai_model::{GpuModel, GpuOptions, ModelError};
    let load = |mtp: bool| {
        let nv = bonsai_gpu::nv::NvBackend::new().map_err(|e| ModelError::Device(e.to_string()))?;
        GpuModel::load_with(path, nv, GpuOptions { mtp, ..GpuOptions::new(n_ctx) })
    };
    let model = match load(draft) {
        Ok(m) => m,
        // a draft head this build cannot load is not a reason to refuse the model
        Err(ModelError::Unsupported(why)) if draft => {
            let m = load(false).map_err(|_| format!("unsupported model: {why}"))?;
            eprintln!("srv    load_model: warning: the MTP draft head was not loaded ({why}); decoding without drafts");
            m
        }
        Err(e) => return Err(e.to_string()),
    };
    if model.has_draft_head() {
        eprintln!("srv    load_model: MTP draft head loaded: speculative decoding 'draft-mtp', 1 drafted token per step");
    } else if draft {
        eprintln!("srv    load_model: the model has no MTP draft head; decoding without drafts");
    }
    Ok(Box::new(model))
}

/// The model families this server runs, from `general.architecture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arch {
    /// Ternary-Bonsai-2 (Qwen3.5 hybrid; optional MTP draft head).
    Qwen35,
    /// Gemma 4 (pure attention, no draft head).
    Gemma4,
}

impl Arch {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "qwen35" => Ok(Self::Qwen35),
            "gemma4" => Ok(Self::Gemma4),
            other => Err(format!(
                "unsupported architecture '{other}' (supported: qwen35, gemma4)"
            )),
        }
    }

    fn of_file(path: &str) -> Result<Self, String> {
        let g = bonsai_gguf::GgufFile::open(std::path::Path::new(path))
            .map_err(|e| format!("{path}: {e}"))?;
        let name = g
            .meta_str("general.architecture")
            .ok_or_else(|| format!("{path}: no general.architecture key"))?;
        Self::parse(name)
    }

    /// Whether the forward pass can draft tokens (`--spec-type draft-mtp`).
    fn can_draft(self) -> bool {
        self == Self::Qwen35
    }
}

// ============================================================================
// INTEGRATION POINT (GPU, Gemma 4): construct the Gemma 4 GPU forward pass.
// Replace the body with the device implementation once it is merged, e.g.
//
//     let nv = bonsai_gpu::nv::NvBackend::new().map_err(|e| e.to_string())?;
//     let m = bonsai_model::gemma4::Gemma4Gpu::load_with(path, nv, options(n_ctx))
//         .map_err(|e| e.to_string())?;
//     Ok(Box::new(m))
//
// It must return a `bonsai_api::Forward` with `n_ctx()` == `n_ctx`, `n_vocab()`
// >= the tokenizer's 262144 tokens, and snapshot/restore (the prompt cache's
// only way back to an earlier position; see `bonsai_engine::session`). No
// draft head: `draft()` keeps its default (`None`).
// ============================================================================
fn gemma4_gpu_forward(path: &str, n_ctx: usize) -> Result<Box<dyn Forward>, String> {
    use bonsai_model::gemma4::{Gemma4Gpu, Gemma4GpuOptions};
    let nv = bonsai_gpu::nv::NvBackend::new().map_err(|e| e.to_string())?;
    let mut opts = Gemma4GpuOptions::new(n_ctx);
    // Mat-mul inputs are rounded to 8 bits per block of 32 like the
    // reference llama.cpp CUDA backend by default (matching the reference
    // needs it, see `Gemma4GpuOptions::act_q8`). BONSAI_GEMMA_ACT_Q8=256
    // picks another block, BONSAI_GEMMA_ACT_Q8=0 (or off / exact) the
    // exact f32 pass.
    if let Ok(s) = std::env::var("BONSAI_GEMMA_ACT_Q8") {
        opts.act_q8 = Gemma4GpuOptions::parse_act_q8(&s)?;
    }
    let m = Gemma4Gpu::load_with(path, nv, opts).map_err(|e| e.to_string())?;
    let r = m.load_report();
    eprintln!("gemma4: loaded on the GPU in {:.1} s, {} MiB of device memory, n_ctx {n_ctx}", r.seconds, r.device_bytes() >> 20);
    Ok(Box::new(m))
}

/// The forward pass for `arch` on `backend` (`cpu` | `gpu`).
fn make_forward(
    arch: Arch,
    path: &str,
    backend: &str,
    n_ctx: usize,
    draft: bool,
) -> Result<Box<dyn Forward>, String> {
    Ok(match (arch, backend) {
        // the CPU pass dispatches on the file's architecture itself
        (_, "cpu") => load_cpu_forward(path, n_ctx)?,
        (Arch::Qwen35, _) => gpu_forward(path, n_ctx, draft)?,
        (Arch::Gemma4, _) => gemma4_gpu_forward(path, n_ctx)?,
    })
}

fn load_engine(args: &Args) -> Result<(Arc<dyn Engine>, Arch), String> {
    let Some(path) = &args.model else {
        return Err("--model <gguf> is required (or use --mock)".into());
    };
    let arch = Arch::of_file(path)?;
    let draft = want_draft(args).0;
    if arch == Arch::Gemma4 {
        if draft {
            eprintln!("srv    load_model: gemma4 has no MTP draft head; speculative decoding is off");
        }
        if args.snapshots > 0 {
            eprintln!(
                "srv    load_model: gemma4: prompt-cache snapshots ({} max) are copies of the KV cache \
                 (they grow with the prompt; --snapshots 0 keeps only the live state)",
                args.snapshots
            );
        }
    }
    let forward = make_forward(arch, path, &args.backend, args.ctx, draft && arch.can_draft())?;
    let cache = CacheConfig {
        max_snapshots: args.snapshots,
        snapshot_interval: args.snapshot_interval,
        prefill_chunk: args.prefill_chunk,
        verbose: true,
        ..CacheConfig::default()
    };
    let engine: Arc<dyn Engine> = Arc::new(ModelEngine::from_gguf(path, forward, cache)?);
    Ok((engine, arch))
}

fn default_params(args: &Args) -> GenParams {
    let mut p = GenParams::default();
    if let Some(t) = args.temp {
        p.temperature = t;
    }
    if let Some(v) = args.top_p {
        p.top_p = v;
    }
    if let Some(k) = args.top_k {
        p.top_k = k;
    }
    if let Some(m) = args.min_p {
        p.min_p = m;
    }
    p.draft = want_draft(args).0;
    p
}

#[tokio::main]
async fn main() {
    let args = Args::parse_from(normalize_args(std::env::args()));
    if let Some(n) = args.threads {
        // read when the CPU backend's thread pool starts (first use)
        std::env::set_var("RAYON_NUM_THREADS", n.max(1).to_string());
    }

    if args.parallel > 1 {
        eprintln!(
            "srv  llama_server: warning: -np {} requested but only 1 slot is supported; using 1",
            args.parallel
        );
    }
    let _ignored = (
        &args.n_gpu_layers,
        &args.flash_attn,
        &args.cache_type_k,
        &args.cache_type_v,
        args.jinja,
    );
    for note in want_draft(&args).1 {
        eprintln!("srv  llama_server: warning: {note}");
    }

    let mut arch = None;
    let engine: Arc<dyn Engine> = if args.mock {
        let mut m = MockEngine::chat_default();
        m.n_ctx = args.ctx;
        m.token_delay = std::time::Duration::from_millis(args.mock_delay_ms);
        Arc::new(m)
    } else {
        eprintln!(
            "srv    load_model: loading model '{}' (backend {})",
            args.model.as_deref().unwrap_or(""),
            args.backend
        );
        match load_engine(&args) {
            Ok((e, a)) => {
                arch = Some(a);
                e
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    };
    eprintln!(
        "srv    load_model: initializing, n_slots = 1, n_ctx_slot = {}, kv_unified = 'false'",
        engine.n_ctx()
    );

    let mut chat = ChatDefaults::with_reasoning_effort(&args.reasoning_effort);
    match args.reasoning.as_str() {
        "on" | "true" | "1" => {
            chat.enable_thinking = true;
            chat.template_kwargs
                .insert("enable_thinking".into(), true.into());
        }
        "off" | "false" | "0" => {
            chat.enable_thinking = false;
            chat.template_kwargs
                .insert("enable_thinking".into(), false.into());
        }
        _ => {}
    }
    chat.extract_reasoning = args.reasoning_format != "none";

    let alias = args.alias.clone().unwrap_or_else(|| match &args.model {
        Some(p) => std::path::Path::new(p)
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_else(|| p.clone()),
        None => "bonsai-mock".into(),
    });
    let mut params = default_params(&args);
    params.draft &= arch.is_none_or(Arch::can_draft);
    let cfg = ServerConfig {
        model_alias: alias,
        chat,
        log_requests: args.log_requests,
        default_params: params,
        log_timings: true,
        model_path: args.model.clone().unwrap_or_default(),
    };
    let app = match router(engine, cfg) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let addr = format!("{}:{}", args.host, args.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("srv  llama_server: model loaded");
    eprintln!("srv  llama_server: listening on http://{addr}");
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    if let Err(e) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
    {
        eprintln!("server error: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Args {
        let argv = std::iter::once("bonsai-server".to_string())
            .chain(line.split_whitespace().map(String::from));
        Args::try_parse_from(normalize_args(argv)).unwrap()
    }

    #[test]
    fn runbook_launch_line_parses() {
        let a = parse(
            "-m /x/model.gguf -ngl 99 -fa on -c 65536 -np 1 -ctk q4_0 -ctv q4_0 --jinja \
             --reasoning-effort medium --temp 1.0 --top-p 0.95 --top-k 20 \
             --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8899",
        );
        assert_eq!(a.model.as_deref(), Some("/x/model.gguf"));
        assert_eq!(a.ctx, 65536);
        assert_eq!(a.port, 8899);
        assert_eq!(a.parallel, 1);
        assert_eq!(a.backend, "gpu");
        let p = default_params(&a);
        assert_eq!(
            (p.temperature, p.top_p, p.top_k, p.min_p),
            (1.0, 0.95, 20, 0.05)
        );
    }

    #[test]
    fn bare_fa_and_backend_flags() {
        let a = parse("--model m.gguf -fa --jinja --backend cpu --snapshots 3 -np 2 --min-p 0.1");
        assert_eq!(a.backend, "cpu");
        assert_eq!(a.snapshots, 3);
        assert_eq!(a.parallel, 2);
        assert_eq!(a.flash_attn, Some(None));
        assert_eq!(default_params(&a).min_p, 0.1);
        let a = parse("-m m.gguf -fa=off --ctx-size 1024");
        assert_eq!(a.flash_attn, Some(Some("off".into())));
        assert_eq!(a.ctx, 1024);
    }

    #[test]
    fn architecture_dispatch() {
        assert_eq!(Arch::parse("qwen35"), Ok(Arch::Qwen35));
        assert_eq!(Arch::parse("gemma4"), Ok(Arch::Gemma4));
        assert!(Arch::parse("llama").unwrap_err().contains("unsupported architecture 'llama'"));
        assert!(Arch::Qwen35.can_draft() && !Arch::Gemma4.can_draft());
        // no Gemma 4 GPU pass yet: a clear error, never a silent CPU fallback
        let e = make_forward(Arch::Gemma4, "/nonexistent.gguf", "gpu", 4096, false)
            .err()
            .unwrap();
        assert!(e.contains("gemma4") && e.contains("--backend cpu"), "{e}");
        // the CPU constructors are reached (and fail on the missing file)
        let e = make_forward(Arch::Gemma4, "/nonexistent.gguf", "cpu", 4096, false)
            .err()
            .unwrap();
        assert!(e.contains("/nonexistent.gguf"), "{e}");
        let e = make_forward(Arch::Qwen35, "/nonexistent.gguf", "cpu", 4096, false)
            .err()
            .unwrap();
        assert!(e.contains("/nonexistent.gguf"), "{e}");
        assert!(Arch::of_file("/nonexistent.gguf").is_err());
    }

    #[test]
    fn threads_flag() {
        assert_eq!(parse("-m m.gguf -t 8 --backend cpu").threads, Some(8));
        assert_eq!(parse("-m m.gguf").threads, None);
    }

    #[test]
    fn speculative_decoding_flags() {
        let draft = |line: &str| {
            let a = parse(line);
            let (on, notes) = want_draft(&a);
            assert_eq!(default_params(&a).draft, on);
            (on, notes.len())
        };
        // on by default, and with the runbook's flags
        assert_eq!(draft("-m m.gguf"), (true, 0));
        assert_eq!(draft("-m m.gguf --spec-type draft-mtp --spec-draft-n-max 1"), (true, 0));
        // off three ways
        assert_eq!(draft("-m m.gguf --spec-type none"), (false, 0));
        assert_eq!(draft("-m m.gguf --spec-type draft-mtp --spec-draft-n-max 0"), (false, 0));
        assert_eq!(draft("-m m.gguf --no-draft"), (false, 0));
        // requests this server does not implement are answered with a note
        assert_eq!(draft("-m m.gguf --spec-draft-n-max 4"), (true, 1));
        assert_eq!(draft("-m m.gguf --spec-type ngram-cache"), (true, 1));
        assert_eq!(draft("-m m.gguf --spec-draft-n-max many"), (true, 1));
    }
}
