//! `bonsai-server` binary: OpenAI-compatible server for Ternary-Bonsai-2-27B.

use std::sync::Arc;

use bonsai_api::Engine;
use bonsai_chat::ChatDefaults;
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
    /// Context size in tokens.
    #[arg(short = 'c', long = "ctx", default_value_t = 4096)]
    ctx: usize,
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
}

// ============================================================================
// INTEGRATION POINT: construct the real engine here.
// Replace the body with e.g. `Ok(Arc::new(bonsai_model::Model::load(path, args.ctx)?))`.
// Everything else in the server only depends on `bonsai_api::Engine`.
// ============================================================================
fn load_engine(args: &Args) -> Result<Arc<dyn Engine>, String> {
    let Some(path) = &args.model else {
        return Err("--model <gguf> is required (or use --mock)".into());
    };
    Err(format!(
        "real engine not wired yet (model {path}); run with --mock for now"
    ))
}

#[tokio::main]
async fn main() {
    let args = Args::parse();

    let engine: Arc<dyn Engine> = if args.mock {
        let mut m = MockEngine::chat_default();
        m.n_ctx = args.ctx;
        m.token_delay = std::time::Duration::from_millis(args.mock_delay_ms);
        Arc::new(m)
    } else {
        match load_engine(&args) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    };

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
    let cfg = ServerConfig {
        model_alias: alias,
        chat,
        log_requests: args.log_requests,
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
    eprintln!("bonsai-server listening on http://{addr}");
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
