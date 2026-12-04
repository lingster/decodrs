//! OpenAI-compatible HTTP server over the [`decodrs_api::Engine`] trait,
//! mirroring the observable behaviour of llama.cpp's `llama-server --jinja`
//! for the endpoints an OpenAI-compatible client (opencode / ai-sdk) uses.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `GET /props`,
//! `POST /v1/chat/completions` (stream + non-stream), `POST /tokenize`,
//! `POST /detokenize`, `POST /apply-template`, `POST /v1/completions` (raw prompt).

// Handlers return `Response` as the error type on purpose (early returns).
#![allow(clippy::result_large_err)]

pub mod auth;
mod completions;
pub mod config;
pub mod limits;
pub mod log;
pub mod metrics;
pub mod mock;
#[cfg(test)]
mod config_tests;

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use decodrs_api::{Engine, GenParams, GenStats, StopReason};
use decodrs_chat::{
    random_id, ChatDefaults, ChatFormatter, Delta, MessageParser, ParsedMessage, StopMatcher,
    Utf8Decoder,
};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

/// Server configuration (the parts that are not the engine).
#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Name reported by `/v1/models` and in responses.
    pub model_alias: String,
    /// Templating defaults (`--reasoning-effort`, `--reasoning`).
    pub chat: ChatDefaults,
    /// Log request bodies to stderr.
    pub log_requests: bool,
    /// Sampling defaults for fields a request leaves out (`--temp`, `--top-p`, ...).
    pub default_params: GenParams,
    /// Print llama-server style per-request timing lines to stderr.
    pub log_timings: bool,
    /// API keys; when non-empty every route but `/health` needs `Authorization: Bearer <key>`.
    pub api_keys: Vec<String>,
    /// Token cap and request timeout (`--max-tokens-cap`, `--request-timeout`).
    pub limits: limits::Limits,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_alias: "bonsai".into(),
            chat: ChatDefaults::with_reasoning_effort("medium"),
            log_requests: false,
            default_params: GenParams::default(),
            log_timings: false,
            api_keys: Vec::new(),
            limits: limits::Limits::default(),
        }
    }
}

pub struct AppState<E: Engine + ?Sized> {
    pub engine: Arc<E>,
    pub formatter: ChatFormatter,
    pub cfg: ServerConfig,
    pub metrics: Arc<metrics::Metrics>,
}

pub fn build_info() -> String {
    format!("decodrs-{}", env!("CARGO_PKG_VERSION"))
}

/// Build the axum router for `engine`.
pub fn router<E: Engine + ?Sized + 'static>(
    engine: Arc<E>,
    cfg: ServerConfig,
) -> Result<Router, String> {
    let template = engine
        .chat_template()
        .unwrap_or_else(|| decodrs_chat::DECODRS_CHAT_TEMPLATE.to_string());
    let formatter = ChatFormatter::new(
        &template,
        &engine.bos_token(),
        &engine.eos_token(),
        cfg.chat.clone(),
    )?;
    let keys = cfg.api_keys.clone();
    let metrics = Arc::new(metrics::Metrics::default());
    let state = Arc::new(AppState {
        engine,
        formatter,
        cfg,
        metrics: metrics.clone(),
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/models", get(models::<E>))
        .route("/v1/models", get(models::<E>))
        .route("/props", get(props::<E>))
        .route("/tokenize", post(tokenize::<E>))
        .route("/detokenize", post(detokenize::<E>))
        .route("/apply-template", post(apply_template::<E>))
        .route("/chat/completions", post(chat_completions::<E>))
        .route("/v1/chat/completions", post(chat_completions::<E>))
        .route("/completions", post(completions::completions::<E>))
        .route("/v1/completions", post(completions::completions::<E>))
        .route("/metrics", get(metrics_page::<E>))
        .with_state(state);
    Ok(metrics::count_layer(auth::protect(app, &keys), metrics))
}

// ---------------------------------------------------------------------------
// helpers

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn json_response(status: StatusCode, v: &Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        v.to_string(),
    )
        .into_response()
}

fn error_json(code: u16, message: &str, ty: &str) -> Value {
    json!({"error": {"code": code, "message": message, "type": ty}})
}

fn error_response(status: StatusCode, message: &str) -> Response {
    let ty = match status.as_u16() {
        400 => "invalid_request_error",
        404 => "not_found_error",
        501 => "not_supported_error",
        _ => "server_error",
    };
    json_response(status, &error_json(status.as_u16(), message, ty))
}

fn parse_body(body: &Bytes) -> Result<Value, Response> {
    serde_json::from_slice::<Value>(body)
        .map_err(|e| error_response(StatusCode::BAD_REQUEST, &format!("invalid JSON body: {e}")))
}

/// Run blocking engine work off the async runtime.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Response> {
    tokio::task::spawn_blocking(f).await.map_err(|e| {
        error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("worker failed: {e}"),
        )
    })
}

// ---------------------------------------------------------------------------
// simple endpoints

async fn health() -> Response {
    json_response(StatusCode::OK, &json!({"status": "ok"}))
}

async fn models<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>) -> Response {
    let alias = &st.cfg.model_alias;
    json_response(
        StatusCode::OK,
        &json!({
            "object": "list",
            "data": [{
                "id": alias,
                "aliases": [alias],
                "tags": [],
                "object": "model",
                "created": now_secs(),
                "owned_by": "decodrs",
                "meta": {"n_ctx": st.engine.n_ctx()},
            }],
        }),
    )
}

async fn metrics_page<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        st.metrics.render(&st.engine.metrics()),
    )
        .into_response()
}

async fn props<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>) -> Response {
    json_response(
        StatusCode::OK,
        &json!({
            "default_generation_settings": {"n_ctx": st.engine.n_ctx()},
            "total_slots": 1,
            "model_alias": st.cfg.model_alias,
            "chat_template": st.formatter.template().source(),
            "bos_token": st.formatter.bos_token,
            "eos_token": st.formatter.eos_token,
            "build_info": build_info(),
            "modalities": {"vision": false, "audio": false, "video": false},
        }),
    )
}

async fn tokenize<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let content = body
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let parse_special = body
        .get("parse_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let with_pieces = body
        .get("with_pieces")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let engine = st.engine.clone();
    let res = blocking(move || {
        let toks = engine.tokenize(&content, parse_special);
        if !with_pieces {
            return json!({"tokens": toks});
        }
        let items: Vec<Value> = toks
            .iter()
            .map(|&t| {
                let b = engine.token_bytes(t);
                let piece = match String::from_utf8(b.clone()) {
                    Ok(s) => json!(s),
                    Err(_) => json!(b),
                };
                json!({"id": t, "piece": piece})
            })
            .collect();
        json!({"tokens": items})
    })
    .await;
    match res {
        Ok(v) => json_response(StatusCode::OK, &v),
        Err(r) => r,
    }
}

async fn detokenize<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let toks: Vec<u32> = body
        .get("tokens")
        .and_then(|t| t.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|v| v as u32))
                .collect()
        })
        .unwrap_or_default();
    let engine = st.engine.clone();
    match blocking(move || {
        let mut bytes = Vec::new();
        for t in toks {
            bytes.extend(engine.token_bytes(t));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    })
    .await
    {
        Ok(s) => json_response(StatusCode::OK, &json!({"content": s})),
        Err(r) => r,
    }
}

async fn apply_template<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    match st.formatter.prepare(&body) {
        Ok(p) => json_response(StatusCode::OK, &json!({"prompt": p.prompt})),
        Err(e) => error_response(StatusCode::BAD_REQUEST, &e.0),
    }
}

// ---------------------------------------------------------------------------
// chat completions

/// Sampling / stopping options pulled from an OpenAI request.
#[derive(Clone, Debug)]
pub struct RequestOptions {
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub params: GenParams,
}

fn as_f32(v: Option<&Value>) -> Option<f32> {
    v.and_then(|x| x.as_f64()).map(|x| x as f32)
}

/// Parse the request's sampling / stopping options; missing fields take `defaults`.
pub fn request_options(body: &Value, defaults: &GenParams) -> Result<RequestOptions, String> {
    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut max_tokens = None;
    for key in ["max_completion_tokens", "max_tokens", "n_predict"] {
        if let Some(v) = body.get(key) {
            if let Some(n) = v.as_i64() {
                max_tokens = if n < 0 { None } else { Some(n as usize) };
                break;
            } else if !v.is_null() {
                return Err(format!("'{key}' must be an integer"));
            }
        }
    }
    let stop = match body.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|s| s.as_str().map(String::from))
            .collect(),
        Some(_) => return Err("'stop' must be a string or an array of strings".into()),
    };
    let mut params = defaults.clone();
    if let Some(t) = as_f32(body.get("temperature")) {
        params.temperature = t;
    }
    if let Some(p) = as_f32(body.get("top_p")) {
        params.top_p = p;
    }
    if let Some(k) = body.get("top_k").and_then(|v| v.as_i64()) {
        params.top_k = k.max(0) as usize;
    }
    if let Some(m) = as_f32(body.get("min_p")) {
        params.min_p = m;
    }
    if let Some(s) = body.get("seed").and_then(|v| v.as_i64()) {
        // llama.cpp: -1 (or 0xFFFFFFFF) = random.
        params.seed = if s < 0 || s == 0xFFFF_FFFF {
            None
        } else {
            Some(s as u64)
        };
    }
    if let Some(c) = body.get("cache_prompt").and_then(|v| v.as_bool()) {
        params.cache_prompt = c;
    }
    Ok(RequestOptions {
        stream,
        include_usage,
        max_tokens,
        stop,
        params,
    })
}

/// Events from the generation worker.
enum GenEvent {
    Deltas(Vec<Delta>),
    Done {
        stats: GenStats,
        finish_reason: &'static str,
        message: ParsedMessage,
    },
    Error(String),
}

static NEXT_TASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// llama-server's `print_timings` lines (the runbook's harness parses them).
pub fn timing_lines(task: u64, s: &GenStats) -> String {
    let per = |ms: f64, n: usize| if n > 0 { ms / n as f64 } else { 0.0 };
    let rate = |ms: f64, n: usize| {
        if ms > 0.0 {
            1e3 * n as f64 / ms
        } else {
            0.0
        }
    };
    let head = format!("slot print_timing: id  0 | task {task} | ");
    let mut out = format!(
        "{head}prompt eval time = {:10.2} ms / {:5} tokens ({:8.2} ms per token, {:8.2} tokens per second)\n\
         {head}       eval time = {:10.2} ms / {:5} tokens ({:8.2} ms per token, {:8.2} tokens per second)\n\
         {head}      total time = {:10.2} ms / {:5} tokens",
        s.prompt_ms,
        s.prompt_eval_tokens,
        per(s.prompt_ms, s.prompt_eval_tokens),
        rate(s.prompt_ms, s.prompt_eval_tokens),
        s.completion_ms,
        s.completion_tokens,
        per(s.completion_ms, s.completion_tokens),
        rate(s.completion_ms, s.completion_tokens),
        s.prompt_ms + s.completion_ms,
        s.prompt_eval_tokens + s.completion_tokens,
    );
    if s.draft_tokens > 0 {
        // llama-server's line: one drafted token per verification step, so
        // the mean accepted length is 1 + accepted / drafts
        let ratio = s.draft_accepted as f64 / s.draft_tokens as f64;
        out.push_str(&format!(
            "\n{head}draft acceptance = {:0.5} ({:5} accepted / {:5} generated), mean len = {:5.2}",
            ratio,
            s.draft_accepted,
            s.draft_tokens,
            1.0 + ratio
        ));
    }
    out
}

/// What the worker needs besides the engine call: the deadline and the metrics.
struct GenControl {
    deadline: Option<std::time::Instant>,
    guard: metrics::InFlight,
    metrics: Arc<metrics::Metrics>,
}

/// Blocking generation: tokens -> UTF-8 -> stop strings -> parser -> events.
fn run_generation<E: Engine + ?Sized>(
    engine: &E,
    prompt_tokens: &[u32],
    params: &GenParams,
    stop: Vec<String>,
    mut parser: Box<dyn MessageParser>,
    tx: &mpsc::UnboundedSender<GenEvent>,
    log_timings: bool,
    mut ctl: GenControl,
) {
    let task = NEXT_TASK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut dec = Utf8Decoder::new();
    let mut stopper = StopMatcher::new(stop);
    let mut hit_stop = false;
    let mut client_gone = false;
    let mut timed_out = false;
    let res = engine.generate(prompt_tokens, params, &mut |tok| {
        ctl.guard.first_token();
        // the engine's own cancellation path: returning false stops the sequence and frees its slot
        if ctl.deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            timed_out = true;
            return false;
        }
        let text = dec.push(&engine.token_bytes(tok));
        if text.is_empty() {
            return !tx.is_closed();
        }
        let (safe, stopped) = stopper.push(&text);
        let deltas = parser.push(&safe);
        if !deltas.is_empty() && tx.send(GenEvent::Deltas(deltas)).is_err() {
            client_gone = true;
            return false;
        }
        if tx.is_closed() {
            client_gone = true;
            return false;
        }
        if stopped {
            hit_stop = true;
            return false;
        }
        true
    });
    if let Ok((stats, reason)) = &res {
        ctl.metrics.add_stats(stats);
        if log_timings {
            log_info!("{}", timing_lines(task, stats));
        }
        log_debug!("srv  task {task}: {} prompt tokens ({} evaluated), {} generated, {reason:?}{}", stats.prompt_tokens, stats.prompt_eval_tokens, stats.completion_tokens, if timed_out { ", request timeout" } else { "" });
    }
    if timed_out {
        ctl.metrics.add_timeout();
        log_info!("srv  task {task}: request timeout, generation stopped");
    }
    if client_gone {
        return;
    }
    let (stats, reason) = match res {
        Ok(r) => r,
        Err(e) => {
            log_always!("srv  task {task}: generation failed: {e}");
            let _ = tx.send(GenEvent::Error(e));
            return;
        }
    };
    // Flush held-back text.
    let mut deltas = Vec::new();
    if !hit_stop {
        let tail = dec.finish();
        let (safe, stopped) = stopper.push(&tail);
        deltas.extend(parser.push(&safe));
        if stopped {
            hit_stop = true;
        } else {
            deltas.extend(parser.push(&stopper.finish()));
        }
    }
    deltas.extend(parser.finish());
    if !deltas.is_empty() {
        let _ = tx.send(GenEvent::Deltas(deltas));
    }
    let message = parser.into_message();
    let finish_reason = match reason {
        // a timeout ends the answer like a length limit: the text so far is valid
        _ if timed_out => "length",
        StopReason::Length if !hit_stop => "length",
        _ => {
            if message.tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            }
        }
    };
    let _ = tx.send(GenEvent::Done {
        stats,
        finish_reason,
        message,
    });
}

fn usage_json(stats: &GenStats) -> Value {
    let cached = stats.prompt_tokens.saturating_sub(stats.prompt_eval_tokens);
    json!({
        "completion_tokens": stats.completion_tokens,
        "prompt_tokens": stats.prompt_tokens,
        "total_tokens": stats.completion_tokens + stats.prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
    })
}

fn timings_json(stats: &GenStats) -> Value {
    let per = |ms: f64, n: usize| if n > 0 { ms / n as f64 } else { 0.0 };
    let rate = |ms: f64, n: usize| {
        if ms > 0.0 {
            1000.0 * n as f64 / ms
        } else {
            0.0
        }
    };
    let mut t = json!({
        "cache_n": stats.prompt_tokens.saturating_sub(stats.prompt_eval_tokens),
        "prompt_n": stats.prompt_eval_tokens,
        "prompt_ms": stats.prompt_ms,
        "prompt_per_token_ms": per(stats.prompt_ms, stats.prompt_eval_tokens),
        "prompt_per_second": rate(stats.prompt_ms, stats.prompt_eval_tokens),
        "predicted_n": stats.completion_tokens,
        "predicted_ms": stats.completion_ms,
        "predicted_per_token_ms": per(stats.completion_ms, stats.completion_tokens),
        "predicted_per_second": rate(stats.completion_ms, stats.completion_tokens),
    });
    if stats.draft_tokens > 0 {
        t["draft_n"] = json!(stats.draft_tokens);
        t["draft_n_accepted"] = json!(stats.draft_accepted);
    }
    t
}

fn message_json(m: &ParsedMessage) -> Value {
    let mut o = Map::new();
    o.insert("role".into(), json!("assistant"));
    o.insert("content".into(), json!(m.content));
    if !m.reasoning_content.is_empty() {
        o.insert("reasoning_content".into(), json!(m.reasoning_content));
    }
    if !m.tool_calls.is_empty() {
        let tcs: Vec<Value> = m
            .tool_calls
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {"name": t.name, "arguments": t.arguments},
                    "id": t.id,
                })
            })
            .collect();
        o.insert("tool_calls".into(), Value::Array(tcs));
    }
    Value::Object(o)
}

/// OpenAI streaming `delta` objects for parser deltas (a tool-call header and
/// its first argument fragment are merged like llama.cpp does).
fn deltas_to_json(deltas: &[Delta]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut i = 0;
    while i < deltas.len() {
        match &deltas[i] {
            Delta::Reasoning(s) => out.push(json!({"reasoning_content": s})),
            Delta::Content(s) => out.push(json!({"content": s})),
            Delta::ToolCallBegin { index, id, name } => {
                let mut args = String::new();
                if let Some(Delta::ToolCallArgs { index: j, text }) = deltas.get(i + 1) {
                    if j == index {
                        args = text.clone();
                        i += 1;
                    }
                }
                out.push(json!({"tool_calls": [{
                    "index": index, "id": id, "type": "function",
                    "function": {"name": name, "arguments": args},
                }]}));
            }
            Delta::ToolCallArgs { index, text } => {
                out.push(json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]}))
            }
        }
        i += 1;
    }
    out
}

struct ChunkMeta {
    id: String,
    model: String,
    created: u64,
}

impl ChunkMeta {
    fn chunk(&self, choices: Value) -> Value {
        json!({
            "choices": choices,
            "created": self.created,
            "id": self.id,
            "model": self.model,
            "system_fingerprint": build_info(),
            "object": "chat.completion.chunk",
        })
    }

    fn delta_chunk(&self, delta: Value) -> Value {
        self.chunk(json!([{"finish_reason": null, "index": 0, "delta": delta}]))
    }
}

fn sse(v: &Value) -> String {
    format!("data: {v}\n\n")
}

async fn chat_completions<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let arrived = std::time::Instant::now();
    if st.cfg.log_requests {
        log_always!(
            "[decodrs-server] POST /v1/chat/completions {}",
            String::from_utf8_lossy(&body)
        );
    }
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let opts = match request_options(&body, &st.cfg.default_params) {
        Ok(o) => o,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e),
    };
    let prepared = match st.formatter.prepare(&body) {
        Ok(p) => p,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e.0),
    };
    if st.cfg.log_requests {
        log_always!("[decodrs-server] prompt:\n{}", prepared.prompt);
    }

    let engine = st.engine.clone();
    let prompt = prepared.prompt.clone();
    let tokens = match blocking(move || engine.tokenize(&prompt, true)).await {
        Ok(t) => t,
        Err(r) => return r,
    };
    let n_ctx = st.engine.n_ctx();
    if tokens.len() >= n_ctx {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({"error": {
                "code": 400,
                "message": format!("request ({} tokens) exceeds the available context size ({} tokens), try increasing it", tokens.len(), n_ctx),
                "type": "exceed_context_size_error",
                "n_prompt_tokens": tokens.len(),
                "n_ctx": n_ctx,
            }}),
        );
    }
    let mut params = opts.params.clone();
    let room = n_ctx - tokens.len();
    params.max_tokens = st.cfg.limits.max_tokens(opts.max_tokens, room);

    let (tx, mut rx) = mpsc::unbounded_channel::<GenEvent>();
    let engine = st.engine.clone();
    let parser = prepared.new_parser();
    let stop = opts.stop.clone();
    let log_timings = st.cfg.log_timings;
    let ctl = GenControl {
        deadline: st.cfg.limits.deadline(arrived),
        guard: st.metrics.begin(),
        metrics: st.metrics.clone(),
    };
    tokio::task::spawn_blocking(move || {
        run_generation(&*engine, &tokens, &params, stop, parser, &tx, log_timings, ctl);
    });

    let meta = ChunkMeta {
        id: format!("chatcmpl-{}", random_id()),
        // Like llama-server: report the served model, whatever the client asked for.
        model: st.cfg.model_alias.clone(),
        created: now_secs(),
    };

    if !opts.stream {
        // Non-streaming: wait for the end (dropping `rx` on client disconnect cancels).
        loop {
            match rx.recv().await {
                Some(GenEvent::Deltas(_)) => continue,
                Some(GenEvent::Done {
                    stats,
                    finish_reason,
                    message,
                }) => {
                    let v = json!({
                        "choices": [{"finish_reason": finish_reason, "index": 0, "message": message_json(&message)}],
                        "created": meta.created,
                        "model": meta.model,
                        "system_fingerprint": build_info(),
                        "object": "chat.completion",
                        "usage": usage_json(&stats),
                        "id": meta.id,
                        "timings": timings_json(&stats),
                    });
                    return json_response(StatusCode::OK, &v);
                }
                Some(GenEvent::Error(e)) => {
                    return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e)
                }
                None => {
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "generation ended unexpectedly",
                    )
                }
            }
        }
    }

    let include_usage = opts.include_usage;
    let first = sse(&meta.delta_chunk(json!({"role": "assistant", "content": null})));
    let meta = Arc::new(meta);
    let events = futures_util::stream::unfold(Some(rx), move |rx| {
        let meta = meta.clone();
        async move {
            let mut rx = rx?;
            let ev = rx.recv().await;
            let (text, keep) = match ev {
                Some(GenEvent::Deltas(d)) => {
                    let s: String = deltas_to_json(&d)
                        .iter()
                        .map(|x| sse(&meta.delta_chunk(x.clone())))
                        .collect();
                    (s, true)
                }
                Some(GenEvent::Done {
                    stats,
                    finish_reason,
                    ..
                }) => {
                    let mut fin = meta
                        .chunk(json!([{"finish_reason": finish_reason, "index": 0, "delta": {}}]));
                    let mut s;
                    if include_usage {
                        s = sse(&fin);
                        let mut u = meta.chunk(json!([]));
                        u["usage"] = usage_json(&stats);
                        u["timings"] = timings_json(&stats);
                        s.push_str(&sse(&u));
                    } else {
                        fin["timings"] = timings_json(&stats);
                        s = sse(&fin);
                    }
                    s.push_str("data: [DONE]\n\n");
                    (s, false)
                }
                Some(GenEvent::Error(e)) => {
                    let mut s = sse(&error_json(500, &e, "server_error"));
                    s.push_str("data: [DONE]\n\n");
                    (s, false)
                }
                None => return None,
            };
            Some((
                Ok::<Bytes, Infallible>(Bytes::from(text)),
                if keep { Some(rx) } else { None },
            ))
        }
    });
    let stream = futures_util::stream::iter([Ok::<Bytes, Infallible>(Bytes::from(first))])
        .chain(futures_util::StreamExt::boxed(events));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

use futures_util::StreamExt as _;
