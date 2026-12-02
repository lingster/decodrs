//! OpenAI-compatible HTTP server over the [`bonsai_api::Engine`] trait,
//! mirroring the observable behaviour of llama.cpp's `llama-server --jinja`
//! for the endpoints an OpenAI-compatible client (opencode / ai-sdk) uses.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `GET /props`,
//! `POST /v1/chat/completions` (stream + non-stream), `POST /completion`
//! (llama.cpp native; also `/completions`), `POST /v1/completions`,
//! `POST /tokenize`, `POST /detokenize`, `POST /apply-template`.
//!
//! Like llama-server, prompts are tokenized with `add_special = true` (BOS
//! prepended when the vocab adds one: Gemma 4 yes, Ternary-Bonsai-2 no) and
//! `parse_special = true`, and a generated control token is rendered as text
//! only if it is one of the chat format's preserved tokens (see [`TokenRender`]).

// Handlers return `Response` as the error type on purpose (early returns).
#![allow(clippy::result_large_err)]

pub mod mock;

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bonsai_api::{Engine, GenParams, GenStats, StopReason};
use bonsai_chat::{
    random_id, ChatDefaults, ChatFormatter, Delta, OutputParser, ParsedMessage, StopMatcher,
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
    /// GGUF path, reported by `/props` (`model_path`).
    pub model_path: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_alias: "bonsai".into(),
            chat: ChatDefaults::with_reasoning_effort("medium"),
            log_requests: false,
            default_params: GenParams::default(),
            log_timings: false,
            model_path: String::new(),
        }
    }
}

pub struct AppState<E: Engine + ?Sized> {
    pub engine: Arc<E>,
    pub formatter: ChatFormatter,
    pub cfg: ServerConfig,
    /// How chat completions render generated tokens.
    pub chat_render: TokenRender,
}

/// How generated tokens become text (llama-server's `accept_special_token`:
/// `token_to_piece(tok, special)` with `special` true only for the request's
/// `preserved_tokens`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenRender {
    /// Every token as its text, control tokens included (the
    /// Ternary-Bonsai-2 chat path, whose format specifies no preserved tokens).
    All,
    /// Control tokens render as nothing unless their text is listed
    /// (Gemma 4 chat: `<|turn>`, ...; `/completion`: none).
    Preserved(Vec<Vec<u8>>),
}

impl TokenRender {
    /// For a chat format's `preserved_tokens()` (empty = not specified = [`All`](Self::All)).
    pub fn for_chat(preserved: &[&str]) -> Self {
        if preserved.is_empty() {
            Self::All
        } else {
            Self::Preserved(preserved.iter().map(|t| t.as_bytes().to_vec()).collect())
        }
    }

    /// The bytes of `token`.
    pub fn render<E: Engine + ?Sized>(&self, engine: &E, token: u32) -> Vec<u8> {
        let full = engine.token_bytes(token);
        match self {
            Self::All => full,
            Self::Preserved(keep) if keep.contains(&full) => full,
            Self::Preserved(_) => engine.token_piece(token, false),
        }
    }
}

/// llama.cpp `common_tokenize(text, add_special, parse_special)`: the BOS is
/// prepended (even if the text already starts with one, as llama.cpp does)
/// when `add_special` is set and the vocab adds one.
pub fn tokenize_text<E: Engine + ?Sized>(
    engine: &E,
    text: &str,
    add_special: bool,
    parse_special: bool,
) -> Vec<u32> {
    let mut out = Vec::new();
    if add_special {
        out.extend(engine.add_bos_id());
    }
    out.extend(engine.tokenize(text, parse_special));
    out
}

/// llama.cpp `tokenize_mixed`: a string, or an array of strings and token
/// ids; only a leading string gets the BOS.
pub fn tokenize_mixed<E: Engine + ?Sized>(
    engine: &E,
    v: &Value,
    add_special: bool,
    parse_special: bool,
) -> Result<Vec<u32>, String> {
    match v {
        Value::String(s) => Ok(tokenize_text(engine, s, add_special, parse_special)),
        Value::Array(items) => {
            let mut out = Vec::new();
            for (i, p) in items.iter().enumerate() {
                match p {
                    Value::String(s) => out.extend(tokenize_text(
                        engine,
                        s,
                        add_special && i == 0,
                        parse_special,
                    )),
                    _ => match p.as_u64().and_then(|x| u32::try_from(x).ok()) {
                        Some(t) => out.push(t),
                        None => return Err(format!("invalid token in prompt: {p}")),
                    },
                }
            }
            Ok(out)
        }
        _ => Err("\"prompt\" must be a string or an array of strings and token ids".into()),
    }
}

pub fn build_info() -> String {
    format!("bonsai-rs-{}", env!("CARGO_PKG_VERSION"))
}

/// Build the axum router for `engine`.
pub fn router<E: Engine + ?Sized + 'static>(
    engine: Arc<E>,
    cfg: ServerConfig,
) -> Result<Router, String> {
    let template = engine
        .chat_template()
        .unwrap_or_else(|| bonsai_chat::BONSAI_CHAT_TEMPLATE.to_string());
    let formatter = ChatFormatter::new(
        &template,
        &engine.bos_token(),
        &engine.eos_token(),
        cfg.chat.clone(),
    )?;
    let chat_render = TokenRender::for_chat(formatter.format().preserved_tokens());
    let state = Arc::new(AppState {
        engine,
        formatter,
        cfg,
        chat_render,
    });
    Ok(Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/models", get(models::<E>))
        .route("/v1/models", get(models::<E>))
        .route("/props", get(props::<E>))
        .route("/tokenize", post(tokenize::<E>))
        .route("/detokenize", post(detokenize::<E>))
        .route("/apply-template", post(apply_template::<E>))
        .route("/chat/completions", post(chat_completions::<E>))
        .route("/completion", post(completion::<E>))
        .route("/completions", post(completion::<E>))
        .route("/v1/completions", post(completion_oai::<E>))
        .route("/v1/chat/completions", post(chat_completions::<E>))
        .with_state(state))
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
                "owned_by": "bonsai-rs",
                "meta": {"n_ctx": st.engine.n_ctx()},
            }],
        }),
    )
}

async fn props<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>) -> Response {
    json_response(
        StatusCode::OK,
        &json!({
            "default_generation_settings": {"n_ctx": st.engine.n_ctx()},
            "total_slots": 1,
            "model_alias": st.cfg.model_alias,
            "model_path": st.cfg.model_path,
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
    let content = body.get("content").cloned().unwrap_or(json!(""));
    let add_special = body
        .get("add_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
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
        let toks = match tokenize_mixed(&*engine, &content, add_special, parse_special) {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        if !with_pieces {
            return Ok(json!({"tokens": toks}));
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
        Ok(json!({"tokens": items}))
    })
    .await;
    match res {
        Ok(Ok(v)) => json_response(StatusCode::OK, &v),
        Ok(Err(e)) => error_response(StatusCode::BAD_REQUEST, &e),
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
    /// New output. `tokens`: the generated ids since the previous event,
    /// `n_gen`: generated so far.
    Deltas {
        deltas: Vec<Delta>,
        tokens: Vec<u32>,
        n_gen: usize,
    },
    Done(Box<GenDone>),
    Error(String),
}

struct GenDone {
    stats: GenStats,
    finish_reason: &'static str,
    /// llama.cpp `stop_type`: `eos`, `limit` or `word`.
    stop_type: &'static str,
    stopping_word: String,
    message: ParsedMessage,
    /// Every generated id (EOG excluded).
    tokens: Vec<u32>,
}

/// What the generated text goes through.
pub enum OutputMode {
    /// Chat: reasoning / content / tool calls.
    Chat(Box<OutputParser>),
    /// Plain text (`/completion`): everything is content.
    Raw,
}

impl OutputMode {
    fn push(&mut self, text: &str, all: &mut String) -> Vec<Delta> {
        match self {
            Self::Chat(p) => p.push(text),
            Self::Raw => {
                if text.is_empty() {
                    return vec![];
                }
                all.push_str(text);
                vec![Delta::Content(text.to_string())]
            }
        }
    }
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

/// Blocking generation: tokens -> text (`render`) -> UTF-8 -> stop strings
/// -> parser -> events.
#[allow(clippy::too_many_arguments)]
fn run_generation<E: Engine + ?Sized>(
    engine: &E,
    prompt_tokens: &[u32],
    params: &GenParams,
    stop: Vec<String>,
    mut out: OutputMode,
    render: &TokenRender,
    tx: &mpsc::UnboundedSender<GenEvent>,
    log_timings: bool,
) {
    let task = NEXT_TASK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut dec = Utf8Decoder::new();
    let stops = stop.clone();
    let mut stopper = StopMatcher::new(stop);
    let mut hit_stop = false;
    let mut client_gone = false;
    let raw = matches!(out, OutputMode::Raw);
    // raw mode: the content so far / all decoded text (to name the stop word)
    let mut content = String::new();
    let mut decoded = String::new();
    let mut generated: Vec<u32> = Vec::new();
    let mut pending: Vec<u32> = Vec::new();
    let res = engine.generate(prompt_tokens, params, &mut |tok| {
        generated.push(tok);
        pending.push(tok);
        let text = dec.push(&render.render(engine, tok));
        if text.is_empty() {
            return !tx.is_closed();
        }
        if !stops.is_empty() {
            decoded.push_str(&text);
        }
        let (safe, stopped) = stopper.push(&text);
        let deltas = out.push(&safe, &mut content);
        if !deltas.is_empty() || (raw && stopped) {
            let ev = GenEvent::Deltas {
                deltas,
                tokens: std::mem::take(&mut pending),
                n_gen: generated.len(),
            };
            if tx.send(ev).is_err() {
                client_gone = true;
                return false;
            }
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
    if log_timings {
        if let Ok((stats, _)) = &res {
            eprintln!("{}", timing_lines(task, stats));
        }
    }
    if client_gone {
        return;
    }
    let (stats, reason) = match res {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(GenEvent::Error(e));
            return;
        }
    };
    // Flush held-back text.
    let mut deltas = Vec::new();
    if !hit_stop {
        let tail = dec.finish();
        decoded.push_str(&tail);
        let (safe, stopped) = stopper.push(&tail);
        deltas.extend(out.push(&safe, &mut content));
        if stopped {
            hit_stop = true;
        } else {
            let rest = stopper.finish();
            deltas.extend(out.push(&rest, &mut content));
        }
    }
    let message = match out {
        OutputMode::Chat(mut p) => {
            deltas.extend(p.finish());
            p.into_message()
        }
        OutputMode::Raw => ParsedMessage {
            content,
            ..ParsedMessage::default()
        },
    };
    if !deltas.is_empty() {
        let _ = tx.send(GenEvent::Deltas {
            deltas,
            tokens: std::mem::take(&mut pending),
            n_gen: generated.len(),
        });
    }
    let finish_reason = match reason {
        StopReason::Length if !hit_stop => "length",
        _ => {
            if message.tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            }
        }
    };
    let stop_type = if hit_stop {
        "word"
    } else if reason == StopReason::Length {
        "limit"
    } else {
        "eos"
    };
    // the stop string that matched first
    let stopping_word = if hit_stop {
        stops
            .iter()
            .filter_map(|w| decoded.find(w.as_str()).map(|p| (p, w)))
            .min_by_key(|&(p, w)| (p, std::cmp::Reverse(w.len())))
            .map(|(_, w)| w.clone())
            .unwrap_or_default()
    } else {
        String::new()
    };
    let _ = tx.send(GenEvent::Done(Box::new(GenDone {
        stats,
        finish_reason,
        stop_type,
        stopping_word,
        message,
        tokens: generated,
    })));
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
    if st.cfg.log_requests {
        eprintln!(
            "[bonsai-server] POST /v1/chat/completions {}",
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
        eprintln!("[bonsai-server] prompt:\n{}", prepared.prompt);
    }

    let engine = st.engine.clone();
    let prompt = prepared.prompt.clone();
    let tokens = match blocking(move || tokenize_text(&*engine, &prompt, true, true)).await {
        Ok(t) => t,
        Err(r) => return r,
    };
    let params = match fit_context(st.engine.n_ctx(), tokens.len(), &opts) {
        Ok(p) => p,
        Err(r) => return r,
    };

    let parser = OutputParser::new(prepared.parser.clone());
    let mut rx = spawn_generation(&st, tokens, params, opts.stop.clone(), OutputMode::Chat(Box::new(parser)), st.chat_render.clone());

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
                Some(GenEvent::Deltas { .. }) => continue,
                Some(GenEvent::Done(d)) => {
                    let GenDone {
                        stats,
                        finish_reason,
                        message,
                        ..
                    } = *d;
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
                Some(GenEvent::Deltas { deltas: d, .. }) => {
                    let s: String = deltas_to_json(&d)
                        .iter()
                        .map(|x| sse(&meta.delta_chunk(x.clone())))
                        .collect();
                    (s, true)
                }
                Some(GenEvent::Done(d)) => {
                    let GenDone {
                        stats,
                        finish_reason,
                        ..
                    } = *d;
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

/// Generation parameters for a prompt of `n_prompt` tokens, or llama-server's
/// `exceed_context_size_error`.
fn fit_context(n_ctx: usize, n_prompt: usize, opts: &RequestOptions) -> Result<GenParams, Response> {
    if n_prompt >= n_ctx {
        return Err(json_response(
            StatusCode::BAD_REQUEST,
            &json!({"error": {
                "code": 400,
                "message": format!("request ({n_prompt} tokens) exceeds the available context size ({n_ctx} tokens), try increasing it"),
                "type": "exceed_context_size_error",
                "n_prompt_tokens": n_prompt,
                "n_ctx": n_ctx,
            }}),
        ));
    }
    let mut params = opts.params.clone();
    let room = n_ctx - n_prompt;
    params.max_tokens = opts.max_tokens.unwrap_or(room).min(room);
    Ok(params)
}

/// Start [`run_generation`] on a blocking thread.
fn spawn_generation<E: Engine + ?Sized + 'static>(
    st: &AppState<E>,
    tokens: Vec<u32>,
    params: GenParams,
    stop: Vec<String>,
    out: OutputMode,
    render: TokenRender,
) -> mpsc::UnboundedReceiver<GenEvent> {
    let (tx, rx) = mpsc::unbounded_channel::<GenEvent>();
    let engine = st.engine.clone();
    let log_timings = st.cfg.log_timings;
    tokio::task::spawn_blocking(move || {
        run_generation(&*engine, &tokens, &params, stop, out, &render, &tx, log_timings);
    });
    rx
}

// ---------------------------------------------------------------------------
// text completions

/// The prompt of a `/completion` or `/v1/completions` body, tokenized like
/// llama-server (`tokenize_input_prompts(.., add_special = true, parse_special = true)`):
/// a string, an array of token ids (used as is, no BOS) or a mixed array.
fn completion_prompt<E: Engine + ?Sized>(engine: &E, body: &Value) -> Result<Vec<u32>, String> {
    let mut p = body.get("prompt").ok_or("\"prompt\" is required")?;
    if let Some(inner) = p.get("prompt_string") {
        p = inner;
    }
    // an array of prompts (strings or token arrays): only one is supported
    if let Value::Array(a) = p {
        if a.len() > 1 && a.iter().all(|x| x.is_string() || x.is_array()) {
            return Err("multiple prompts in one request are not supported".into());
        }
        if a.len() == 1 && (a[0].is_string() || a[0].is_array()) {
            p = &a[0];
        }
    }
    let toks = tokenize_mixed(engine, p, true, true)?;
    if toks.is_empty() {
        return Err("\"prompt\" must not be empty".into());
    }
    Ok(toks)
}

fn token_text<E: Engine + ?Sized>(engine: &E, toks: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &t in toks {
        bytes.extend(engine.token_bytes(t));
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Final fields of a native `/completion` response.
fn completion_final<E: Engine + ?Sized>(
    st: &AppState<E>,
    prompt: &[u32],
    d: &GenDone,
    return_tokens: bool,
) -> Value {
    let content = &d.message.content;
    let n_gen = d.stats.completion_tokens;
    // the last generated token is evaluated unless the generation was cut
    // after it (limit / stop word); an EOG token is never evaluated
    let cached = prompt.len() + n_gen - usize::from(d.stop_type != "eos" && n_gen > 0);
    json!({
        "index": 0,
        "content": content,
        "tokens": if return_tokens { json!(d.tokens) } else { json!([]) },
        "id_slot": 0,
        "stop": true,
        "model": st.cfg.model_alias,
        "tokens_predicted": n_gen,
        "tokens_evaluated": prompt.len(),
        "prompt": token_text(&*st.engine, prompt),
        "has_new_line": content.contains('\n'),
        "truncated": false,
        "stop_type": d.stop_type,
        "stopping_word": d.stopping_word,
        "tokens_cached": cached,
        "timings": timings_json(&d.stats),
    })
}

/// `POST /completion` (and `/completions`): llama-server's native endpoint.
/// Generated control tokens render as nothing (no preserved tokens), as in
/// the reference. Not supported: `n_probs`, multiple prompts, multimodal data.
async fn completion<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    run_completion(st, body, false).await
}

/// `POST /v1/completions`: the OpenAI-shaped variant.
async fn completion_oai<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    run_completion(st, body, true).await
}

async fn run_completion<E: Engine + ?Sized + 'static>(
    st: Arc<AppState<E>>,
    body: Bytes,
    oai: bool,
) -> Response {
    if st.cfg.log_requests {
        eprintln!(
            "[bonsai-server] POST completion {}",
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
    let return_tokens = body
        .get("return_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let engine = st.engine.clone();
    let b2 = body.clone();
    let prompt = match blocking(move || completion_prompt(&*engine, &b2)).await {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => return error_response(StatusCode::BAD_REQUEST, &e),
        Err(r) => return r,
    };
    let params = match fit_context(st.engine.n_ctx(), prompt.len(), &opts) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let mut rx = spawn_generation(
        &st,
        prompt.clone(),
        params,
        opts.stop.clone(),
        OutputMode::Raw,
        TokenRender::Preserved(Vec::new()),
    );
    let id = format!("cmpl-{}", random_id());
    let created = now_secs();
    let model = st.cfg.model_alias.clone();
    let oai_obj = move |choices: Value| {
        json!({
            "choices": choices,
            "created": created,
            "model": model,
            "system_fingerprint": build_info(),
            "object": "text_completion",
            "id": id,
        })
    };

    if !opts.stream {
        loop {
            match rx.recv().await {
                Some(GenEvent::Deltas { .. }) => continue,
                Some(GenEvent::Done(d)) => {
                    let v = if oai {
                        let mut v = oai_obj(json!([{
                            "text": d.message.content, "index": 0, "logprobs": null,
                            "finish_reason": d.finish_reason,
                        }]));
                        v["usage"] = usage_json(&d.stats);
                        v["timings"] = timings_json(&d.stats);
                        v
                    } else {
                        completion_final(&st, &prompt, &d, return_tokens)
                    };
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
    let n_prompt = prompt.len();
    let events = futures_util::stream::unfold(Some(rx), move |rx| {
        let st = st.clone();
        let prompt = prompt.clone();
        let oai_obj = oai_obj.clone();
        async move {
            let mut rx = rx?;
            let (text, keep) = match rx.recv().await {
                Some(GenEvent::Deltas {
                    deltas,
                    tokens,
                    n_gen,
                }) => {
                    let text: String = deltas
                        .iter()
                        .filter_map(|d| match d {
                            Delta::Content(s) => Some(s.as_str()),
                            _ => None,
                        })
                        .collect();
                    let v = if oai {
                        oai_obj(json!([{"text": text, "index": 0, "logprobs": null, "finish_reason": null}]))
                    } else {
                        json!({
                            "index": 0, "content": text, "tokens": tokens, "stop": false,
                            "id_slot": -1, "tokens_predicted": n_gen, "tokens_evaluated": n_prompt,
                        })
                    };
                    (sse(&v), true)
                }
                Some(GenEvent::Done(d)) => {
                    let s = if oai {
                        let mut fin = oai_obj(json!([{
                            "text": "", "index": 0, "logprobs": null,
                            "finish_reason": d.finish_reason,
                        }]));
                        fin["timings"] = timings_json(&d.stats);
                        let mut s = sse(&fin);
                        if include_usage {
                            let mut u = oai_obj(json!([]));
                            u["usage"] = usage_json(&d.stats);
                            s.push_str(&sse(&u));
                        }
                        s.push_str("data: [DONE]\n\n");
                        s
                    } else {
                        let mut v = completion_final(&st, &prompt, &d, false);
                        v["content"] = json!("");
                        v["id_slot"] = json!(0);
                        sse(&v)
                    };
                    (s, false)
                }
                Some(GenEvent::Error(e)) => {
                    let mut s = sse(&error_json(500, &e, "server_error"));
                    if oai {
                        s.push_str("data: [DONE]\n\n");
                    }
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
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(events))
        .unwrap()
}

use futures_util::StreamExt as _;
