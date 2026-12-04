//! `--max-tokens-cap`, `--request-timeout` and `/metrics` with `MockEngine`.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use decodrs_api::StopReason;
use decodrs_server::limits::Limits;
use decodrs_server::mock::{MockEngine, Script};
use decodrs_server::{router, ServerConfig};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const LONG: usize = 400;

fn engine(delay_ms: u64) -> Arc<MockEngine> {
    let mut m = MockEngine::new(Script::Fixed("x".repeat(LONG)));
    m.token_delay = Duration::from_millis(delay_ms);
    Arc::new(m)
}

fn app(e: &Arc<MockEngine>, limits: Limits, keys: &[&str]) -> Router {
    let cfg = ServerConfig { limits, api_keys: keys.iter().map(|k| k.to_string()).collect(), ..ServerConfig::default() };
    router(e.clone(), cfg).unwrap()
}

async fn send(app: &Router, method: &str, path: &str, body: Value, auth: Option<&str>) -> (StatusCode, String) {
    let mut b = Request::builder().method(method).uri(path).header("content-type", "application/json");
    if let Some(a) = auth {
        b = b.header("authorization", a);
    }
    let body = if method == "POST" { Body::from(body.to_string()) } else { Body::empty() };
    let res = app.clone().oneshot(b.body(body).unwrap()).await.unwrap();
    let st = res.status();
    (st, String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap())
}

fn chat(extra: Value) -> Value {
    let mut b = json!({"messages": [{"role": "user", "content": "go"}]});
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

async fn completion(app: &Router, extra: Value) -> Value {
    let (s, t) = send(app, "POST", "/v1/chat/completions", chat(extra), None).await;
    assert_eq!(s, StatusCode::OK, "{t}");
    serde_json::from_str(&t).unwrap()
}

#[tokio::test]
async fn token_cap_clamps_and_defaults() {
    let e = engine(0);
    let a = app(&e, Limits { max_tokens_cap: Some(10), request_timeout: None }, &[]);
    for (extra, want) in [(json!({}), 10), (json!({"max_tokens": 1000}), 10), (json!({"max_tokens": 4}), 4)] {
        let v = completion(&a, extra.clone()).await;
        assert_eq!(v["usage"]["completion_tokens"], want, "{extra}");
    }
    assert_eq!(completion(&a, json!({})).await["choices"][0]["finish_reason"], "length");
    // no cap: today's behaviour, the whole script
    let a = app(&e, Limits::default(), &[]);
    assert_eq!(completion(&a, json!({"max_tokens": 1000})).await["usage"]["completion_tokens"], LONG);
}

#[tokio::test]
async fn timeout_cancels_generation_and_frees_the_slot() {
    let e = engine(10); // the full script would take 4 s
    let a = app(&e, Limits { max_tokens_cap: None, request_timeout: Some(Duration::from_millis(200)) }, &[]);
    let t = Instant::now();
    let v = completion(&a, json!({})).await;
    assert!(t.elapsed() < Duration::from_secs(2), "took {:?}", t.elapsed());
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    let n = v["usage"]["completion_tokens"].as_u64().unwrap();
    assert!(n > 0 && n < LONG as u64, "{n}");
    // the engine was stopped through its cancel path, and is not still generating
    assert_eq!(e.record.stop_reasons.lock().unwrap().last(), Some(&StopReason::Cancelled));
    let produced = e.record.generated_tokens.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(e.record.generated_tokens.load(Ordering::SeqCst), produced);
    // the next request is served at once
    let t = Instant::now();
    let v = completion(&a, json!({"max_tokens": 3})).await;
    assert_eq!(v["usage"]["completion_tokens"], 3);
    assert!(t.elapsed() < Duration::from_secs(1));
}

#[tokio::test]
async fn streamed_timeout_ends_with_a_final_chunk() {
    let e = engine(10);
    let a = app(&e, Limits { max_tokens_cap: None, request_timeout: Some(Duration::from_millis(200)) }, &[]);
    let (s, body) = send(&a, "POST", "/v1/chat/completions", chat(json!({"stream": true})), None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(body.ends_with("data: [DONE]\n\n"), "{body:?}");
    let chunks: Vec<Value> = body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| serde_json::from_str(d).unwrap()).collect();
    let reasons: Vec<&Value> = chunks.iter().map(|c| &c["choices"][0]["finish_reason"]).filter(|r| !r.is_null()).collect();
    assert_eq!(reasons, [&json!("length")]);
}

fn metric(text: &str, series: &str) -> f64 {
    text.lines().find_map(|l| l.strip_prefix(series).and_then(|r| r.strip_prefix(' '))).unwrap_or_else(|| panic!("no {series} in\n{text}")).parse().unwrap()
}

#[tokio::test]
async fn metrics_counters_move() {
    let e = engine(0);
    let a = app(&e, Limits { max_tokens_cap: None, request_timeout: Some(Duration::from_secs(60)) }, &[]);
    let (s, t0) = send(&a, "GET", "/metrics", json!(null), None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(t0.contains("# TYPE decodrs_requests_total counter") && metric(&t0, "decodrs_requests_in_flight") == 0.0);
    completion(&a, json!({"max_tokens": 7})).await;
    completion(&a, json!({"max_tokens": 7})).await; // same prompt: cached the second time
    send(&a, "GET", "/v1/models", json!(null), None).await;
    send(&a, "POST", "/v1/chat/completions", json!("not an object"), None).await;
    send(&a, "GET", "/nope", json!(null), None).await;
    tokio::time::sleep(Duration::from_millis(100)).await; // workers finish after the last event
    let (_, t) = send(&a, "GET", "/metrics", json!(null), None).await;
    assert_eq!(metric(&t, "decodrs_requests_total{endpoint=\"/v1/chat/completions\",status=\"200\"}"), 2.0);
    assert_eq!(metric(&t, "decodrs_requests_total{endpoint=\"/v1/chat/completions\",status=\"400\"}"), 1.0);
    assert_eq!(metric(&t, "decodrs_requests_total{endpoint=\"/v1/models\",status=\"200\"}"), 1.0);
    assert_eq!(metric(&t, "decodrs_requests_total{endpoint=\"other\",status=\"404\"}"), 1.0);
    assert_eq!(metric(&t, "decodrs_generated_tokens_total"), 14.0);
    assert!(metric(&t, "decodrs_prompt_tokens_evaluated_total") > 0.0);
    assert!(metric(&t, "decodrs_prompt_tokens_cached_total") > 0.0);
    assert_eq!(metric(&t, "decodrs_requests_in_flight"), 0.0);
    assert_eq!(metric(&t, "decodrs_requests_awaiting_first_token"), 0.0);
    assert_eq!(metric(&t, "decodrs_request_timeouts_total"), 0.0);
}

#[tokio::test]
async fn in_flight_gauge_and_timeout_counter() {
    let e = engine(10);
    let a = app(&e, Limits { max_tokens_cap: None, request_timeout: Some(Duration::from_millis(300)) }, &[]);
    let a2 = a.clone();
    let h = tokio::spawn(async move { completion(&a2, json!({})).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (_, t) = send(&a, "GET", "/metrics", json!(null), None).await;
    assert_eq!(metric(&t, "decodrs_requests_in_flight"), 1.0);
    h.await.unwrap();
    // the worker drops its guard just after it sends the last event
    let mut t = String::new();
    for _ in 0..50 {
        t = send(&a, "GET", "/metrics", json!(null), None).await.1;
        if metric(&t, "decodrs_requests_in_flight") == 0.0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(metric(&t, "decodrs_requests_in_flight"), 0.0);
    assert_eq!(metric(&t, "decodrs_request_timeouts_total"), 1.0);
}

#[tokio::test]
async fn metrics_follow_the_api_key() {
    let e = engine(0);
    let a = app(&e, Limits::default(), &["sk-m"]);
    assert_eq!(send(&a, "GET", "/metrics", json!(null), None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(send(&a, "GET", "/metrics", json!(null), Some("Bearer sk-m")).await.0, StatusCode::OK);
    // the 401 is counted
    let (_, t) = send(&a, "GET", "/metrics", json!(null), Some("Bearer sk-m")).await;
    assert_eq!(metric(&t, "decodrs_requests_total{endpoint=\"/metrics\",status=\"401\"}"), 1.0);
}
