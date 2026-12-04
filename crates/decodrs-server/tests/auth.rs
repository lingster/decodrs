//! API-key behaviour over the HTTP router with `MockEngine`.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use decodrs_server::mock::{MockEngine, Script};
use decodrs_server::{router, ServerConfig};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

fn app(keys: &[&str]) -> Router {
    let cfg = ServerConfig { api_keys: keys.iter().map(|k| k.to_string()).collect(), ..ServerConfig::default() };
    router(Arc::new(MockEngine::new(Script::Fixed("hi".into()))), cfg).unwrap()
}

async fn send(app: &Router, method: &str, path: &str, auth: Option<&str>) -> (StatusCode, Option<String>, Value) {
    let mut b = Request::builder().method(method).uri(path).header("content-type", "application/json");
    if let Some(a) = auth {
        b = b.header("authorization", a);
    }
    let body = if method == "POST" { json!({"messages": [{"role": "user", "content": "hello"}]}).to_string() } else { String::new() };
    let res = app.clone().oneshot(b.body(Body::from(body)).unwrap()).await.unwrap();
    let status = res.status();
    let www = res.headers().get("www-authenticate").map(|v| v.to_str().unwrap().to_string());
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, www, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

#[tokio::test]
async fn no_keys_means_no_check() {
    let a = app(&[]);
    assert_eq!(send(&a, "GET", "/v1/models", None).await.0, StatusCode::OK);
    assert_eq!(send(&a, "POST", "/v1/chat/completions", None).await.0, StatusCode::OK);
    // empty strings are not keys
    assert_eq!(send(&app(&[""]), "GET", "/v1/models", None).await.0, StatusCode::OK);
}

#[tokio::test]
async fn missing_or_wrong_key_is_401_openai_style() {
    let a = app(&["sk-secret"]);
    for (auth, what) in [(None, "Missing"), (Some("Bearer nope"), "Incorrect"), (Some("Basic sk-secret"), "Incorrect"), (Some("sk-secret"), "Incorrect")] {
        let (s, www, body) = send(&a, "GET", "/v1/models", auth).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED, "{auth:?}");
        assert_eq!(www.as_deref(), Some("Bearer"));
        assert_eq!(body["error"]["code"], "invalid_api_key");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().starts_with(what), "{body}");
        assert!(!body.to_string().contains("sk-secret"));
    }
    assert_eq!(send(&a, "POST", "/v1/chat/completions", None).await.0, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn right_key_passes_and_several_keys_work() {
    let a = app(&["sk-one", "sk-two"]);
    for k in ["sk-one", "sk-two"] {
        let auth = format!("Bearer {k}");
        assert_eq!(send(&a, "GET", "/v1/models", Some(&auth)).await.0, StatusCode::OK);
        let (s, _, body) = send(&a, "POST", "/v1/chat/completions", Some(&auth)).await;
        assert_eq!(s, StatusCode::OK);
        assert!(body["choices"][0]["message"]["content"].is_string());
    }
    assert_eq!(send(&a, "GET", "/v1/models", Some("bearer sk-two")).await.0, StatusCode::OK);
}

#[tokio::test]
async fn health_is_open_and_unversioned_routes_are_closed() {
    let a = app(&["sk-secret"]);
    assert_eq!(send(&a, "GET", "/health", None).await.0, StatusCode::OK);
    assert_eq!(send(&a, "GET", "/v1/health", None).await.0, StatusCode::OK);
    for (m, p) in [("GET", "/props"), ("GET", "/models"), ("POST", "/chat/completions"), ("POST", "/tokenize")] {
        assert_eq!(send(&a, m, p, None).await.0, StatusCode::UNAUTHORIZED, "{p}");
    }
}
