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

#[tokio::test]
async fn x_api_key_header_works() {
    let a = app(&["alice:sk-alice"]);
    let req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-api-key", "sk-alice")
        .body(Body::empty())
        .unwrap();
    let res = a.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let bad = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-api-key", "sk-wrong")
        .body(Body::empty())
        .unwrap();
    let res = a.clone().oneshot(bad).await.unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn api_key_file_hot_reloads_add_revoke_and_empty() {
    let dir = std::env::temp_dir().join(format!("decodrs-keyfile-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("keys.txt");
    std::fs::write(&path, "# initial users\nalice:sk-alice-1\n").unwrap();

    let cfg = ServerConfig { api_key_file: Some(path.clone()), ..ServerConfig::default() };
    let a = router(Arc::new(MockEngine::new(Script::Fixed("hi".into()))), cfg).unwrap();

    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-alice-1")).await.0, StatusCode::OK);
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-bob-1")).await.0, StatusCode::UNAUTHORIZED);

    // Hot-reload: revoke alice, add bob (different byte length so metadata always changes)
    std::fs::write(&path, "# rotated\nbob:sk-bob-1\n# extra padding to change length\n").unwrap();
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-alice-1")).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-bob-1")).await.0, StatusCode::OK);

    // Check /metrics attributes requests to label "bob" and never leaks secrets
    let mreq = Request::builder()
        .method("GET")
        .uri("/metrics")
        .header("authorization", "Bearer sk-bob-1")
        .body(Body::empty())
        .unwrap();
    let mres = a.clone().oneshot(mreq).await.unwrap();
    assert_eq!(mres.status(), StatusCode::OK);
    let mtxt = String::from_utf8(mres.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(mtxt.contains("decodrs_requests_by_key_total{key=\"alice\",status=\"200\"} 1"), "{mtxt}");
    assert!(mtxt.contains("decodrs_requests_by_key_total{key=\"bob\",status=\"200\"} 1"), "{mtxt}");
    assert!(!mtxt.contains("sk-alice-1") && !mtxt.contains("sk-bob-1"));

    // Emptying the key file revokes everyone (does NOT open the server)
    std::fs::write(&path, "").unwrap();
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-bob-1")).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(send(&a, "GET", "/v1/models", None).await.0, StatusCode::UNAUTHORIZED);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn cors_preflight_and_headers_work_with_auth() {
    let cfg = ServerConfig {
        api_keys: vec!["sk-secret".into()],
        cors_origins: vec!["https://chat.example.com".into()],
        ..ServerConfig::default()
    };
    let a = router(Arc::new(MockEngine::new(Script::Fixed("hi".into()))), cfg).unwrap();

    // Preflight OPTIONS bypasses auth and gets 204 + CORS headers
    let pre = Request::builder()
        .method("OPTIONS")
        .uri("/v1/chat/completions")
        .header("origin", "https://chat.example.com")
        .body(Body::empty())
        .unwrap();
    let res = a.clone().oneshot(pre).await.unwrap();
    assert_eq!(res.status(), StatusCode::NO_CONTENT);
    assert_eq!(res.headers().get("access-control-allow-origin").unwrap(), "https://chat.example.com");
    assert_eq!(res.headers().get("vary").unwrap(), "Origin");
    assert!(res.headers().get("access-control-allow-headers").unwrap().to_str().unwrap().contains("x-api-key"));

    // 401 from an allowed origin still carries CORS headers
    let unauth = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("origin", "https://chat.example.com")
        .body(Body::empty())
        .unwrap();
    let res = a.clone().oneshot(unauth).await.unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(res.headers().get("access-control-allow-origin").unwrap(), "https://chat.example.com");

    // Disallowed origin gets no Access-Control-Allow-Origin
    let other = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("origin", "https://evil.example.com")
        .header("authorization", "Bearer sk-secret")
        .body(Body::empty())
        .unwrap();
    let res = a.clone().oneshot(other).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(res.headers().get("access-control-allow-origin").is_none());
}

#[tokio::test]
async fn per_key_rate_limit_rpm_is_isolated() {
    let cfg = ServerConfig {
        api_keys: vec!["alice:sk-alice".into(), "bob:sk-bob".into()],
        rate_limit_rpm: Some(2),
        ..ServerConfig::default()
    };
    let a = router(Arc::new(MockEngine::new(Script::Fixed("hi".into()))), cfg).unwrap();

    // Alice gets 2 requests then 429
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-alice")).await.0, StatusCode::OK);
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-alice")).await.0, StatusCode::OK);
    let req3 = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("authorization", "Bearer sk-alice")
        .body(Body::empty())
        .unwrap();
    let res3 = a.clone().oneshot(req3).await.unwrap();
    assert_eq!(res3.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(res3.headers().get("retry-after").is_some());
    let body: Value = serde_json::from_slice(&res3.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["error"]["code"], "rate_limit_exceeded");
    assert_eq!(body["error"]["type"], "rate_limit_error");

    // Bob is unaffected and /health stays unthrottled
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-bob")).await.0, StatusCode::OK);
    assert_eq!(send(&a, "GET", "/health", None).await.0, StatusCode::OK);
}

#[tokio::test]
async fn per_key_concurrency_cap_holds_across_sse_stream() {
    let mut engine = MockEngine::new(Script::Fixed("one two three".into()));
    engine.token_delay = std::time::Duration::from_millis(25);
    let cfg = ServerConfig {
        api_keys: vec!["alice:sk-alice".into(), "bob:sk-bob".into()],
        max_concurrent_per_key: Some(1),
        ..ServerConfig::default()
    };
    let a = router(Arc::new(engine), cfg).unwrap();

    // Start one streaming request for alice (do not drain the body yet)
    let stream_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", "Bearer sk-alice")
        .body(Body::from(json!({"messages": [{"role": "user", "content": "hi"}], "stream": true}).to_string()))
        .unwrap();
    let res1 = a.clone().oneshot(stream_req).await.unwrap();
    assert_eq!(res1.status(), StatusCode::OK);

    // While alice's SSE stream is still open, her 2nd request gets 429
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-alice")).await.0, StatusCode::TOO_MANY_REQUESTS);
    // Bob can still make requests concurrently
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-bob")).await.0, StatusCode::OK);

    // Drain alice's stream -> guard drops -> alice's next request succeeds
    let _ = res1.into_body().collect().await.unwrap();
    assert_eq!(send(&a, "GET", "/v1/models", Some("Bearer sk-alice")).await.0, StatusCode::OK);
}
