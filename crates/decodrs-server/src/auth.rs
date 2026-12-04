//! Optional API-key check: with keys configured, every route except the
//! health probes needs `Authorization: Bearer <key>`; without keys the router
//! is built exactly as before (no layer at all).

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde_json::json;

/// Paths a load balancer or supervisor may probe without a key.
const OPEN_PATHS: &[&str] = &["/health", "/v1/health"];

/// Constant-time equality: the time depends on the lengths, never on where
/// the first differing byte is.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let n = a.len().max(b.len());
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..n {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

/// Whether `token` equals any key (every key is compared, no early exit).
pub fn key_matches(keys: &[String], token: &str) -> bool {
    keys.iter().fold(false, |ok, k| ct_eq(k.as_bytes(), token.as_bytes()) | ok)
}

/// The bearer token of an `Authorization` header value.
fn bearer(value: &str) -> Option<&str> {
    let (scheme, token) = value.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
}

fn unauthorized(message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": "invalid_request_error", "param": null, "code": "invalid_api_key"}});
    (
        StatusCode::UNAUTHORIZED,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8"), (header::WWW_AUTHENTICATE, "Bearer")],
        body.to_string(),
    )
        .into_response()
}

async fn check(State(keys): State<Arc<Vec<String>>>, req: Request, next: Next) -> Response {
    if OPEN_PATHS.contains(&req.uri().path()) {
        return next.run(req).await;
    }
    match req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        None => unauthorized("Missing API key: send 'Authorization: Bearer <key>'."),
        Some(v) => match bearer(v) {
            Some(t) if key_matches(&keys, t) => next.run(req).await,
            _ => unauthorized("Incorrect API key provided."),
        },
    }
}

/// Wrap `app` in the key check; a no-op for an empty key list.
pub fn protect(app: Router, keys: &[String]) -> Router {
    let keys: Vec<String> = keys.iter().filter(|k| !k.is_empty()).cloned().collect();
    if keys.is_empty() {
        return app;
    }
    app.layer(middleware::from_fn_with_state(Arc::new(keys), check))
}

/// True when `host` is a loopback address or `localhost`.
pub fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host.trim_matches(['[', ']']).parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_compare() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"abcd"));
        assert!(!ct_eq(b"", b"a"));
        assert!(key_matches(&["x".into(), "sk-2".into()], "sk-2"));
        assert!(!key_matches(&["x".into()], "y"));
    }

    #[test]
    fn bearer_parsing() {
        assert_eq!(bearer("Bearer abc"), Some("abc"));
        assert_eq!(bearer("bearer  abc "), Some("abc"));
        assert_eq!(bearer("Basic abc"), None);
        assert_eq!(bearer("abc"), None);
    }

    #[test]
    fn loopback() {
        for h in ["127.0.0.1", "localhost", "::1", "[::1]", "127.1.2.3"] {
            assert!(is_loopback(h), "{h}");
        }
        for h in ["0.0.0.0", "192.168.1.5", "::", "example.com"] {
            assert!(!is_loopback(h), "{h}");
        }
    }
}
