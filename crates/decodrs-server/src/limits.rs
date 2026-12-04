//! Per-request limits the operator can set: a cap on generated tokens and a
//! wall-clock timeout. Unset (the default) means today's behaviour.

use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Limits {
    /// Most tokens any request may generate.
    pub max_tokens_cap: Option<usize>,
    /// Longest a generation may run from the request's arrival.
    pub request_timeout: Option<Duration>,
}

impl Limits {
    /// Tokens to allow: the request's `max_tokens` (or all the context left,
    /// `room`) limited to `room`, then to the cap.
    pub fn max_tokens(&self, requested: Option<usize>, room: usize) -> usize {
        let n = requested.unwrap_or(room).min(room);
        self.max_tokens_cap.map_or(n, |c| n.min(c))
    }

    /// When a request that arrived at `start` must stop.
    pub fn deadline(&self, start: Instant) -> Option<Instant> {
        self.request_timeout.map(|t| start + t)
    }
}

/// clap parser for `--request-timeout`: positive seconds, fractions allowed.
pub fn parse_seconds(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!("'{s}': expected a positive number of seconds")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_keeps_today() {
        let l = Limits::default();
        assert_eq!(l.max_tokens(None, 1000), 1000);
        assert_eq!(l.max_tokens(Some(50), 1000), 50);
        assert_eq!(l.max_tokens(Some(5000), 1000), 1000);
        assert_eq!(l.deadline(Instant::now()), None);
    }

    #[test]
    fn cap_clamps_and_defaults() {
        let l = Limits { max_tokens_cap: Some(100), request_timeout: None };
        assert_eq!(l.max_tokens(None, 1000), 100);
        assert_eq!(l.max_tokens(Some(50), 1000), 50);
        assert_eq!(l.max_tokens(Some(5000), 1000), 100);
        assert_eq!(l.max_tokens(None, 30), 30);
    }

    #[test]
    fn seconds() {
        assert_eq!(parse_seconds("0.5"), Ok(0.5));
        assert!(parse_seconds("0").is_err() && parse_seconds("-1").is_err() && parse_seconds("x").is_err() && parse_seconds("inf").is_err());
    }

    #[test]
    fn deadline_adds_timeout() {
        let t = Instant::now();
        let l = Limits { max_tokens_cap: None, request_timeout: Some(Duration::from_secs(3)) };
        assert_eq!(l.deadline(t), Some(t + Duration::from_secs(3)));
    }
}
