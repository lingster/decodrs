//! One place for the server's log lines: `--log-level quiet|normal|debug`.
//!
//! quiet: start-up lines and errors only. normal: today's output (start-up,
//! the per-request timing lines). debug: also one access line per request
//! and a note per generation. `--log-requests` output is not gated by the
//! level. Everything goes to stderr.

use std::str::FromStr;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Quiet = 0,
    Normal = 1,
    Debug = 2,
}

impl FromStr for Level {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "quiet" => Ok(Level::Quiet),
            "normal" => Ok(Level::Normal),
            "debug" => Ok(Level::Debug),
            _ => Err(format!("'{s}': expected quiet, normal or debug")),
        }
    }
}

static LEVEL: AtomicU8 = AtomicU8::new(Level::Normal as u8);

pub fn set_level(l: Level) {
    LEVEL.store(l as u8, Ordering::Relaxed);
}

/// Whether lines of level `l` are printed.
pub fn enabled(l: Level) -> bool {
    LEVEL.load(Ordering::Relaxed) >= l as u8
}

/// A line at `normal` and above.
#[macro_export]
macro_rules! log_info {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::Level::Normal) { eprintln!($($a)*); } };
}

/// A line at `debug` only.
#[macro_export]
macro_rules! log_debug {
    ($($a:tt)*) => { if $crate::log::enabled($crate::log::Level::Debug) { eprintln!($($a)*); } };
}

/// A line at every level (errors, start-up, `--log-requests`).
#[macro_export]
macro_rules! log_always {
    ($($a:tt)*) => { eprintln!($($a)*) };
}
