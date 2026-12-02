//! Time for the scheduler's counters: the wall clock in a server, a virtual
//! clock that a cost model advances in the simulator.

use std::sync::Mutex;
use std::time::Instant;

pub trait Clock: Send + Sync {
    /// Seconds since some fixed origin.
    fn now(&self) -> f64;
}

pub struct WallClock(Instant);

impl Default for WallClock {
    fn default() -> Self {
        Self(Instant::now())
    }
}

impl Clock for WallClock {
    fn now(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}

/// A clock that only moves when told to.
#[derive(Default)]
pub struct VirtualClock(Mutex<f64>);

impl VirtualClock {
    pub fn advance(&self, secs: f64) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) += secs;
    }
}

impl Clock for VirtualClock {
    fn now(&self) -> f64 {
        *self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}
