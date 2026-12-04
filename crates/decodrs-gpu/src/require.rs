//! `DECODRS_REQUIRE_GPU`: whether a test that finds no usable NVIDIA backend
//! may skip. Unset or `0`: it skips with a line on stderr (the default, so
//! that the suite runs on machines without a GPU). `1`: a missing or
//! unusable device (no driver, no device, `cuCtxCreate` out of memory on a
//! full card, ...) PANICS with the underlying error instead, so a green run
//! cannot hide skipped device tests. `2`: the same for the two-device
//! backend, which with `1` still skips when fewer than two devices open.

/// Devices a test run requires (`DECODRS_REQUIRE_GPU`, default 0).
pub fn required_devices() -> usize {
    std::env::var("DECODRS_REQUIRE_GPU").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// A backend of `devices` devices could not be opened (`what`, `err`):
/// skip (stderr) unless the run requires that many devices, then panic.
pub fn unavailable(what: &str, devices: usize, err: &dyn std::fmt::Display) {
    let need = required_devices();
    if need >= devices {
        panic!("DECODRS_REQUIRE_GPU={need}: {what} not available: {err}");
    }
    eprintln!("decodrs-gpu: {what} not available, skipping: {err}");
}
