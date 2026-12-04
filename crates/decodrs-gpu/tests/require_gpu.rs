//! DECODRS_REQUIRE_GPU (src/require.rs): unset, an unavailable backend is a
//! skip; at or above the devices a backend needs, it is a panic with the
//! underlying error. One test in its own binary: it sets the variable.
use decodrs_gpu::require::{required_devices, unavailable};

#[test]
fn require_gpu_switch() {
    let err = "cuCtxCreate_v2: CUDA_ERROR_OUT_OF_MEMORY (2): out of memory";
    let panics = |devices: usize| std::panic::catch_unwind(|| unavailable("test backend", devices, &err)).is_err();
    std::env::remove_var("DECODRS_REQUIRE_GPU");
    assert_eq!(required_devices(), 0);
    assert!(!panics(1) && !panics(2), "unset: skip");
    std::env::set_var("DECODRS_REQUIRE_GPU", "1");
    assert!(panics(1), "1: a one-device backend must not skip");
    assert!(!panics(2), "1: a two-device backend may still skip");
    std::env::set_var("DECODRS_REQUIRE_GPU", "2");
    assert!(panics(1) && panics(2), "2: neither may skip");
    let msg = std::panic::catch_unwind(|| unavailable("test backend", 1, &err)).unwrap_err();
    let msg = msg.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(msg.contains("out of memory") && msg.contains("DECODRS_REQUIRE_GPU=2"), "the panic carries the error: {msg}");
    std::env::remove_var("DECODRS_REQUIRE_GPU");
}
