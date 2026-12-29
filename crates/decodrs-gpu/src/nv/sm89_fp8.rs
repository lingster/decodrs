//! When the Ada (`sm_89`) FP8 E4M3 tensor-core path (`kernels/fp8_sm89.ptx`)
//! replaces the int8 `q_mma` path for NVFP4 / MXFP4 products.
//!
//! `DECODRS_SM89_FP8` (default off):
//! * `1`: only where it measured faster on an L4 (`docs/gpu-l4-results.md`):
//!   NVFP4 dense products (0.401 vs 0.425 ms at 4096x4096, n = 512).
//!   MXFP4 was 6% slower and NVFP4 expert stacks 19-24% slower at 64 rows.
//! * `all`: every eligible NVFP4 / MXFP4 product, dense and experts
//!   (accuracy tests and A/B timing).
//!
//! The variable is read on every call, so a test may flip it between calls.

use crate::qmat::QFmt;

/// Whether a product of format `fmt` (an expert stack when `experts`) takes
/// the FP8 path. The caller has already checked the arch and the epilogue.
pub(crate) fn sm89_fp8_wanted(fmt: QFmt, experts: bool) -> bool {
    let mode = std::env::var("DECODRS_SM89_FP8").unwrap_or_default();
    wanted(&mode, fmt, experts)
}

fn wanted(mode: &str, fmt: QFmt, experts: bool) -> bool {
    match mode {
        "all" => matches!(fmt, QFmt::Nvfp4 | QFmt::Mxfp4),
        "1" => fmt == QFmt::Nvfp4 && !experts,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::wanted;
    use crate::qmat::QFmt;

    #[test]
    fn modes() {
        assert!(!wanted("", QFmt::Nvfp4, false));
        assert!(!wanted("0", QFmt::Nvfp4, false));
        assert!(wanted("1", QFmt::Nvfp4, false));
        assert!(!wanted("1", QFmt::Nvfp4, true));
        assert!(!wanted("1", QFmt::Mxfp4, false));
        assert!(wanted("all", QFmt::Mxfp4, true));
        assert!(wanted("all", QFmt::Nvfp4, true));
        assert!(!wanted("all", QFmt::Q8_0, false));
    }
}
