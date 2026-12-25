//! Kernel entry names of the int8-activation weight kernels, by device
//! image ([`QFmt::image`]) and variant. One table, so that adding a format
//! is one row here and its PTX file.

use crate::qmat::QFmt;

/// A kernel variant of the few-row / tensor-core families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QVar {
    /// few rows, one matrix or an expert stack (`*_mv`)
    Mv,
    /// few rows, several products per launch (`*_mv_many`)
    MvMany,
    /// `*_mv_many` with dense products (`*_mv_many_d`)
    MvManyD,
    /// few rows, experts with the SITU epilogue (`*_mv_situ`)
    MvSitu,
    /// few rows, gate/up with the SiLU GLU epilogue (`*_mv_glu`)
    MvGlu,
    /// few rows, input `silu_mul` of a `[gate ; up]` pair (`*_mv_gin`)
    MvGin,
    /// tensor cores, `NJ` 8-pair sub-tiles (`*_mma_j1..4`)
    Mma(usize),
    /// one thread per output (`*_plain`)
    Plain,
}

/// The entry of `fmt`'s image for `v`, if that kernel exists.
pub(crate) fn kernel(fmt: QFmt, v: QVar) -> Option<&'static str> {
    use QVar::*;
    let names: [&'static str; 10] = match fmt.image() {
        QFmt::Q8_0 => ["q8_mv", "q8_mv_many", "q8_mv_many_d", "q8_mv_situ", "q8_mv_glu", "q8_mma_j1", "q8_mma_j2", "q8_mma_j3", "q8_mma_j4", "q8_plain"],
        QFmt::Nvfp4 => ["fp4_mv", "fp4_mv_many", "fp4_mv_many_d", "fp4_mv_situ", "fp4_mv_glu", "fp4_mma_j1", "fp4_mma_j2", "fp4_mma_j3", "fp4_mma_j4", "fp4_plain"],
        QFmt::Q2_0 => ["q2_mv", "q2_mv_many", "", "", "q2_mv_glu", "q2_mma_j1", "q2_mma_j2", "q2_mma_j3", "q2_mma_j4", ""],
        QFmt::Q3K => ["q3k_mv", "q3k_mv_many", "", "", "q3k_mv_glu", "q3k_mma_j1", "q3k_mma_j2", "q3k_mma_j3", "q3k_mma_j4", ""],
        QFmt::Q4K => ["q4k_mv", "q4k_mv_many", "", "", "q4k_mv_glu", "q4k_mma_j1", "q4k_mma_j2", "q4k_mma_j3", "q4k_mma_j4", ""],
        QFmt::Q5K => ["q5k_mv", "q5k_mv_many", "", "", "q5k_mv_glu", "q5k_mma_j1", "q5k_mma_j2", "q5k_mma_j3", "q5k_mma_j4", ""],
        QFmt::Q6K => ["q6k_mv", "q6k_mv_many", "", "", "q6k_mv_glu", "q6k_mma_j1", "q6k_mma_j2", "q6k_mma_j3", "q6k_mma_j4", ""],
        QFmt::Iq4Xs => ["iq4xs_mv", "iq4xs_mv_many", "", "", "iq4xs_mv_glu", "iq4xs_mma_j1", "iq4xs_mma_j2", "iq4xs_mma_j3", "iq4xs_mma_j4", ""],
        QFmt::Q4_0 => ["q4_0_mv", "q4_0_mv_many", "", "", "q4_0_mv_glu", "q4_0_mma_j1", "q4_0_mma_j2", "q4_0_mma_j3", "q4_0_mma_j4", ""],
        QFmt::Q5_0 => ["q5_0_mv", "q5_0_mv_many", "", "", "q5_0_mv_glu", "q5_0_mma_j1", "q5_0_mma_j2", "q5_0_mma_j3", "q5_0_mma_j4", ""],
        QFmt::Iq4Nl => ["iq4nl_mv", "iq4nl_mv_many", "", "", "iq4nl_mv_glu", "iq4nl_mma_j1", "iq4nl_mma_j2", "iq4nl_mma_j3", "iq4nl_mma_j4", ""],
        QFmt::Mxfp4 => ["mxfp4_mv", "mxfp4_mv_many", "", "", "mxfp4_mv_glu", "mxfp4_mma_j1", "mxfp4_mma_j2", "mxfp4_mma_j3", "mxfp4_mma_j4", ""],
        QFmt::Q2K => ["q2k_mv", "q2k_mv_many", "", "", "q2k_mv_glu", "q2k_mma_j1", "q2k_mma_j2", "q2k_mma_j3", "q2k_mma_j4", ""],
        QFmt::Iq3Xxs => ["iq3xxs_mv", "iq3xxs_mv_many", "", "", "iq3xxs_mv_glu", "iq3xxs_mma_j1", "iq3xxs_mma_j2", "iq3xxs_mma_j3", "iq3xxs_mma_j4", ""],
        QFmt::Iq2S => ["iq2s_mv", "iq2s_mv_many", "", "", "iq2s_mv_glu", "iq2s_mma_j1", "iq2s_mma_j2", "iq2s_mma_j3", "iq2s_mma_j4", ""],
        QFmt::Iq3S => ["iq3s_mv", "iq3s_mv_many", "", "", "iq3s_mv_glu", "iq3s_mma_j1", "iq3s_mma_j2", "iq3s_mma_j3", "iq3s_mma_j4", ""],
    };
    let n = match v {
        Mv => names[0],
        MvMany => names[1],
        MvManyD => names[2],
        MvSitu => names[3],
        MvGlu => names[4],
        Mma(8) => return wide_mma(fmt),
        Mma(nj) => names[4 + nj.clamp(1, 4)],
        Plain => names[9],
        MvGin => return gin_kernel(fmt),
    };
    (!n.is_empty()).then_some(n)
}

/// Every few-row entry that needs the large dynamic shared memory limit.
pub(crate) fn mv_entries() -> Vec<&'static str> {
    let mut v = vec![
        "qmix_mv_many_d",
        "q8_mv_r1",
        "fp4_mv_r1",
        "fp4_mv_situ_r1",
        "fp4_mv_glu_r1",
        "q4k_mv_r1",
        "q4k_mv_many_r1",
        "q4k_mv_glu_r1",
        "q6k_mv_r1",
        "q6k_mv_many_r1",
        "q6k_mv_glu_r1",
        "ride_fp4_glu_r1",
        "ride_fp4_down_r1",
        "q8_mv_sk",
        "q4k_mv_sk",
        "q5k_mv_sk",
        "q6k_mv_sk",
        "iq4xs_mv_sk",
        "q8_mv_many_hclo_sk",
        "q5k_mv_many_hclo_sk",
    ];
    for f in crate::qmat::ALL {
        v.extend([ride_kernel(f, true), ride_kernel(f, false), hc_kernel(f, true), hc_kernel(f, false)].into_iter().flatten());
    }
    for f in crate::qmat::ALL {
        for k in [QVar::Mv, QVar::MvMany, QVar::MvManyD, QVar::MvSitu, QVar::MvGlu, QVar::MvGin] {
            if let Some(n) = kernel(f, k) {
                if !v.contains(&n) {
                    v.push(n);
                }
            }
        }
    }
    v
}

/// Shared memory a format's kernels add for its grid table (bytes).
pub(crate) fn table_bytes(fmt: QFmt) -> usize {
    match fmt {
        QFmt::Iq3Xxs => 1024,
        QFmt::Iq2S => 8192,
        QFmt::Iq3S => 2048,
        _ => 0,
    }
}

/// The few-row entries whose input is a gate/up pair (`linear_q_glu_down`).
fn gin_kernel(fmt: QFmt) -> Option<&'static str> {
    Some(match fmt {
        QFmt::Q2_0 => "q2_mv_gin",
        QFmt::Q2K => "q2k_mv_gin",
        QFmt::Q3K => "q3k_mv_gin",
        QFmt::Q4K => "q4k_mv_gin",
        QFmt::Q5K => "q5k_mv_gin",
        QFmt::Q6K => "q6k_mv_gin",
        QFmt::Iq4Xs => "iq4xs_mv_gin",
        QFmt::Q4_0 => "q4_0_mv_gin",
        QFmt::Q5_0 => "q5_0_mv_gin",
        QFmt::Iq4Nl => "iq4nl_mv_gin",
        QFmt::Mxfp4 => "mxfp4_mv_gin",
        QFmt::Q8_0 => "q8_mv_gin",
        _ => return None,
    })
}

/// The entry of `ride_mv.ptx` whose routed experts are in `fmt`: their
/// gate/up GLU (`glu`) or down product, with a shared expert's products.
pub(crate) fn ride_kernel(fmt: QFmt, glu: bool) -> Option<&'static str> {
    Some(match (fmt, glu) {
        (QFmt::Q2_0, true) => "ride_q2_glu",
        (QFmt::Q2_0, false) => "ride_q2_down",
        (QFmt::Iq4Xs, true) => "ride_iq4xs_glu",
        (QFmt::Iq4Xs, false) => "ride_iq4xs_down",
        (QFmt::Q4K, true) => "ride_q4k_glu",
        (QFmt::Q4K, false) => "ride_q4k_down",
        (QFmt::Nvfp4, true) => "ride_fp4_glu",
        (QFmt::Nvfp4, false) => "ride_fp4_down",
        _ => return None,
    })
}

/// Format code of a shared product in `ride_mv.ptx` (ride_mv.inc).
pub(crate) fn ride_code(fmt: QFmt) -> Option<u8> {
    match fmt {
        QFmt::Q8_0 => Some(9),
        f => super::qmany::mix_code(f),
    }
}

/// The 64-pair tensor-core entries (wide dense calls).
fn wide_mma(fmt: QFmt) -> Option<&'static str> {
    Some(match fmt {
        QFmt::Q2_0 => "q2_mma_j8",
        QFmt::Q2K => "q2k_mma_j8",
        QFmt::Q3K => "q3k_mma_j8",
        QFmt::Q4K => "q4k_mma_j8",
        QFmt::Q5K => "q5k_mma_j8",
        QFmt::Q6K => "q6k_mma_j8",
        QFmt::Iq4Xs => "iq4xs_mma_j8",
        QFmt::Q4_0 => "q4_0_mma_j8",
        QFmt::Q5_0 => "q5_0_mma_j8",
        QFmt::Iq4Nl => "iq4nl_mma_j8",
        QFmt::Mxfp4 => "mxfp4_mma_j8",
        _ => return None,
    })
}

/// Low-register streaming few-row entry for single-row decode (`rows == 1`).
pub(crate) fn mv_r1_kernel(fmt: QFmt, var: QVar) -> Option<&'static str> {
    match (fmt.image(), var) {
        (QFmt::Q8_0, QVar::Mv) => Some("q8_mv_r1"),
        (QFmt::Nvfp4, QVar::Mv) => Some("fp4_mv_r1"),
        (QFmt::Nvfp4, QVar::MvSitu) => Some("fp4_mv_situ_r1"),
        (QFmt::Nvfp4, QVar::MvGlu) => Some("fp4_mv_glu_r1"),
        (QFmt::Q4K, QVar::Mv) => Some("q4k_mv_r1"),
        (QFmt::Q4K, QVar::MvMany) => Some("q4k_mv_many_r1"),
        (QFmt::Q4K, QVar::MvGlu) => Some("q4k_mv_glu_r1"),
        (QFmt::Q6K, QVar::Mv) => Some("q6k_mv_r1"),
        (QFmt::Q6K, QVar::MvMany) => Some("q6k_mv_many_r1"),
        (QFmt::Q6K, QVar::MvGlu) => Some("q6k_mv_glu_r1"),
        _ => None,
    }
}

/// Single-launch split-K entry for skinny dense calls (`rows <= MV_CHUNK`).
pub(crate) fn mv_sk_kernel(fmt: QFmt) -> Option<&'static str> {
    match fmt.image() {
        QFmt::Q8_0 => Some("q8_mv_sk"),
        QFmt::Q4K => Some("q4k_mv_sk"),
        QFmt::Q5K => Some("q5k_mv_sk"),
        QFmt::Q6K => Some("q6k_mv_sk"),
        QFmt::Iq4Xs => Some("iq4xs_mv_sk"),
        _ => None,
    }
}

/// Split-K entry of `qhc_mv.ptx` for `down` + `inject` with `q4_hc_lo`.
pub(crate) fn hc_lo_sk_kernel(fmt: QFmt) -> Option<&'static str> {
    match fmt {
        QFmt::Q8_0 => Some("q8_mv_many_hclo_sk"),
        QFmt::Q5K => Some("q5k_mv_many_hclo_sk"),
        _ => None,
    }
}

/// The entries of `qhc_mv.ptx` for `fmt`: the down / inject products with
/// q4_hc_lo in the epilogue (`lo`), or the up product with q4_hc_post.
pub(crate) fn hc_kernel(fmt: QFmt, lo: bool) -> Option<&'static str> {
    Some(match (fmt, lo) {
        (QFmt::Q8_0, true) => "q8_mv_many_hclo",
        (QFmt::Q5K, true) => "q5k_mv_many_hclo",
        (QFmt::Q8_0, false) => "q8_mv_hcpost",
        (QFmt::Q6K, false) => "q6k_mv_hcpost",
        (QFmt::Q5K, false) => "q5k_mv_hcpost",
        _ => return None,
    })
}
