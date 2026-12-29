//! Measured mat-vec launch geometries for cards other than the RTX 3080
//! (whose tables live next to the planner in `linear.rs` and are unchanged).
//!
//! Re-measure with `cargo run --release -p decodrs-gpu --example bench -- sweep3`
//! on the card and paste the rows here. `kc` is shared by the one- and
//! two-column kernels: it fixes the order in which a row's blocks are summed,
//! and a column of the two-column kernel must equal the one-column kernel
//! bit for bit.

/// One model shape: `(rows, blocks per row)` -> one-column `(threads, nj)`,
/// two-column `(threads, nj)` and the shared `kc`.
pub(crate) struct Geometry {
    pub shape: (usize, usize),
    pub one: (u32, u32),
    pub two: (u32, u32),
    pub kc: u32,
}

/// RTX 3090 (GA102, 82 SMs), block-major layout, `bench -- sweep3`, 2026-12-02.
/// Read ceiling on this card (`bench -- ceiling`): 828 GB/s.
const RTX3090: &[Geometry] = &[
    Geometry { shape: (34816, 40), one: (768, 7), two: (512, 9), kc: 4 },    // ffn_up ++ ffn_gate
    Geometry { shape: (5120, 136), one: (768, 7), two: (512, 10), kc: 2 },   // ffn_down
    Geometry { shape: (16384, 40), one: (256, 8), two: (256, 16), kc: 2 },   // attn_qkv ++ attn_gate (gdn)
    Geometry { shape: (5120, 48), one: (256, 7), two: (256, 7), kc: 2 },     // ssm_out / attn_output
    Geometry { shape: (14336, 40), one: (256, 7), two: (256, 14), kc: 2 },   // attn_q ++ attn_k ++ attn_v
    Geometry { shape: (17408, 40), one: (256, 6), two: (512, 9), kc: 2 },    // ffn_up or ffn_gate alone
    Geometry { shape: (248320, 40), one: (768, 4), two: (512, 12), kc: 20 }, // output (LM head)
];

/// NVIDIA L4 (AD104, 58 SMs, sm_89), block-major layout, `bench -- sweep3` on Colab, 2026-12-29.
/// Read ceiling on this card: about 225-258 GB/s on large matrices (300 GB/s spec);
/// matrices that fit its 48 MB L2 read faster. Results: `docs/gpu-l4-results.md`.
const L4: &[Geometry] = &[
    Geometry { shape: (34816, 40), one: (512, 7), two: (512, 14), kc: 4 },   // ffn_up ++ ffn_gate
    Geometry { shape: (5120, 136), one: (768, 7), two: (512, 10), kc: 3 },   // ffn_down
    Geometry { shape: (16384, 40), one: (512, 8), two: (512, 8), kc: 3 },    // attn_qkv ++ attn_gate (gdn)
    Geometry { shape: (5120, 48), one: (768, 7), two: (512, 10), kc: 1 },    // ssm_out / attn_output
    Geometry { shape: (14336, 40), one: (512, 7), two: (512, 7), kc: 3 },    // attn_q ++ attn_k ++ attn_v
    Geometry { shape: (17408, 40), one: (768, 6), two: (512, 9), kc: 3 },    // ffn_up or ffn_gate alone
    Geometry { shape: (248320, 40), one: (512, 5), two: (512, 9), kc: 40 },  // output (LM head)
];

/// The measured geometry of a model shape on a card with `sm_count` SMs.
/// `DECODRS_MV_TUNED=0` ignores these tables (A/B against the generic planner).
pub(crate) fn geometry(sm_count: u32, rows: usize, bpr: usize) -> Option<&'static Geometry> {
    if std::env::var("DECODRS_MV_TUNED").is_ok_and(|v| v == "0") {
        return None;
    }
    let table = match sm_count {
        82 => RTX3090,
        58 => L4,
        _ => return None,
    };
    table.iter().find(|g| g.shape == (rows, bpr))
}
