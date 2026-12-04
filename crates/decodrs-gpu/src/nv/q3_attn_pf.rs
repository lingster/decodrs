//! The prompt rows of [`Qwen3Ops::q3_attention`](crate::q3::Qwen3Ops) on
//! the tensor cores (`kernels/q3_attn_pf.ptx`): one CTA per 32 absolute
//! positions of a sequence and KV head, keys in blocks of 64 absolute
//! positions. Off by default until its f16 rounding of q and P is replaced
//! (it moved the Q8_0 file's p700_chat mean |d| to 0.174, over the gate's
//! 0.16): `DECODRS_Q3_ATTN_PF=1` turns it on, otherwise prompt rows take the
//! CUDA-core tile kernel (`q3_attn`).

use super::{Arg, NvBackend};
use crate::Result;

/// Positions per CTA of `q3_attn_pf`.
pub(crate) const PF_ROWS: usize = 32;

/// Whether prompt rows take the tensor-core kernel (default no, see above).
pub(crate) fn pf_enabled() -> bool {
    std::env::var("DECODRS_Q3_ATTN_PF").is_ok_and(|v| v == "1")
}

/// Pointers and sizes of one launch.
pub(crate) struct PfArgs {
    pub q: u64,
    pub out: u64,
    pub pos: u64,
    /// The prompt sequences' spans (after the decode ones).
    pub span: u64,
    pub n_seqs: usize,
    /// Prompt rows (an upper bound for the grid).
    pub n_rows: usize,
    pub kbase: u64,
    pub vbase: u64,
    /// The prompt sequences' page tables.
    pub table: u64,
    pub stride: u32,
    pub page_rows: u32,
    pub block_bytes: u64,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub scale: f32,
}

impl NvBackend {
    pub(crate) fn q3_attn_pf(&mut self, a: &PfArgs) -> Result<()> {
        // a span of n rows covers at most n / 32 + 2 groups of 32 positions
        let tiles = a.n_rows / PF_ROWS + 2 * a.n_seqs;
        self.launch(
            "q3_attn_pf",
            (tiles as u32, a.n_head_kv as u32),
            128,
            0,
            &[
                Arg::Ptr(a.q),
                Arg::Ptr(a.out),
                Arg::Ptr(a.pos),
                Arg::Ptr(a.span),
                Arg::U32(a.n_seqs as u32),
                Arg::Ptr(a.kbase),
                Arg::Ptr(a.vbase),
                Arg::Ptr(a.table),
                Arg::U32(a.stride),
                Arg::U32(a.page_rows),
                Arg::Ptr(a.block_bytes),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.n_head_kv as u32),
                Arg::F32(a.scale),
            ],
        )
    }
}
