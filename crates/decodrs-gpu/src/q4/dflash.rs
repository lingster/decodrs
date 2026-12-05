//! Device ops for the DFlash2 speculative drafter (`kernels/dflash.ptx`).

use crate::View;

/// Optional residual add (`res += x` in place) + RMSNorm (`out = rms(res or x) * w`).
#[derive(Clone, Copy, Debug)]
pub struct DFlashRmsNorm {
    pub x: View,
    pub res: Option<View>,
    pub w: View,
    pub out: View,
    pub rows: usize,
    pub h: usize,
    pub eps: f32,
}

/// 2-tap causal grouped dynamic conv within each `block_size`-row block.
/// `delta`: `[rows, 2, 2, h / group_size]`, `base`: `[2, 2, h]`, `side`: 0 (prepare) or 1 (finish).
#[derive(Clone, Copy, Debug)]
pub struct DFlashConv {
    pub x: View,
    pub delta: View,
    pub base: View,
    pub out: View,
    pub rows: usize,
    pub h: usize,
    pub side: usize,
    pub block_size: usize,
    pub group_size: usize,
}

/// Apply `k_norm` + NeoX RoPE to `kv` (`[rows, 2 * n_kv * hd]`) and write f16 K/V
/// into the sliding-window ring buffer at positions `pos0 .. pos0 + rows`.
#[derive(Clone, Copy, Debug)]
pub struct DFlashKvWrite {
    pub kv: View,
    pub k_norm: View,
    pub inv_freq: View,
    pub k_cache: View,
    pub v_cache: View,
    pub rows: usize,
    pub pos0: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub win: usize,
    pub eps: f32,
}

/// Split `[rows, (n_head + 2 * n_kv) * hd]` QKV, apply Q/K RMSNorm + NeoX RoPE,
/// and write contiguous f32 Q, K, V for a draft block at positions `pos0 .. pos0 + rows`.
#[derive(Clone, Copy, Debug)]
pub struct DFlashQkvPrep {
    pub qkv: View,
    pub q_norm: View,
    pub k_norm: View,
    pub inv_freq: View,
    pub q_out: View,
    pub k_out: View,
    pub v_out: View,
    pub rows: usize,
    pub pos0: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub eps: f32,
}

/// Causal sliding-window GQA over f16 ring-buffer `k_cache`/`v_cache` (`0..ctx_len`)
/// plus f32 block `k_blk`/`v_blk` (`0..=row`).
#[derive(Clone, Copy, Debug)]
pub struct DFlashAttn {
    pub q: View,
    pub k_blk: View,
    pub v_blk: View,
    pub k_cache: View,
    pub v_cache: View,
    pub out: View,
    pub rows: usize,
    pub ctx_len: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub win: usize,
    pub scale: f32,
}

/// Partial top-16 per CTA over `[rows, vocab]` f32 logits.
/// Writes `[rows, n_ctas, 16]` f32 values and u32 ids.
#[derive(Clone, Copy, Debug)]
pub struct DFlashTopk16 {
    pub logits: View,
    pub vals: View,
    pub ids: View,
    pub rows: usize,
    pub vocab: usize,
    pub n_ctas: usize,
}

/// Graph-safe strided f32 copy: `dst[(r * n_feat + feat_idx) * width + c] = src[r * width + c]`.
/// With `rows = 1, n_feat = 1, feat_idx = 0` this copies `width` contiguous f32s inside CUDA-graph replay.
#[derive(Clone, Copy, Debug)]
pub struct DFlashCapFeat {
    pub src: View,
    pub dst: View,
    pub rows: usize,
    pub width: usize,
    pub n_feat: usize,
    pub feat_idx: usize,
}
