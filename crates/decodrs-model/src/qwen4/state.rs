//! What one sequence carries between tokens (`docs/qwen4exp-architecture.md`,
//! "State"). `Clone` is a snapshot.

use super::hparams::Qwen4Hparams;

/// A recurrent (gated delta net) block.
#[derive(Clone, Debug)]
pub struct GdnState {
    /// Conv inputs of the last `d_conv - 1` tokens, `[channel][d_conv - 1]`, oldest first.
    pub conv: Vec<f32>,
    /// Delta-rule state `[v_head][d][d]`, `S[h][j][i]`: row `j` (value
    /// channel) times column `i` (key channel).
    pub s: Vec<f32>,
}

/// A full-attention block.
#[derive(Clone, Debug, Default)]
pub struct AttnState {
    /// Keys `[pos][n_head_kv][head_dim]` (normed, rotated) and values.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Raw indexer keys `[pos][idx_head_dim]` (before pooling, norm and RoPE).
    pub idx_raw: Vec<f32>,
    /// Pooled indexer keys `[pool][idx_head_dim]` (normed, rotated to the
    /// pool's first position), one per complete pool of `kpool` positions.
    pub idx_pooled: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum BlockState {
    Gdn(GdnState),
    Attn(AttnState),
}

#[derive(Clone, Debug)]
pub struct Qwen4State {
    /// Tokens evaluated; the next one is at position `n_past`.
    pub n_past: usize,
    pub blocks: Vec<BlockState>,
    /// The last `ngram_size - 1` tokens (oldest first; fewer at the start).
    pub recent: Vec<u32>,
    /// PLE conv input of the last `(kernel - 1) * ngram_size` tokens,
    /// `[token][hc * n_embd]`, oldest first (zeros before the start).
    pub ple_hist: Vec<f32>,
    /// Round cached rows (K, V, raw and pooled indexer keys) to f16 as they
    /// are stored, as upstream's default cache does. Off = the f32 specification.
    pub f16_cache: bool,
}

impl Qwen4State {
    pub fn new(hp: &Qwen4Hparams) -> Self {
        let blocks = (0..hp.n_layer)
            .map(|il| {
                if hp.recurrent[il] {
                    let d = hp.gdn_head_dim();
                    BlockState::Gdn(GdnState {
                        conv: vec![0.0; hp.gdn_conv_dim() * (hp.ssm_d_conv - 1)],
                        s: vec![0.0; hp.gdn_v_heads() * d * d],
                    })
                } else {
                    BlockState::Attn(AttnState::default())
                }
            })
            .collect();
        let ple_hist = hp.ple.as_ref().map_or(Vec::new(), |p| vec![0.0; p.conv_hist() * hp.hc_dim()]);
        Qwen4State { n_past: 0, blocks, recent: Vec::new(), ple_hist, f16_cache: false }
    }

    /// Bytes of state that do not grow with the sequence (f32).
    pub fn fixed_bytes(&self) -> usize {
        let per: usize = self
            .blocks
            .iter()
            .map(|b| match b {
                BlockState::Gdn(g) => g.conv.len() + g.s.len(),
                BlockState::Attn(_) => 0,
            })
            .sum();
        4 * (per + self.ple_hist.len()) + 4 * self.recent.len()
    }

    /// Bytes of state that grow with the sequence (f32).
    pub fn growing_bytes(&self) -> usize {
        4 * self
            .blocks
            .iter()
            .map(|b| match b {
                BlockState::Attn(a) => a.k.len() + a.v.len() + a.idx_raw.len() + a.idx_pooled.len(),
                BlockState::Gdn(_) => 0,
            })
            .sum::<usize>()
    }
}
