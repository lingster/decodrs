//! What one sequence carries between tokens: per cache slot (layer visit),
//! the key/value cache and the short-convolution history. Nothing else is
//! recurrent: the attention residuals and the loop messages mix states of
//! the same token only.

use super::hparams::InklingHparams;

/// The state of one cache slot.
#[derive(Clone, Debug)]
pub struct SlotState {
    /// Keys `[len][n_head_kv][head_dim]` of positions `first..first + len`
    /// (post-conv, post-clip: exactly what attention reads).
    pub k: Vec<f32>,
    /// Values, same layout (post-conv, post-RMS-norm).
    pub v: Vec<f32>,
    /// Position of the first cached row. Sliding slots drop rows that can
    /// no longer be seen, so `first` advances; full-attention slots keep 0.
    pub first: usize,
    /// Raw inputs of the last `n_conv - 1` positions, `[channels][n_conv - 1]`,
    /// channels = K (1024) | V (1024) | attention output (2304) | FFN output (2304).
    pub conv: Vec<f32>,
}

/// The whole state of one sequence. `Clone` is a snapshot.
#[derive(Clone, Debug)]
pub struct InklingState {
    /// Tokens evaluated so far; the next token is at position `n_past`.
    pub n_past: usize,
    /// Indexed by cache slot (see [`InklingHparams::slot_of`]).
    pub slots: Vec<SlotState>,
}

/// Channel offsets inside a slot's conv history.
pub struct ConvOffsets {
    pub k: usize,
    pub v: usize,
    pub attn: usize,
    pub ffn: usize,
}

impl ConvOffsets {
    pub fn new(hp: &InklingHparams) -> Self {
        let kv = hp.n_embd_kv();
        ConvOffsets { k: 0, v: kv, attn: 2 * kv, ffn: 2 * kv + hp.n_embd }
    }
}

impl SlotState {
    /// Mutable history of `channels` channels starting at channel `offset`.
    pub fn hist(&mut self, offset: usize, channels: usize, n_conv: usize) -> &mut [f32] {
        let h = n_conv - 1;
        &mut self.conv[offset * h..(offset + channels) * h]
    }

    /// Rows cached.
    pub fn len(&self, width: usize) -> usize {
        self.k.len() / width
    }

    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }

    /// Drop rows before position `keep_from`.
    pub fn trim_before(&mut self, keep_from: usize, width: usize) {
        if keep_from <= self.first {
            return;
        }
        let drop = (keep_from - self.first).min(self.len(width));
        self.k.drain(..drop * width);
        self.v.drain(..drop * width);
        self.first += drop;
    }
}

impl InklingState {
    pub fn new(hp: &InklingHparams) -> Self {
        let slot = SlotState {
            k: Vec::new(),
            v: Vec::new(),
            first: 0,
            conv: vec![0.0; hp.n_conv_channels() * (hp.n_conv - 1)],
        };
        InklingState { n_past: 0, slots: vec![slot; hp.n_slot()] }
    }

    /// Bytes held (f32), for reporting snapshot costs.
    pub fn bytes(&self) -> usize {
        self.slots.iter().map(|s| 4 * (s.k.len() + s.v.len() + s.conv.len())).sum()
    }

    /// After an eval: sliding slots keep only the `n_swa - 1` rows the next
    /// token can still see (distances `1..n_swa`).
    pub fn trim_windows(&mut self, hp: &InklingHparams) {
        let keep_from = (self.n_past + 1).saturating_sub(hp.n_swa);
        let width = hp.n_embd_kv();
        for (slot, s) in self.slots.iter_mut().enumerate() {
            if hp.is_swa(hp.slot_phys(slot)) {
                s.trim_before(keep_from, width);
            }
        }
    }
}
