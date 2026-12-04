//! The `qwen4exp` CPU reference: load the shards, evaluate tokens.
//!
//! Per token, in order (`docs/qwen4exp-architecture.md`):
//! ```text
//! res = hc copies of token_embd[tok]                         [hc][n_embd]
//! for block il:
//!     if il == PLE layer: res = ple_block(res, ngram_embedding(window))
//!     (cur, inj) = hc_mix(res, hc_attn);  res = combine(res, mixer(cur), inj)   mixer = gdn | attention
//!     (cur, inj) = hc_mix(res, hc_ffn);   res = combine(res, moe(cur), inj)
//! logits = output(hc_mix(res, output_hc).cur)
//! ```

use std::path::Path;

use crate::hparams::ModelError;
use crate::inkling::{TraceItem, Tracer};

use super::attn::attn_block;
use super::gdn::gdn_block;
use super::hc::{hc_combine, hc_init, hc_mix};
use super::hparams::Qwen4Hparams;
use super::moe::moe;
use super::ple;
use super::split::Shards;
use super::state::{BlockState, Qwen4State};
use super::weights::{Mixer, Qwen4Weights};

/// Tokens per chunk of a prompt (bounds the activations, not the result).
pub const CHUNK: usize = 512;

pub struct Qwen4Model {
    hp: Qwen4Hparams,
    w: Qwen4Weights,
    shards: Shards,
}

impl Qwen4Model {
    /// Load from the first shard of the GGUF (the others are found by name).
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let shards = Shards::open(path.as_ref())?;
        let hp = Qwen4Hparams::from_gguf(shards.meta())?;
        let w = Qwen4Weights::load(&shards, &hp)?;
        Ok(Qwen4Model { hp, w, shards })
    }

    pub fn hparams(&self) -> &Qwen4Hparams {
        &self.hp
    }

    pub fn weights(&self) -> &Qwen4Weights {
        &self.w
    }

    pub fn shards(&self) -> &Shards {
        &self.shards
    }

    pub fn new_state(&self) -> Qwen4State {
        Qwen4State::new(&self.hp)
    }

    /// Evaluate `tokens` after `state` and return the last token's logits.
    pub fn eval(&self, state: &mut Qwen4State, tokens: &[u32]) -> Vec<f32> {
        self.eval_traced(state, tokens, None)
    }

    /// [`eval`](Self::eval) with a callback for the checkpoints of every chunk.
    pub fn eval_traced(&self, state: &mut Qwen4State, tokens: &[u32], cb: Option<&mut dyn FnMut(TraceItem<'_>)>) -> Vec<f32> {
        assert!(!tokens.is_empty(), "eval: no tokens");
        let mut tr = Tracer::new(cb);
        let mut last = Vec::new();
        for chunk in tokens.chunks(CHUNK) {
            last = self.eval_chunk(state, chunk, &mut tr);
        }
        let logits = self.logits(&last);
        tr.at(None, 1).emit("result_output", &logits);
        logits
    }

    /// The streams `[hc][n_embd]` after the last block, for the chunk's last token.
    fn eval_chunk(&self, st: &mut Qwen4State, tokens: &[u32], tr: &mut Tracer<'_>) -> Vec<f32> {
        let (hp, n) = (&self.hp, tokens.len());
        let pos0 = st.n_past;
        let mut emb = vec![0.0f32; n * hp.n_embd];
        for (t, e) in emb.chunks_exact_mut(hp.n_embd).enumerate() {
            self.w.token_embd.decode_row(tokens[t] as usize, e);
        }
        tr.at(None, n).emit("model.input_embed", &emb);
        let ple_emb = match (&hp.ple, &self.w.ple_table) {
            (Some(p), Some(table)) => {
                let e = ple::embed(p, table, &st.recent, tokens);
                tr.emit("ple_embd", &e);
                Some(e)
            }
            _ => None,
        };
        let mut res = hc_init(hp, &emb);
        for (il, bw) in self.w.blocks.iter().enumerate() {
            tr.at(Some(il), n);
            if let (Some(pw), Some(e)) = (&bw.ple, &ple_emb) {
                ple::ple_block(hp, pw, e, &mut res, &mut st.ple_hist);
                tr.emit("ple_out", &res);
            }
            let mix = hc_mix(hp, &bw.hc_attn, &res, n);
            tr.emit("hc_mixed_attn", &mix.cur);
            let f16 = st.f16_cache;
            let out = match (&bw.mixer, &mut st.blocks[il]) {
                (Mixer::Gdn(w), BlockState::Gdn(s)) => gdn_block(hp, w, &mix.cur, n, s),
                (Mixer::Attn(w), BlockState::Attn(s)) => attn_block(hp, w, &mix.cur, n, pos0, s, f16, tr),
                _ => panic!("state block {il} does not match the model"),
            };
            tr.emit("attn_out", &out);
            hc_combine(hp, &mut res, &out, &mix.inject);
            let mix = hc_mix(hp, &bw.hc_ffn, &res, n);
            tr.emit("hc_mixed_ffn", &mix.cur);
            let out = moe(hp, &bw.moe, &mix.cur, n);
            tr.emit("ffn_out", &out);
            hc_combine(hp, &mut res, &out, &mix.inject);
            tr.emit("l_last", &res);
        }
        st.n_past += n;
        if let Some(p) = &hp.ple {
            let keep = p.ngram_size - 1;
            st.recent.extend_from_slice(tokens);
            let drop = st.recent.len().saturating_sub(keep);
            st.recent.drain(..drop);
        }
        res[(n - 1) * hp.hc_dim()..].to_vec()
    }

    /// Logits of one token's final streams `[hc][n_embd]`.
    pub fn logits(&self, streams: &[f32]) -> Vec<f32> {
        let head = hc_mix(&self.hp, &self.w.hc_head, streams, 1);
        self.w.output.matmul(&head.cur, 1)
    }
}
