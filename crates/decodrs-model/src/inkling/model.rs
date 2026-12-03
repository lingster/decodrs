//! The forward pass: embedding, prelude, looped core, coda, output
//! (upstream `llama_model_inkling2_loop::graph` and `inkling2::graph`).

use std::path::Path;
use std::sync::Arc;

use decodrs_gguf::GgufFile;

use super::attention::attention;
use super::conv::convolve;
use super::hparams::InklingHparams;
use super::kernels::{add_inplace, softcap};
use super::mix::{column, control, mix};
use super::moe::moe;
use super::state::{ConvOffsets, InklingState};
use super::weights::{AttnNorm, LoopWeights, Weights, CTRL_FFN, N_CTRL};
use super::{Numerics, TraceItem, Tracer};
use crate::hparams::ModelError;
use crate::ops::rms_norm;

/// Tokens evaluated together. Longer calls are split into chunks of this
/// size, which keeps the activations cache-resident; the result does not
/// depend on it beyond float rounding.
pub const CHUNK: usize = 128;

pub struct InklingModel {
    hp: InklingHparams,
    w: Weights,
    gguf: Arc<GgufFile>,
    numerics: Numerics,
}

impl InklingModel {
    /// Load with [`Numerics::Exact`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        Self::load_with(path, Numerics::Exact)
    }

    pub fn load_with(path: impl AsRef<Path>, numerics: Numerics) -> Result<Self, ModelError> {
        let gguf = Arc::new(GgufFile::open(path.as_ref())?);
        let hp = InklingHparams::from_gguf(&gguf)?;
        let w = Weights::load(&gguf, &hp, numerics == Numerics::GgmlCpu)?;
        Ok(InklingModel { hp, w, gguf, numerics })
    }

    pub fn numerics(&self) -> Numerics {
        self.numerics
    }

    pub fn hparams(&self) -> &InklingHparams {
        &self.hp
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn new_state(&self) -> InklingState {
        InklingState::new(&self.hp)
    }

    /// Evaluate `tokens` at positions `state.n_past..` and return the logits
    /// (`n_vocab`, unpadded) of the last one.
    pub fn eval(&self, state: &mut InklingState, tokens: &[u32]) -> Vec<f32> {
        self.eval_traced(state, tokens, None)
    }

    /// [`eval`](Self::eval) with a callback for every checkpoint of every chunk.
    pub fn eval_traced(&self, state: &mut InklingState, tokens: &[u32], cb: Option<&mut dyn FnMut(TraceItem<'_>)>) -> Vec<f32> {
        assert!(!tokens.is_empty(), "eval: no tokens");
        let mut tr = Tracer::new(cb);
        let mut hidden = Vec::new();
        for chunk in tokens.chunks(CHUNK) {
            hidden = self.eval_chunk(state, chunk, &mut tr);
        }
        let ne = self.hp.n_embd;
        let last = &hidden[hidden.len() - ne..];
        let logits = self.logits(last);
        tr.at(None, 1).emit("result_output", &logits);
        logits
    }

    /// Logits of one final-normed hidden state: `output`, soft-cap, drop the padding.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let mut l = self.w.output.matmul(hidden, 1);
        l.truncate(self.hp.n_vocab);
        let cap = self.hp.f_final_logit_softcapping;
        if cap != 0.0 {
            l.iter_mut().for_each(|x| *x = softcap(*x, cap));
        }
        l
    }

    /// Normed embeddings `[T][n_embd]`.
    pub fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let ne = self.hp.n_embd;
        let mut x = vec![0.0f32; tokens.len() * ne];
        for (row, &t) in x.chunks_exact_mut(ne).zip(tokens) {
            self.w.tok_embd.decode_row(t as usize, row);
        }
        rms_norm(&x, &self.w.tok_norm, self.hp.f_norm_rms_eps)
    }

    /// One chunk through the network; returns the final-normed hidden states `[T][n_embd]`.
    fn eval_chunk(&self, state: &mut InklingState, tokens: &[u32], tr: &mut Tracer<'_>) -> Vec<f32> {
        let hp = &self.hp;
        let (ne, n_tok, pos0) = (hp.n_embd, tokens.len(), state.n_past);
        let (start, end) = (hp.loop_start, hp.loop_end);
        let mut cur = self.embed(tokens);
        tr.at(None, n_tok).emit("inp_embd_norm", &cur);
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut layer = |il: usize, pass: usize, cur: Vec<f32>, blocks: &mut Vec<Vec<f32>>, msg: Option<(&[f32], &LoopWeights)>| {
            let slot = hp.slot_of(il, pass);
            tr.at(Some(slot), n_tok);
            self.layer(il, &mut state.slots[slot], cur, blocks, msg, pos0, tr)
        };
        for il in 0..start {
            cur = layer(il, 0, cur, &mut blocks, None);
        }
        let (prelude, prelude_blocks) = (cur.clone(), blocks.clone());
        for pass in 0..hp.n_passes {
            let mut bank: Vec<Vec<f32>> = Vec::new();
            let mut bank_out = Vec::new();
            if pass > 0 {
                // the previous pass: its blocks after the first core block, and its output
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = std::mem::replace(&mut cur, prelude.clone());
                blocks = prelude_blocks.clone();
            }
            for il in start..end {
                if pass == 0 {
                    cur = layer(il, 0, cur, &mut blocks, None);
                    continue;
                }
                let lw = &self.w.loops[il - start];
                let msgs = mix(&refs(&bank), &bank_out, &lw.msg_query, ne);
                cur = layer(il, pass, cur, &mut blocks, Some((&msgs, lw)));
            }
        }
        for il in end..hp.n_layer {
            cur = layer(il, 0, cur, &mut blocks, None);
        }
        state.n_past += n_tok;
        state.trim_windows(hp);

        let mixed = mix(&refs(&blocks), &cur, &self.w.output_res_query, ne);
        let out = rms_norm(&mixed, &self.w.output_norm, hp.f_norm_rms_eps);
        tr.at(None, n_tok).emit("result_norm", &out);
        out
    }

    /// One layer visit (upstream `build_layer`). `msg` = the cross-pass
    /// messages `[T][N_CTRL][n_embd]` and controllers, on passes > 0.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        il: usize,
        st: &mut super::state::SlotState,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        msg: Option<(&[f32], &LoopWeights)>,
        pos0: usize,
        tr: &mut Tracer<'_>,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let lw = &self.w.layers[il];
        let ne = hp.n_embd;
        let message = |c: usize| column(msg.unwrap().0, N_CTRL, c, ne);

        // attention inputs: sliding layers mix one, full layers one each for q, k, v
        let mut inputs: [Vec<f32>; 3] = match &lw.attn_res_query {
            Some(q) => {
                let n_q = q.len() / ne;
                let mixed = mix(&refs(blocks), &cur, q, ne);
                [0, 1, 2].map(|j| column(&mixed, n_q, if lw.swa { 0 } else { j }, ne))
            }
            None => [cur.clone(), cur.clone(), cur.clone()],
        };
        if let Some((_, lp)) = msg {
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = control(inp, &message(j), &lp.ctrl[j], ne);
            }
        }
        let eps = hp.f_norm_rms_eps;
        let normed: [Vec<f32>; 3] = match &lw.attn_norm {
            AttnNorm::Shared(w) if msg.is_some() => inputs.map(|x| rms_norm(&x, w, eps)),
            AttnNorm::Shared(w) => {
                let n = rms_norm(&inputs[0], w, eps);
                [n.clone(), n.clone(), n]
            }
            AttnNorm::Separate(ws) => [0, 1, 2].map(|j| rms_norm(&inputs[j], &ws[j], eps)),
        };
        tr.emit("attn_norm", &normed[0]);
        let attn_out = attention(hp, lw, st, [&normed[0], &normed[1], &normed[2]], pos0, self.numerics, tr);

        // the first layer of each block starts a new residual stream
        let mut cur = if il.is_multiple_of(hp.attn_res_block) {
            blocks.push(cur);
            attn_out
        } else {
            let mut c = cur;
            add_inplace(&mut c, &attn_out);
            c
        };
        tr.emit("ffn_inp", &cur);

        let mut h = mix(&refs(blocks), &cur, &lw.ffn_res_query, ne);
        if let Some((_, lp)) = msg {
            h = control(&h, &message(CTRL_FFN), &lp.ctrl[CTRL_FFN], ne);
        }
        let h = rms_norm(&h, &lw.ffn_norm, eps);
        let ffn = moe(hp, lw, &h, tr);
        tr.emit("ffn_moe_out", &ffn);
        let off = ConvOffsets::new(hp);
        let ffn = convolve(&ffn, ne, &lw.ffn_post_conv, hp.n_conv, None, st.hist(off.ffn, ne, hp.n_conv));
        tr.emit("ffn_out", &ffn);
        add_inplace(&mut cur, &ffn);
        tr.emit("l_out", &cur);
        cur
    }
}

fn refs(b: &[Vec<f32>]) -> Vec<&[f32]> {
    b.iter().map(|x| x.as_slice()).collect()
}
