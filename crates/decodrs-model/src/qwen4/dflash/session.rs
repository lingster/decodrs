//! Single-stream DFlash2 speculative decoding session over [`Qwen4Batch`].

use std::time::Instant;

use decodrs_api::Logits;
use decodrs_gpu::q4::Qwen4Ops;

use super::{DFlashDevice, DFlashModel};
use crate::qwen4::batch::memory::dev;
use crate::qwen4::batch::spec::{PassCapture, PassRollback};
use crate::qwen4::batch::{Q4Entry, Qwen4Batch};

const SEQ_ID: u32 = 0;
const LIVE_SLOT: u32 = 0;
const BACKUP_SLOT: u32 = 1;

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub prompt_tokens: usize,
    pub prompt_ms: f64,
    pub generated_tokens: usize,
    pub decode_ms: f64,
    pub verify_steps: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
}

impl SpecStats {
    pub fn avg_accepted_per_step(&self) -> f64 {
        if self.verify_steps == 0 {
            0.0
        } else {
            self.generated_tokens as f64 / self.verify_steps as f64
        }
    }
    pub fn accept_rate(&self) -> f64 {
        if self.draft_proposed == 0 {
            0.0
        } else {
            self.draft_accepted as f64 / self.draft_proposed as f64
        }
    }
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms <= 0.0 {
            0.0
        } else {
            self.generated_tokens as f64 / (self.decode_ms * 1e-3)
        }
    }
}

fn argmax_logits(l: &Logits) -> u32 {
    match l {
        Logits::Dense(v) => v
            .iter()
            .enumerate()
            .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i as u32, x) } else { (bi, bv) })
            .0,
        Logits::Sparse(v) => v
            .iter()
            .copied()
            .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, x)| if x > bv || (x == bv && i < bi) { (i, x) } else { (bi, bv) })
            .0,
    }
}

/// Complete single-stream DFlash2 speculative decoding engine on a [`Qwen4Batch`].
pub struct DFlashSession<B: Qwen4Ops> {
    pub target: Qwen4Batch<B>,
    pub draft_model: DFlashModel,
    pub draft: DFlashDevice,
    cap: PassCapture,
    rb: PassRollback,
    pages: Vec<u32>,
    open: bool,
}

impl<B: Qwen4Ops> DFlashSession<B> {
    pub fn new(mut target: Qwen4Batch<B>, draft_model: DFlashModel) -> Result<Self, String> {
        let hp = target.hparams().clone();
        let max_rows = target.layout().max_rows;
        let nf = draft_model.hp.capture_layers.len();
        let bs = draft_model.hp.block_size;
        let (draft, cap_buf, rb) = {
            let be = target.backend();
            let draft = DFlashDevice::upload(be, &draft_model, max_rows)?;
            let cap_buf = be.alloc(max_rows * nf * hp.n_embd * 4).map_err(dev)?;
            let rb = PassRollback::new(be, &hp, bs)?;
            (draft, cap_buf, rb)
        };
        let cap = PassCapture { layers: draft_model.hp.capture_layers.clone(), buf: cap_buf };
        Ok(Self { target, draft_model, draft, cap, rb, pages: Vec::new(), open: false })
    }

    pub fn close(&mut self) {
        if self.open {
            self.target.seq_close(SEQ_ID);
            self.target.release(&self.pages, &[LIVE_SLOT, BACKUP_SLOT]);
            self.pages.clear();
            self.open = false;
        }
    }

    fn reset_seq(&mut self) -> Result<(), String> {
        self.close();
        self.draft.reset();
        self.target.seq_open(SEQ_ID, LIVE_SLOT, None, 0)?;
        self.open = true;
        Ok(())
    }

    fn ensure_pages(&mut self, end_pos: usize) {
        let need = end_pos.div_ceil(self.target.layout().page_rows);
        while self.pages.len() < need {
            self.pages.push(self.pages.len() as u32);
        }
    }

    /// Greedy speculative generation from `prompt` up to `max_tokens` (stopping early
    /// when `stop(tok)` returns true; the stop token is not passed to `on_token`).
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        mut is_stop: impl FnMut(u32) -> bool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, SpecStats), String> {
        if prompt.is_empty() {
            return Err("dflash2: empty prompt".into());
        }
        let n_ctx = self.target.layout().n_ctx;
        if prompt.len() >= n_ctx {
            return Err(format!("dflash2: prompt {} >= n_ctx {}", prompt.len(), n_ctx));
        }
        self.reset_seq()?;
        let mut stats = SpecStats { prompt_tokens: prompt.len(), ..Default::default() };

        // 1. Prompt prefill in max_rows chunks, ingesting last `sliding_window` rows into draft KV
        let t_prefill = Instant::now();
        let max_rows = self.target.layout().max_rows;
        let win = self.draft.hp.sliding_window;
        let keep_from = prompt.len().saturating_sub(win);
        let mut pos = 0usize;
        let mut first_tok = 0u32;
        while pos < prompt.len() {
            let chunk = (prompt.len() - pos).min(max_rows);
            let is_last = pos + chunk == prompt.len();
            self.ensure_pages(pos + chunk);
            let entry = Q4Entry {
                seq: SEQ_ID,
                pos,
                tokens: &prompt[pos..pos + chunk],
                pages: &self.pages,
                logits: is_last.then_some(1),
            };
            let logits = self.target.eval_capture(entry, &mut self.cap)?;
            if pos + chunk > keep_from {
                let skip = keep_from.saturating_sub(pos);
                let n_ing = chunk - skip;
                let feat_stride = self.cap.layers.len() * self.target.hparams().n_embd;
                let aux_view = decodrs_gpu::View::from(self.cap.buf).add_f32(skip * feat_stride);
                self.draft.ingest_ctx(self.target.backend(), aux_view, n_ing, pos + skip)?;
            }
            if let Some(l) = logits {
                first_tok = argmax_logits(&l);
            }
            pos += chunk;
        }
        stats.prompt_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

        let mut out_tokens = Vec::with_capacity(max_tokens);
        if max_tokens == 0 || is_stop(first_tok) {
            return Ok((out_tokens, stats));
        }
        out_tokens.push(first_tok);
        if !on_token(first_tok) || out_tokens.len() >= max_tokens {
            stats.generated_tokens = out_tokens.len();
            return Ok((out_tokens, stats));
        }

        // 2. Speculative draft + verify loop
        let t_dec = Instant::now();
        let bs = self.draft.hp.block_size;
        let mut anchor = first_tok;
        while out_tokens.len() < max_tokens && pos + bs <= n_ctx {
            let td = Instant::now();
            // Borrow target output_head and model safely without double-borrow
            let target_head = *self.target.output_head();
            let target_model = std::sync::Arc::new(()); // dummy; access via raw ref below
            let _ = target_model;
            let drafts = {
                // Split borrow: draft_model + draft are separate fields from target
                let model_ptr = self.target.model() as *const crate::qwen4::Qwen4Model;
                // SAFETY: `self.target.model()` is Arc-backed and immutable while backend runs.
                let model_ref = unsafe { &*model_ptr };
                self.draft.draft_greedy(self.target.backend(), &self.draft_model, model_ref, &target_head, anchor)?
            };
            stats.draft_ms += td.elapsed().as_secs_f64() * 1e3;

            let mut verify_toks = Vec::with_capacity(bs);
            verify_toks.push(anchor);
            verify_toks.extend_from_slice(&drafts);
            let n_draft = drafts.len();
            stats.draft_proposed += n_draft;

            self.ensure_pages(pos + bs);
            let tv = Instant::now();
            let (logits, handle) = self.target.eval_verify(SEQ_ID, BACKUP_SLOT, pos, &verify_toks, &self.pages, 1, &mut self.cap, &mut self.rb)?;
            stats.verify_ms += tv.elapsed().as_secs_f64() * 1e3;
            stats.verify_steps += 1;

            // Check greedy prefix agreement
            let mut m = 1usize; // anchor at row 0 is always committed
            let mut next_anchor = argmax_logits(&logits[0]);
            let mut stopped = false;
            for i in 0..n_draft {
                let pred = argmax_logits(&logits[i]);
                if pred == drafts[i] {
                    if is_stop(pred) {
                        stopped = true;
                        break;
                    }
                    out_tokens.push(pred);
                    m += 1;
                    stats.draft_accepted += 1;
                    if !on_token(pred) || out_tokens.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                    next_anchor = argmax_logits(&logits[i + 1]);
                } else {
                    next_anchor = pred;
                    break;
                }
            }

            // Commit m rows (O(1) no-op if m == bs, else fast PLE+GDN replay)
            let tr = Instant::now();
            self.target.commit_verify(handle, m, &self.rb)?;
            stats.rollback_ms += tr.elapsed().as_secs_f64() * 1e3;
            // Ingest committed m rows into DFlash2 KV cache
            self.draft.ingest_ctx(self.target.backend(), self.cap.buf.into(), m, pos)?;
            pos += m;

            if stopped || out_tokens.len() >= max_tokens {
                break;
            }
            if is_stop(next_anchor) {
                break;
            }
            out_tokens.push(next_anchor);
            if !on_token(next_anchor) || out_tokens.len() >= max_tokens {
                break;
            }
            anchor = next_anchor;
        }
        // Handle tail tokens if pos + bs > n_ctx
        while out_tokens.len() < max_tokens && pos < n_ctx {
            self.ensure_pages(pos + 1);
            let entry = Q4Entry { seq: SEQ_ID, pos, tokens: &[anchor], pages: &self.pages, logits: Some(1) };
            let logits = self.target.eval(&[entry])?[0].clone().unwrap();
            pos += 1;
            let next = argmax_logits(&logits);
            if is_stop(next) {
                break;
            }
            out_tokens.push(next);
            if !on_token(next) {
                break;
            }
            anchor = next;
        }

        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        stats.generated_tokens = out_tokens.len();
        Ok((out_tokens, stats))
    }
}
