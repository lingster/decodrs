//! Single-stream DFlash2 speculative decoding session over [`Qwen4Batch`].

use std::time::Instant;

use decodrs_api::Logits;
use decodrs_gpu::q4::Qwen4Ops;

use super::{DFlashDevice, DFlashModel, DraftKvSnap};
use crate::qwen4::batch::memory::dev;
use crate::qwen4::batch::spec::{PassCapture, PassRollback};
use crate::qwen4::batch::{Q4Entry, Qwen4Batch};

const SEQ_ID: u32 = 0;
const LIVE_SLOT: u32 = 0;
const BACKUP_SLOT: u32 = 1;
const CACHE_SLOT: u32 = 2;

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub prompt_tokens: usize,
    pub prompt_eval_tokens: usize,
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

struct CachedPrefix {
    tokens: Vec<u32>,
    pages: Vec<u32>,
    draft_snap: DraftKvSnap,
}

/// Complete single-stream DFlash2 speculative decoding engine on a [`Qwen4Batch`],
/// supporting both exact greedy and stochastic rejection sampling as well as
/// O(1) multi-turn prompt prefix caching.
pub struct DFlashSession<B: Qwen4Ops> {
    pub target: Qwen4Batch<B>,
    pub draft_model: DFlashModel,
    pub draft: DFlashDevice,
    cap: PassCapture,
    rb: PassRollback,
    pages: Vec<u32>,
    next_page_id: u32,
    open: bool,
    cache: Option<CachedPrefix>,
    /// Pre-allocated draft KV snapshot buffer (allocated lazily on first cache save).
    snap_buf: Option<DraftKvSnap>,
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
        let cap = PassCapture { layers: draft_model.hp.capture_layers.clone(), capture_h_nextn: false, buf: cap_buf };
        Ok(Self { target, draft_model, draft, cap, rb, pages: Vec::new(), next_page_id: 0, open: false, cache: None, snap_buf: None })
    }

    /// Release the live sequence's unshared pages and live/backup slots (preserving any cached prefix).
    pub fn close(&mut self) {
        if self.open {
            self.target.seq_close(SEQ_ID);
            let unshared: Vec<u32> = match &self.cache {
                Some(c) => self.pages.iter().copied().filter(|p| !c.pages.contains(p)).collect(),
                None => self.pages.clone(),
            };
            self.target.release(&unshared, &[LIVE_SLOT, BACKUP_SLOT]);
            self.pages.clear();
            self.open = false;
        }
    }

    /// Drop any saved multi-turn prefix cache and release its pages and state slot.
    pub fn clear_cache(&mut self) {
        if let Some(c) = self.cache.take() {
            let unshared: Vec<u32> = c.pages.into_iter().filter(|p| !self.pages.contains(p)).collect();
            self.target.release(&unshared, &[CACHE_SLOT]);
            self.snap_buf = Some(c.draft_snap);
        }
    }

    fn alloc_page_id(&mut self) -> u32 {
        let id = self.next_page_id;
        self.next_page_id = self.next_page_id.wrapping_add(1);
        id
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
            let pid = self.alloc_page_id();
            self.pages.push(pid);
        }
    }

    /// Greedy speculative generation from `prompt` up to `max_tokens` (stopping early
    /// when `stop(tok)` returns true; the stop token is not passed to `on_token`).
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        is_stop: impl FnMut(u32) -> bool,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, SpecStats), String> {
        self.generate_with_sampler(
            prompt,
            max_tokens,
            1,
            false,
            argmax_logits,
            |l, d| {
                let p = argmax_logits(l);
                (p == d, p)
            },
            is_stop,
            on_token,
        )
    }

    /// Speculative generation with pluggable sampler/verifier and optional O(1)
    /// multi-turn prompt prefix caching (`cache_prompt`).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        top_k: usize,
        cache_prompt: bool,
        mut sample_fn: impl FnMut(&Logits) -> u32,
        mut verify_fn: impl FnMut(&Logits, u32) -> (bool, u32),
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

        // Check if the cached prefix strictly prefixes `prompt` (leaving >= 1 token to evaluate for first_tok)
        let prefix_hit = cache_prompt
            && self
                .cache
                .as_ref()
                .is_some_and(|c| !c.tokens.is_empty() && c.tokens.len() < prompt.len() && prompt.starts_with(&c.tokens));

        let mut pos = 0usize;
        if prefix_hit {
            self.close();
            let c = self.cache.as_ref().unwrap();
            let cached_len = c.tokens.len();
            let page_rows = self.target.layout().page_rows;
            let full_pages = cached_len / page_rows;
            let cached_pages = c.pages.clone();
            self.target.seq_open(SEQ_ID, LIVE_SLOT, Some(CACHE_SLOT), cached_len)?;
            self.pages.clear();
            self.pages.extend_from_slice(&cached_pages[..full_pages]);
            if cached_len % page_rows != 0 {
                // Copy the partially filled last page so we never mutate the cached checkpoint's page
                let fresh = self.alloc_page_id();
                self.target.copy_page(cached_pages[full_pages], fresh)?;
                self.pages.push(fresh);
            }
            let c = self.cache.as_ref().unwrap();
            self.draft.restore_kv_snap(self.target.backend(), &c.draft_snap)?;
            self.open = true;
            pos = cached_len;
        } else {
            // Drop any non-matching cache before opening fresh so its pool units are available
            self.clear_cache();
            self.reset_seq()?;
        }

        let prompt_eval_tokens = prompt.len() - pos;
        let mut stats = SpecStats { prompt_tokens: prompt.len(), prompt_eval_tokens, ..Default::default() };

        // 1. Prompt prefill (from `pos` to `prompt.len()`) in max_rows chunks,
        //    ingesting the last `sliding_window` rows into draft KV.
        let t_prefill = Instant::now();
        let max_rows = self.target.layout().max_rows;
        let win = self.draft.hp.sliding_window;
        let keep_from = prompt.len().saturating_sub(win).max(pos);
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
                logits: is_last.then_some(top_k),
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
                first_tok = sample_fn(&l);
            }
            pos += chunk;
        }
        stats.prompt_ms = t_prefill.elapsed().as_secs_f64() * 1e3;

        let mut committed_tokens = prompt.to_vec();
        let mut out_tokens = Vec::with_capacity(max_tokens);
        if max_tokens == 0 || is_stop(first_tok) {
            if cache_prompt {
                self.save_prefix_cache(&committed_tokens);
            }
            return Ok((out_tokens, stats));
        }
        out_tokens.push(first_tok);
        if !on_token(first_tok) || out_tokens.len() >= max_tokens {
            stats.generated_tokens = out_tokens.len();
            if cache_prompt {
                self.save_prefix_cache(&committed_tokens);
            }
            return Ok((out_tokens, stats));
        }

        // 2. Speculative draft + verify loop
        let t_dec = Instant::now();
        let bs = self.draft.hp.block_size;
        let mut anchor = first_tok;
        let mut finished = false;
        while out_tokens.len() < max_tokens && pos + bs <= n_ctx {
            let td = Instant::now();
            let drafts = {
                let (be, model_ref, target_head) = self.target.dflash_parts();
                self.draft.draft_greedy(be, &self.draft_model, model_ref, &target_head, anchor)?
            };
            stats.draft_ms += td.elapsed().as_secs_f64() * 1e3;

            let mut verify_toks = Vec::with_capacity(bs);
            verify_toks.push(anchor);
            verify_toks.extend_from_slice(&drafts);
            let n_draft = drafts.len();
            stats.draft_proposed += n_draft;

            self.ensure_pages(pos + bs);
            let tv = Instant::now();
            let (logits, handle) = self.target.eval_verify(SEQ_ID, BACKUP_SLOT, pos, &verify_toks, &self.pages, top_k, &mut self.cap, &mut self.rb)?;
            stats.verify_ms += tv.elapsed().as_secs_f64() * 1e3;
            stats.verify_steps += 1;

            // Verify drafted prefix (exact greedy or exact speculative rejection sampling)
            let mut m = 1usize; // anchor at row 0 is always committed
            let mut next_anchor = 0u32;
            let mut stopped = false;
            let mut all_accepted = true;
            for i in 0..n_draft {
                let (acc, tok) = verify_fn(&logits[i], drafts[i]);
                if acc {
                    if is_stop(tok) {
                        stopped = true;
                        all_accepted = false;
                        break;
                    }
                    out_tokens.push(tok);
                    m += 1;
                    stats.draft_accepted += 1;
                    if !on_token(tok) || out_tokens.len() >= max_tokens {
                        stopped = true;
                        all_accepted = false;
                        break;
                    }
                } else {
                    next_anchor = tok;
                    all_accepted = false;
                    break;
                }
            }
            if all_accepted {
                next_anchor = sample_fn(&logits[n_draft]);
            }

            // Commit m rows (O(1) no-op if m == bs, else fast PLE+GDN replay)
            let tr = Instant::now();
            self.target.commit_verify(handle, m, &self.rb)?;
            stats.rollback_ms += tr.elapsed().as_secs_f64() * 1e3;
            // Ingest committed m rows into DFlash2 KV cache
            self.draft.ingest_ctx(self.target.backend(), self.cap.buf.into(), m, pos)?;
            committed_tokens.extend_from_slice(&verify_toks[..m]);
            pos += m;

            if stopped || out_tokens.len() >= max_tokens {
                finished = true;
                break;
            }
            if is_stop(next_anchor) {
                finished = true;
                break;
            }
            out_tokens.push(next_anchor);
            if !on_token(next_anchor) || out_tokens.len() >= max_tokens {
                finished = true;
                break;
            }
            anchor = next_anchor;
        }
        // Tail tokens, one per pass, only when the loop above ran out of room for a
        // whole block (pos + bs > n_ctx). After a stop token, a cancel or max_tokens
        // the generation is over: `anchor` is then a token that is already in the
        // sequence, and evaluating it again would generate past the end.
        while !finished && out_tokens.len() < max_tokens && pos < n_ctx {
            self.ensure_pages(pos + 1);
            let entry = Q4Entry { seq: SEQ_ID, pos, tokens: &[anchor], pages: &self.pages, logits: Some(top_k) };
            let logits = self.target.eval(&[entry])?[0].clone().unwrap();
            committed_tokens.push(anchor);
            pos += 1;
            let next = sample_fn(&logits);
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
        if cache_prompt {
            self.save_prefix_cache(&committed_tokens);
        }
        Ok((out_tokens, stats))
    }

    /// Best-effort save of the current sequence state + pages + DFlash2 KV ring into `CACHE_SLOT`.
    /// Silently skips if the pool lacks room for another state slot or snapshot allocation fails.
    fn save_prefix_cache(&mut self, committed_tokens: &[u32]) {
        if !self.open || committed_tokens.is_empty() {
            return;
        }
        let state_units = self.target.layout().units_per_slot;
        // Drop previous cache first (releasing pages not shared with the new live sequence)
        // so `CACHE_SLOT` is free and its unshared pages return to the pool.
        let old_snap = if let Some(old) = self.cache.take() {
            let unshared: Vec<u32> = old.pages.into_iter().filter(|p| !self.pages.contains(p)).collect();
            self.target.release(&unshared, &[CACHE_SLOT]);
            Some(old.draft_snap)
        } else {
            self.snap_buf.take()
        };
        if self.target.free_units() < state_units + 2 {
            self.snap_buf = old_snap;
            return;
        }
        let mut snap = match old_snap {
            Some(s) => s,
            None => match self.draft.alloc_kv_snap(self.target.backend()) {
                Ok(s) => s,
                Err(_) => return,
            },
        };
        if self.target.save_state(SEQ_ID, CACHE_SLOT).is_err() {
            self.snap_buf = Some(snap);
            return;
        }
        if self.draft.save_kv_snap(self.target.backend(), &mut snap).is_err() {
            self.target.release(&[], &[CACHE_SLOT]);
            self.snap_buf = Some(snap);
            return;
        }
        let need_pages = committed_tokens.len().div_ceil(self.target.layout().page_rows);
        self.cache = Some(CachedPrefix {
            tokens: committed_tokens.to_vec(),
            pages: self.pages[..need_pages.min(self.pages.len())].to_vec(),
            draft_snap: snap,
        });
    }
}
