//! Opening, checkpointing, forking and closing sequences, and the checks of
//! a pass's entries: the Inkling contract (`decodrs_sched::BatchForward`).
//! A state slot also carries, on the host, the last `ngram_size - 1`
//! tokens of the sequence it was saved from (the n-gram window).

use decodrs_gpu::q4::Qwen4Ops;

use super::{Q4Entry, Qwen4Batch};

pub struct SeqState {
    pub slot: u32,
    pub pos: usize,
    /// The last `ngram_size - 1` tokens (oldest first).
    pub recent: Vec<u32>,
}

impl<B: Qwen4Ops> Qwen4Batch<B> {
    /// Open `seq` at `pos` with its state in `slot`: copied from slot `from`
    /// (a checkpoint taken at exactly `pos`), or empty (`pos == 0`).
    pub fn seq_open(&mut self, seq: u32, slot: u32, from: Option<u32>, pos: usize) -> Result<(), String> {
        if self.seqs.contains_key(&seq) {
            return Err(format!("qwen4 batch: sequence {seq} is already open"));
        }
        let dst = self.pool.slot(slot)?;
        let recent = match from {
            Some(f) => {
                let src = self.pool.slot(f)?;
                self.pool.copy_units(&mut self.be, &self.lay, &src, &dst)?;
                self.recent.get(&f).cloned().unwrap_or_default()
            }
            None if pos == 0 => {
                self.pool.zero_units(&mut self.be, &self.lay, &dst)?;
                Vec::new()
            }
            None => return Err(format!("qwen4 batch: sequence {seq} opens at {pos} without a saved state")),
        };
        self.seqs.insert(seq, SeqState { slot, pos, recent });
        Ok(())
    }

    /// Close `seq`; its slot keeps its state at its final position.
    pub fn seq_close(&mut self, seq: u32) {
        if let Some(s) = self.seqs.remove(&seq) {
            self.recent.insert(s.slot, s.recent);
        }
    }

    /// Copy the state of `seq` into slot `dst` (a checkpoint at its position).
    pub fn save_state(&mut self, seq: u32, dst: u32) -> Result<(), String> {
        let s = self.seqs.get(&seq).ok_or_else(|| format!("qwen4 batch: sequence {seq} is not open"))?;
        let (slot, recent) = (s.slot, s.recent.clone());
        let (s, d) = (self.pool.slot(slot)?, self.pool.slot(dst)?);
        self.pool.copy_units(&mut self.be, &self.lay, &s, &d)?;
        self.recent.insert(dst, recent);
        Ok(())
    }

    /// Copy page `src` into page `dst` (a fork's partly filled last page).
    pub fn copy_page(&mut self, src: u32, dst: u32) -> Result<(), String> {
        let (s, d) = (self.pool.page(src)?, self.pool.page(dst)?);
        self.pool.copy_units(&mut self.be, &self.lay, &[s], &[d])
    }

    /// Pages and slots no longer used by the caller.
    pub fn release(&mut self, pages: &[u32], slots: &[u32]) {
        self.pool.release(pages, slots);
        for s in slots {
            self.recent.remove(s);
        }
    }

    pub(super) fn check(&self, entries: &[Q4Entry]) -> Result<(), String> {
        let lay = &self.lay;
        let rows: usize = entries.iter().map(|e| e.tokens.len()).sum();
        if entries.len() > lay.max_seqs || rows > lay.max_rows {
            return Err(format!("qwen4 batch: {} entries / {rows} rows exceed {} / {}", entries.len(), lay.max_seqs, lay.max_rows));
        }
        let logit_rows = entries.iter().filter(|e| e.logits.is_some()).count();
        if logit_rows > self.arena.logit_rows {
            return Err(format!("qwen4 batch: {logit_rows} entries want logits, at most {}", self.arena.logit_rows));
        }
        for (i, e) in entries.iter().enumerate() {
            let s = self.seqs.get(&e.seq).ok_or_else(|| format!("qwen4 batch: sequence {} is not open", e.seq))?;
            let end = e.pos + e.tokens.len();
            if s.pos != e.pos || e.tokens.is_empty() || e.tokens.len() > lay.max_seq_rows || end > lay.n_ctx {
                return Err(format!("qwen4 batch: entry of sequence {} at {} (+{}) (sequence at {}, at most {} rows, context {})", e.seq, e.pos, e.tokens.len(), s.pos, lay.max_seq_rows, lay.n_ctx));
            }
            if e.pages.len() * lay.page_rows < end || entries[..i].iter().any(|o| o.seq == e.seq) {
                return Err(format!("qwen4 batch: sequence {}: pages short of position {end}, or listed twice", e.seq));
            }
            if e.tokens.iter().any(|&t| t as usize >= self.hparams().n_vocab) {
                return Err(format!("qwen4 batch: sequence {}: token id out of range", e.seq));
            }
        }
        Ok(())
    }

    /// After a pass: the sequence is `tokens` further on.
    pub(super) fn advance(&mut self, seq: u32, tokens: &[u32]) {
        let keep = self.hparams().ple.as_ref().map_or(0, |p| p.ngram_size - 1);
        let s = self.seqs.get_mut(&seq).expect("checked");
        s.pos += tokens.len();
        s.recent.extend_from_slice(tokens);
        let drop = s.recent.len().saturating_sub(keep);
        s.recent.drain(..drop);
    }
}
