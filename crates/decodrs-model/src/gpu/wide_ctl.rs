//! Wide mode's entry points: entering and leaving it, the chained draft
//! steps, the pass, accept and reject. See [`super::wide`].

use decodrs_api::Logits;
use decodrs_gpu::Backend;

use super::draft::HSrc;
use super::wide::MAX_DRAFTS;
use super::{DevResult, GpuModel};

impl<B: Backend> GpuModel<B> {
    /// Whether the wide pass can run: buffers allocated, a draft head, and
    /// gate matrices laid out for one launch.
    pub fn wide_drafts(&self) -> usize {
        if self.wide.is_some() && self.mtp.is_some() && self.dec.enabled {
            MAX_DRAFTS
        } else {
            0
        }
    }

    /// Enter wide mode from the state at rest.
    fn enter_wide(&mut self) -> DevResult<()> {
        if self.wide.as_ref().is_some_and(|w| w.active) {
            return Ok(());
        }
        self.flush()?;
        let bytes = self.plan.state;
        let state = self.state;
        let w = self.wide.as_mut().expect("caller checked");
        if w.stale1 {
            self.be.copy(state.into(), w.state1.into(), bytes)?;
            w.stale1 = false;
        }
        w.active = true;
        w.pass_p0 = None;
        w.pending.clear();
        w.base = 0;
        w.lag = 0;
        Ok(())
    }

    /// Back to the state at rest: reject what is pending, fold the accepted
    /// drafts on both replicas, write their draft-head rows, park the last
    /// hidden state. A no-op outside wide mode.
    pub(super) fn leave_wide(&mut self) -> DevResult<()> {
        if !self.wide.as_ref().is_some_and(|w| w.active) {
            return Ok(());
        }
        self.wide_reject();
        self.wide_fold()?;
        let w = self.wide.as_mut().unwrap();
        w.active = false;
        let (p0, hfin, h_row, ms) = (w.pass_p0.take(), w.hfin, w.h_row, w.ms);
        if let Some(p0) = p0 {
            let (np, e) = (self.n_past, self.hp.n_embd);
            if let Some(rows) = self.mtp.as_ref().map(|m| m.rows) {
                if rows < np {
                    if rows != p0 + 1 {
                        return Err(decodrs_gpu::Error::Shape(format!("draft head KV cache has {rows} rows, wide pass started at {p0}")));
                    }
                    let toks = self.history[p0 + 1..np].to_vec();
                    self.mtp_rows(&toks, p0 + 1, hfin, &ms, false, false)?;
                    let m = self.mtp.as_mut().unwrap();
                    m.rows = np;
                    m.ahead = None;
                }
                let dst = self.h_last_state();
                self.be.copy(hfin.add_f32(h_row * e), dst, e * 4)?;
            }
            self.dec.h_src = HSrc::State;
        }
        Ok(())
    }

    /// Up to `n` chained drafts for the tokens after `token` (which is about
    /// to be evaluated at `n_past`): the head's own hidden state stands in
    /// for the trunk's from the second step on, as in the original.
    pub(super) fn wide_draft(&mut self, token: u32, n: usize) -> Result<Vec<u32>, String> {
        if self.wide_drafts() == 0 {
            return Ok(Vec::new());
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        self.check_token(token)?;
        let n = n.min(MAX_DRAFTS).min(self.opts.n_ctx.saturating_sub(self.n_past + 1));
        if n == 0 {
            return Ok(Vec::new());
        }
        let run = |m: &mut Self| -> DevResult<Vec<u32>> {
            m.enter_wide()?;
            m.wide_reject();
            // the head's KV row at n_past is about to be (re)written for `token`
            m.check_snapshots(&[token]);
            let (np, nv) = (m.n_past, m.hp.n_vocab);
            let w = m.wide.as_ref().unwrap();
            let ms = w.ms;
            // rows of the drafts accepted in the last pass, then `token`'s
            let (mut toks, p_first, h) = match w.pass_p0 {
                Some(p0) => (m.history[p0 + 1..np].to_vec(), p0 + 1, w.hfin),
                None => (Vec::new(), np, m.h_last_state()),
            };
            toks.push(token);
            m.mtp_rows(&toks, p_first, h, &ms, true, true)?;
            let head = m.mtp.as_mut().unwrap();
            head.rows = np + 1;
            head.ahead = Some(token);
            let mut drafts = vec![m.be.argmax(m.dec.logits, nv)?];
            while drafts.len() < n {
                let (g, h) = (*drafts.last().unwrap(), m.dec.h);
                m.mtp_rows(&[g], np + drafts.len(), h, &ms, true, true)?;
                drafts.push(m.be.argmax(m.dec.logits, nv)?);
            }
            Ok(drafts)
        };
        run(self).map_err(|e| {
            self.poisoned = true;
            e.to_string()
        })
    }

    /// Evaluate `token` and the chain `drafts` (from [`wide_draft`] for this
    /// token) in one pass; the logits after `token`.
    ///
    /// [`wide_draft`]: Self::wide_draft
    pub(super) fn wide_eval(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        let ready = self.wide.as_ref().is_some_and(|w| w.active) && self.mtp.as_ref().is_some_and(|m| m.rows == self.n_past + 1 && m.ahead == Some(token));
        if !ready || drafts.is_empty() || drafts.len() > MAX_DRAFTS {
            return Err("wide pass: no draft step ran for this token".into());
        }
        self.check_token(token)?;
        drafts.iter().try_for_each(|d| self.check_token(*d))?;
        if self.n_past + 1 + drafts.len() > self.opts.n_ctx {
            return Err(format!("context overflow: {} tokens at position {} exceed n_ctx {}", 1 + drafts.len(), self.n_past, self.opts.n_ctx));
        }
        self.wide_reject();
        self.check_snapshots(&[token]);
        self.mtp.as_mut().unwrap().ahead = None;
        let mut toks = vec![token];
        toks.extend_from_slice(drafts);
        let run = |m: &mut Self| -> DevResult<()> {
            m.wide_ring_room()?;
            let w = m.wide.as_mut().unwrap();
            if w.lag >= 2 {
                // the other replica verified the last accepted token
                w.lead ^= 1;
            }
            m.forward_wide(&toks)
        };
        if let Err(e) = run(self) {
            self.poisoned = true;
            return Err(e.to_string());
        }
        let w = self.wide.as_mut().unwrap();
        // the first token is folded: the unfolded rows start behind it
        w.base += w.lag + 1;
        w.lag = 0;
        w.pending = drafts.to_vec();
        w.pass_p0 = Some(self.n_past);
        w.h_row = 0;
        let v = w.logits;
        self.n_past += 1;
        self.history.push(token);
        self.download_logits_at(v, k)
    }

    /// Commit the next pending draft; the logits after it.
    pub(super) fn wide_accept(&mut self, k: usize) -> Result<Logits, String> {
        let w = self.wide.as_mut().expect("caller checked");
        if w.pending.is_empty() {
            return Err("no speculative token is pending".into());
        }
        let draft = w.pending.remove(0);
        w.lag += 1;
        w.h_row += 1;
        let v = w.logits.add_f32(w.h_row * self.hp.n_vocab);
        self.check_snapshots(&[draft]);
        self.n_past += 1;
        self.history.push(draft);
        self.download_logits_at(v, k)
    }

    /// Drop the pending drafts: their KV rows are dirt until evaluated again.
    pub(super) fn wide_reject(&mut self) {
        let Some(w) = self.wide.as_mut() else { return };
        for i in 0..w.pending.len() {
            if !self.dec.dirty_rows.contains(&(self.n_past + i)) {
                self.dec.dirty_rows.push(self.n_past + i);
            }
        }
        w.pending.clear();
    }

    /// True while drafts of a wide pass await accept or reject.
    pub(super) fn wide_pending(&self) -> bool {
        self.wide.as_ref().is_some_and(|w| !w.pending.is_empty())
    }
}
