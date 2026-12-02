//! [`Forward`] over the Gemma 4 CPU reference.
//!
//! Gemma 4 has no recurrent layers, so its state is just the KV cache.
//! A snapshot is a copy of the [`Gemma4State`] (the full-layer caches and
//! the last `n_swa - 1` rows of every sliding-window cache); restoring it
//! returns to exactly that position. (A device implementation can do
//! better: the full-layer caches are append-only, so a snapshot there needs
//! only `n_past` plus the sliding-window rows that a later batch may have
//! overwritten. The contract is only "restore gives back this state".)

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use bonsai_api::{Forward, SnapshotId};

use super::cpu::{Gemma4Model, Gemma4State};

pub struct Gemma4Forward {
    model: Arc<Gemma4Model>,
    state: Gemma4State,
    n_ctx: usize,
    snaps: HashMap<SnapshotId, Gemma4State>,
    next_id: SnapshotId,
}

impl Gemma4Forward {
    pub fn new(model: Arc<Gemma4Model>, n_ctx: usize) -> Self {
        let state = model.new_state();
        Self {
            model,
            state,
            n_ctx,
            snaps: HashMap::new(),
            next_id: 1,
        }
    }

    /// Load the GGUF and wrap it.
    pub fn load(path: impl AsRef<Path>, n_ctx: usize) -> Result<Self, String> {
        let model = Gemma4Model::load(path.as_ref())
            .map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Ok(Self::new(Arc::new(model), n_ctx))
    }

    pub fn model(&self) -> &Arc<Gemma4Model> {
        &self.model
    }

    pub fn state(&self) -> &Gemma4State {
        &self.state
    }
}

impl Forward for Gemma4Forward {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn n_vocab(&self) -> usize {
        self.model.hparams().n_vocab
    }

    fn n_past(&self) -> usize {
        self.state.n_past
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("eval: empty batch".into());
        }
        if self.state.n_past + tokens.len() > self.n_ctx {
            return Err(format!(
                "eval: {} + {} tokens exceeds n_ctx {}",
                self.state.n_past,
                tokens.len(),
                self.n_ctx
            ));
        }
        let n_vocab = self.model.hparams().n_vocab as u32;
        if let Some(&t) = tokens.iter().find(|&&t| t >= n_vocab) {
            return Err(format!("eval: token id {t} out of range"));
        }
        Ok(self.model.eval(&mut self.state, tokens))
    }

    fn reset(&mut self) {
        self.state = self.model.new_state();
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.snaps.insert(id, self.state.clone());
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        let s = self
            .snaps
            .get(&id)
            .ok_or_else(|| format!("restore: unknown snapshot {id}"))?;
        self.state = s.clone();
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }
}
