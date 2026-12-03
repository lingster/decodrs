//! [`Forward`] over the CPU reference: one sequence, snapshots are clones
//! of its whole [`InklingState`].
//!
//! The model has short convolutions with state, so like `qwen35` it cannot
//! be truncated to an arbitrary position without a saved state there; see
//! `docs/inkling2-architecture.md`, "State".

use std::collections::HashMap;
use std::sync::Arc;

use decodrs_api::{Forward, SnapshotId};

use super::model::InklingModel;
use super::state::InklingState;

pub struct InklingForward {
    model: Arc<InklingModel>,
    state: InklingState,
    n_ctx: usize,
    snaps: HashMap<SnapshotId, InklingState>,
    next_id: SnapshotId,
}

impl InklingForward {
    pub fn new(model: Arc<InklingModel>, n_ctx: usize) -> Self {
        let state = model.new_state();
        InklingForward { model, state, n_ctx, snaps: HashMap::new(), next_id: 1 }
    }

    pub fn model(&self) -> &Arc<InklingModel> {
        &self.model
    }

    pub fn state(&self) -> &InklingState {
        &self.state
    }
}

impl Forward for InklingForward {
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
            return Err(format!("eval: {} + {} tokens exceeds n_ctx {}", self.state.n_past, tokens.len(), self.n_ctx));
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
        let s = self.snaps.get(&id).ok_or_else(|| format!("restore: unknown snapshot {id}"))?;
        self.state = s.clone();
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }
}
