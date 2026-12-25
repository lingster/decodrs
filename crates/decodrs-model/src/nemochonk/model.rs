//! CPU [`Forward`] implementation for `nemochonk`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use decodrs_api::{Forward, SnapshotId};
use decodrs_gguf::GgufFile;

use super::forward::{forward_cpu, NemoChonkState};
use super::hparams::NemoChonkHparams;
use super::weights::NemoChonkWeights;
use crate::hparams::ModelError;

pub struct NemoChonkModel {
    hp: NemoChonkHparams,
    w: NemoChonkWeights,
    st: NemoChonkState,
    n_ctx: usize,
    snaps: HashMap<SnapshotId, NemoChonkState>,
    next_id: SnapshotId,
}

impl NemoChonkModel {
    pub fn load(path: impl AsRef<Path>, n_ctx: usize) -> Result<Self, ModelError> {
        let g = Arc::new(GgufFile::open(path.as_ref())?);
        let hp = NemoChonkHparams::from_gguf(&g)?;
        let w = NemoChonkWeights::load(&g, &hp)?;
        Ok(Self::new(hp, w, n_ctx))
    }

    pub fn new(hp: NemoChonkHparams, w: NemoChonkWeights, n_ctx: usize) -> Self {
        let st = NemoChonkState::new(&hp);
        NemoChonkModel {
            hp,
            w,
            st,
            n_ctx,
            snaps: HashMap::new(),
            next_id: 1,
        }
    }

    pub fn hparams(&self) -> &NemoChonkHparams {
        &self.hp
    }
}

impl Forward for NemoChonkModel {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn n_vocab(&self) -> usize {
        self.hp.n_vocab
    }

    fn n_past(&self) -> usize {
        self.st.n_past
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("eval: empty batch".into());
        }
        if self.st.n_past + tokens.len() > self.n_ctx {
            return Err(format!(
                "eval: {} + {} tokens exceeds n_ctx {}",
                self.st.n_past,
                tokens.len(),
                self.n_ctx
            ));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.hp.n_vocab) {
            return Err(format!("eval: token id {t} out of range"));
        }
        Ok(forward_cpu(&self.hp, &self.w, &mut self.st, tokens))
    }

    fn reset(&mut self) {
        self.st.reset();
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.snaps.insert(id, self.st.clone());
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        let snap = self
            .snaps
            .get(&id)
            .ok_or_else(|| format!("restore: unknown snapshot {id}"))?;
        self.st = snap.clone();
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }

    fn max_drafts(&self) -> usize {
        0
    }
}
