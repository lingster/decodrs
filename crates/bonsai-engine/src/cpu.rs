//! [`Forward`] adapter over the CPU reference model (`bonsai_model::CpuModel`).
//! Snapshots are clones of the whole [`CpuState`] (KV cache included).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use bonsai_api::{Forward, SnapshotId};
use bonsai_model::{CpuModel, CpuState};

pub struct CpuForward {
    model: Arc<CpuModel>,
    state: CpuState,
    n_ctx: usize,
    snaps: HashMap<SnapshotId, CpuState>,
    next_id: SnapshotId,
}

impl CpuForward {
    pub fn new(model: Arc<CpuModel>, n_ctx: usize) -> Self {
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
        let model = CpuModel::load(path.as_ref())
            .map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Ok(Self::new(Arc::new(model), n_ctx))
    }

    pub fn model(&self) -> &Arc<CpuModel> {
        &self.model
    }
}

impl Forward for CpuForward {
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

/// The CPU forward pass for the GGUF at `path`, picked by its
/// `general.architecture`: [`CpuForward`] for `qwen35`,
/// [`bonsai_model::gemma4::Gemma4Forward`] for `gemma4`.
pub fn load_cpu_forward(path: impl AsRef<Path>, n_ctx: usize) -> Result<Box<dyn Forward>, String> {
    let path = path.as_ref();
    let g = bonsai_gguf::GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let arch = g
        .meta_str("general.architecture")
        .ok_or_else(|| format!("{}: no general.architecture key", path.display()))?
        .to_string();
    drop(g);
    match arch.as_str() {
        "qwen35" => Ok(Box::new(CpuForward::load(path, n_ctx)?)),
        "gemma4" => Ok(Box::new(bonsai_model::gemma4::Gemma4Forward::load(path, n_ctx)?)),
        other => Err(format!(
            "{}: unsupported architecture '{other}' (supported: {})",
            path.display(),
            bonsai_model::ModelHparams::ARCHITECTURES.join(", ")
        )),
    }
}
