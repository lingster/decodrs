//! [`Suppress`]: a [`Forward`] adapter that sets the logits of the vocab's
//! `tokenizer.ggml.suppress_tokens` to `-inf`, so they are never sampled.
//!
//! llama.cpp reads that key into `llama_vocab::get_suppress_tokens()` and
//! puts a `-INFINITY` logit bias on those ids at the head of every sampler
//! chain (`common/sampling.cpp`). Gemma 4 lists `<image|>` and `<audio|>`
//! (258882, 258883), and `<image|>` is the model's own top token after e.g.
//! `<bos>Hello`; without this the server would generate it where the
//! reference does not. Files without the key (Ternary-Bonsai-2) are not
//! wrapped at all.

use bonsai_api::{Forward, Logits, SnapshotId};

pub struct Suppress {
    inner: Box<dyn Forward>,
    /// Sorted, unique.
    ids: Vec<u32>,
}

impl Suppress {
    /// Wrap `inner`; ids `>= n_vocab` are dropped (as llama.cpp does).
    pub fn new(inner: Box<dyn Forward>, mut ids: Vec<u32>) -> Self {
        let n = inner.n_vocab();
        ids.retain(|&t| (t as usize) < n);
        ids.sort_unstable();
        ids.dedup();
        Self { inner, ids }
    }

    /// `inner`, wrapped only if there is something to suppress.
    pub fn wrap(inner: Box<dyn Forward>, ids: Vec<u32>) -> Box<dyn Forward> {
        let s = Self::new(inner, ids);
        if s.ids.is_empty() {
            s.inner
        } else {
            Box::new(s)
        }
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    fn dense(&self, mut l: Vec<f32>) -> Vec<f32> {
        for &t in &self.ids {
            if let Some(x) = l.get_mut(t as usize) {
                *x = f32::NEG_INFINITY;
            }
        }
        l
    }

    fn logits(&self, l: Logits) -> Logits {
        match l {
            Logits::Dense(v) => Logits::Dense(self.dense(v)),
            Logits::Sparse(mut v) => {
                v.retain(|(t, _)| self.ids.binary_search(t).is_err());
                Logits::Sparse(v)
            }
        }
    }

    /// Ask for `k` more than the caller needs: the `k + n` best contain the
    /// `k` best that are not suppressed.
    fn k(&self, k: usize) -> usize {
        if k == 0 {
            0
        } else {
            k + self.ids.len()
        }
    }
}

impl Forward for Suppress {
    fn n_ctx(&self) -> usize {
        self.inner.n_ctx()
    }
    fn n_vocab(&self) -> usize {
        self.inner.n_vocab()
    }
    fn n_past(&self) -> usize {
        self.inner.n_past()
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.inner.eval(tokens).map(|l| self.dense(l))
    }
    fn reset(&mut self) {
        self.inner.reset()
    }
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        self.inner.snapshot()
    }
    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        self.inner.restore(id)
    }
    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.inner.drop_snapshot(id)
    }
    fn draft(&mut self, token: u32) -> Result<Option<u32>, String> {
        self.inner.draft(token)
    }
    fn eval_draft(&mut self, token: u32, draft: u32) -> Result<Vec<f32>, String> {
        self.inner.eval_draft(token, draft).map(|l| self.dense(l))
    }
    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        self.inner.accept_draft().map(|l| self.dense(l))
    }
    fn reject_draft(&mut self) {
        self.inner.reject_draft()
    }
    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        let k = self.k(k);
        self.inner.eval_k(tokens, k).map(|l| self.logits(l))
    }
    fn eval_draft_k(&mut self, token: u32, draft: u32, k: usize) -> Result<Logits, String> {
        let k = self.k(k);
        self.inner
            .eval_draft_k(token, draft, k)
            .map(|l| self.logits(l))
    }
    fn accept_draft_k(&mut self, k: usize) -> Result<Logits, String> {
        let k = self.k(k);
        self.inner.accept_draft_k(k).map(|l| self.logits(l))
    }
}
