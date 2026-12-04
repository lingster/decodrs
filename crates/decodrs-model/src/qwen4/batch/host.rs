//! What a pass's rows start from, made on the host (spec 9): the initial
//! streams (`hc` copies of the `token_embd` row) and the n-gram embeddings
//! (16 rows of the memory-mapped table per token, hashed from the token and
//! its predecessors).

use decodrs_gpu::q4::Qwen4Ops;

use super::super::hc::hc_init;
use super::super::ple;
use super::{Q4Entry, Qwen4Batch};

impl<B: Qwen4Ops> Qwen4Batch<B> {
    /// `([R][hc][n_embd], Some([R][n_embd]) when the model has the n-gram block)`.
    pub(super) fn host_rows(&self, entries: &[Q4Entry]) -> (Vec<f32>, Option<Vec<f32>>) {
        let (hp, w) = (self.model.hparams(), self.model.weights());
        let ne = hp.n_embd;
        let rows: usize = entries.iter().map(|e| e.tokens.len()).sum();
        let mut emb = vec![0.0f32; rows * ne];
        let mut at = 0;
        for e in entries {
            for &t in e.tokens {
                w.token_embd.decode_row(t as usize, &mut emb[at * ne..(at + 1) * ne]);
                at += 1;
            }
        }
        let ngram = match (&hp.ple, &w.ple_table) {
            (Some(p), Some(table)) => Some(entries.iter().flat_map(|e| ple::embed(p, table, &self.seqs[&e.seq].recent, e.tokens)).collect()),
            _ => None,
        };
        (hc_init(hp, &emb), ngram)
    }
}
