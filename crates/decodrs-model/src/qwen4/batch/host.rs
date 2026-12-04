//! What a pass's rows start from, made on the host (spec 9): the initial
//! streams (`hc` copies of the `token_embd` row) and the n-gram embeddings
//! (16 rows of the memory-mapped table per token, hashed from the token and
//! its predecessors). The rows are decoded in parallel: on a cold page
//! cache each table row is a random read of the 28.8 GB shard, and many
//! reads in flight hide most of their latency.

use rayon::prelude::*;

use decodrs_gpu::q4::Qwen4Ops;

use super::super::hc::hc_init;
use super::super::model::Qwen4Model;
use super::super::ple::ngram_rows;
use super::{Q4Entry, Qwen4Batch};

impl<B: Qwen4Ops> Qwen4Batch<B> {
    /// `([R][hc][n_embd], Some([R][n_embd]) when the model has the n-gram block)`.
    pub(super) fn host_rows(&self, entries: &[Q4Entry]) -> (Vec<f32>, Option<Vec<f32>>) {
        let (hp, w) = (self.model.hparams(), self.model.weights());
        let ne = hp.n_embd;
        // (token, its predecessors nearest first) per row
        let mut rows: Vec<(u32, Vec<u32>)> = Vec::new();
        for e in entries {
            let keep = hp.ple.as_ref().map_or(0, |p| p.ngram_size - 1);
            let all: Vec<u32> = self.seqs[&e.seq].recent.iter().chain(e.tokens).copied().collect();
            let at = all.len() - e.tokens.len();
            rows.extend(e.tokens.iter().enumerate().map(|(i, &t)| (t, all[..at + i].iter().rev().take(keep).copied().collect())));
        }
        let mut emb = vec![0.0f32; rows.len() * ne];
        emb.par_chunks_mut(ne).zip(&rows).for_each(|(e, (t, _))| w.token_embd.decode_row(*t as usize, e));
        let ngram = match (&hp.ple, &w.ple_table) {
            (Some(p), Some(table)) => {
                let hd = p.head_dim;
                // one task per (row, head): a single decode row still has 16 reads in flight
                let ids: Vec<u32> = rows.iter().flat_map(|(t, prev)| ngram_rows(p, *t, prev)).collect();
                let mut out = vec![0.0f32; rows.len() * ne];
                out.par_chunks_mut(hd).zip(&ids).for_each(|(o, &r)| table.decode_row(r as usize, o));
                Some(out)
            }
            _ => None,
        };
        (hc_init(hp, &emb), ngram)
    }
}

/// After the upload, what the host keeps reading should stay in the page
/// cache: the 28.8 GB n-gram table (16 scattered rows per token) and
/// `token_embd`. The uploaded weights of the first shard are dropped from
/// the page cache (both do not fit 62 GB of RAM), `token_embd` is read back
/// in, and the table is read in by a background thread, after which faults
/// on it read no ahead. `DECODRS_Q4_WARM_TABLE=0` leaves the page cache alone.
pub(super) fn settle_page_cache(model: &std::sync::Arc<Qwen4Model>) {
    let w = model.weights();
    if let Some(t) = &w.ple_table {
        t.advise(true);
    }
    if std::env::var("DECODRS_Q4_WARM_TABLE").is_ok_and(|v| v == "0") {
        w.token_embd.advise(false);
        return;
    }
    let t0 = std::time::Instant::now();
    if let Err(e) = model.shards().meta().release_pages() {
        eprintln!("qwen4: could not unmap the first shard's pages: {e}");
    }
    if let Some(first) = model.shards().paths.first() {
        if let Err(e) = super::super::split::drop_page_cache(first) {
            eprintln!("qwen4: could not drop {} from the page cache: {e}", first.display());
        }
    }
    w.token_embd.advise(false);
    eprintln!("qwen4: the first shard's weights left the page cache ({:.1} s)", t0.elapsed().as_secs_f64());
    if let Some(t) = &w.ple_table {
        let t = t.clone();
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let n = t.prefetch();
            eprintln!("qwen4: n-gram table ({:.1} GiB) read into the page cache in {:.1} s", n as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
        });
    }
}
