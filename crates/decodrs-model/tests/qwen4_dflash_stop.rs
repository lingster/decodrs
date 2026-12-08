//! DFlash2 generation ends where it is told to: at a stop token, at a cancel
//! from `on_token`, and at `max_tokens`. Before the fix the one-token tail loop
//! of `generate_with_sampler` ran after every exit of the draft/verify loop, so
//! a stopped generation went on from a stale anchor token.
//!
//! Real-model gate (no synthetic DFlash2 drafter exists):
//!
//! DECODRS_REQUIRE_GPU=1 DECODRS_QWEN4_35B_MODEL=<target shard 1> DECODRS_Q4_DFLASH=<dflash2.gguf> \
//!   cargo test --release -p decodrs-model --test qwen4_dflash_stop -- --test-threads=1 --nocapture

mod common;

use decodrs_gpu::nv::NvBackend;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Qwen4Batch};
use decodrs_model::qwen4::dflash::session::DFlashSession;
use decodrs_model::qwen4::dflash::DFlashModel;

/// Any prompt whose greedy continuation is longer than `FULL` varied tokens will do.
const PROMPT: &str = "<|im_start|>user\nExplain in three short paragraphs how a hash map handles collisions.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
const FULL: usize = 48;

fn session() -> Option<(DFlashSession<NvBackend>, Vec<u32>)> {
    let target = std::env::var("DECODRS_QWEN4_35B_MODEL").ok();
    let draft = std::env::var("DECODRS_Q4_DFLASH").ok();
    let (Some(target), Some(draft)) = (target, draft) else {
        eprintln!("DECODRS_QWEN4_35B_MODEL / DECODRS_Q4_DFLASH not set; skipping");
        return None;
    };
    let gguf = decodrs_gguf::GgufFile::open(std::path::Path::new(&target)).unwrap();
    let prompt = decodrs_tok::Tokenizer::new(common::vocab_from_gguf(&gguf)).unwrap().encode(PROMPT, true);
    drop(gguf);
    let be = NvBackend::try_new().expect("NVIDIA backend");
    let opts = Q4BatchOptions { n_ctx: 8192, page_rows: 128, max_rows: 256, max_seq_rows: 256, max_seqs: 8, split: Some(usize::MAX), budget_bytes: 0, keep_free: 1280 << 20, kv_q4: false };
    let target = Qwen4Batch::load(&target, be, &opts).unwrap();
    Some((DFlashSession::new(target, DFlashModel::load(&draft).unwrap()).unwrap(), prompt))
}

#[test]
fn generation_ends_at_stop_cancel_and_max_tokens() {
    let Some((mut sess, prompt)) = session() else { return };
    let prompt = &prompt[..];
    let (full, _) = sess.generate_greedy(prompt, FULL, |_| false, |_| true).unwrap();
    assert_eq!(full.len(), FULL, "the unstopped run must reach max_tokens");

    // Stop token: for every position k whose token first appears there, stopping on
    // that token must give exactly the k tokens before it. Covers a stop on the first
    // token, on an anchor, on an accepted draft and on a corrected token.
    let mut tried = 0;
    for k in 0..FULL {
        if full[..k].contains(&full[k]) {
            continue;
        }
        let stop_tok = full[k];
        let mut seen = 0usize;
        let (out, _) = sess
            .generate_greedy(prompt, FULL, |t| t == stop_tok, |_| {
                seen += 1;
                true
            })
            .unwrap();
        assert_eq!(out, full[..k], "stop at {k} (token {stop_tok}): generated past the stop token");
        assert_eq!(seen, k, "stop at {k}: on_token calls");
        tried += 1;
    }
    assert!(tried >= 8, "only {tried} distinct stop positions: pick another prompt");

    // Cancel: on_token returning false at token k ends the run with k + 1 tokens
    // and is not called again.
    for k in 0..FULL - 1 {
        let mut seen = 0usize;
        let (out, _) = sess
            .generate_greedy(prompt, FULL, |_| false, |_| {
                seen += 1;
                seen <= k
            })
            .unwrap();
        assert_eq!(out, full[..k + 1], "cancel at {k}");
        assert_eq!(seen, k + 1, "cancel at {k}: on_token called after it returned false");
    }

    // max_tokens: every shorter limit is a prefix.
    for n in 1..FULL {
        let (out, _) = sess.generate_greedy(prompt, n, |_| false, |_| true).unwrap();
        assert_eq!(out, full[..n], "max_tokens {n}");
    }
}
