//! Verify DFlash2 speculative decoding greedy equivalence against plain Qwen4Batch
//! and measure acceptance length + single-stream tok/s breakdown on GPU.
//!
//! Usage:
//!   q4_dflash_bench <target.gguf> <dflash2.gguf> [max_tokens]

use std::time::Instant;

use decodrs_api::Logits;
use decodrs_gguf::GgufFile;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::qwen4::batch::{Q4BatchOptions, Q4Entry, Qwen4Batch};
use decodrs_model::qwen4::dflash::session::DFlashSession;
use decodrs_model::qwen4::dflash::DFlashModel;
use decodrs_tok::{Tokenizer, VocabData};

fn vocab_from_gguf(g: &GgufFile) -> VocabData {
    let strs = |k: &str| g.meta_str_array(k).map(|v| v.to_vec()).unwrap_or_default();
    VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or_default().to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or_default().to_string(),
        tokens: strs("tokenizer.ggml.tokens").into_iter().map(String::into_bytes).collect(),
        token_types: g.meta_i64_array("tokenizer.ggml.token_type").unwrap_or_default().into_iter().map(|t| t as i32).collect(),
        merges: strs("tokenizer.ggml.merges"),
        bos_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
        eos_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
        eot_id: g.meta_u32("tokenizer.ggml.eot_token_id"),
        eom_id: g.meta_u32("tokenizer.ggml.eom_token_id"),
        pad_id: g.meta_u32("tokenizer.ggml.padding_token_id"),
        fim_pad_id: None,
        fim_rep_id: None,
        fim_sep_id: None,
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}

fn argmax(l: &Logits) -> u32 {
    match l {
        Logits::Dense(v) => v.iter().enumerate().fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i as u32, x) } else { (bi, bv) }).0,
        Logits::Sparse(v) => v.iter().copied().fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, x)| if x > bv || (x == bv && i < bi) { (i, x) } else { (bi, bv) }).0,
    }
}

fn plain_greedy(b: &mut Qwen4Batch<NvBackend>, prompt: &[u32], max_tokens: usize) -> (Vec<u32>, f64, f64) {
    let mut pages: Vec<u32> = Vec::new();
    let ensure = |pages: &mut Vec<u32>, end: usize, pr: usize| {
        let need = end.div_ceil(pr);
        while pages.len() < need {
            pages.push(pages.len() as u32);
        }
    };
    let pr = b.layout().page_rows;
    let max_rows = b.layout().max_rows;
    b.seq_open(0, 0, None, 0).unwrap();
    let t0 = Instant::now();
    let mut pos = 0;
    let mut tok = 0u32;
    while pos < prompt.len() {
        let ch = (prompt.len() - pos).min(max_rows);
        let last = pos + ch == prompt.len();
        ensure(&mut pages, pos + ch, pr);
        let e = Q4Entry { seq: 0, pos, tokens: &prompt[pos..pos + ch], pages: &pages, logits: last.then_some(1) };
        if let Some(l) = b.eval(&[e]).unwrap()[0].as_ref() {
            tok = argmax(l);
        }
        pos += ch;
    }
    let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut out = vec![tok];
    let td = Instant::now();
    while out.len() < max_tokens {
        ensure(&mut pages, pos + 1, pr);
        let e = Q4Entry { seq: 0, pos, tokens: &[tok], pages: &pages, logits: Some(1) };
        let l = b.eval(&[e]).unwrap()[0].clone().unwrap();
        tok = argmax(&l);
        out.push(tok);
        pos += 1;
    }
    let dec_ms = td.elapsed().as_secs_f64() * 1e3;
    b.seq_close(0);
    b.release(&pages, &[0]);
    (out, prompt_ms, dec_ms)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let target_path = args.get(1).expect("usage: q4_dflash_bench <target.gguf> <dflash2.gguf> [max_tokens]");
    let draft_path = args.get(2).expect("usage: q4_dflash_bench <target.gguf> <dflash2.gguf> [max_tokens]");
    let max_tokens: usize = args.get(3).map_or(256, |s| s.parse().unwrap());

    let gguf = GgufFile::open(std::path::Path::new(target_path)).unwrap();
    let tok = Tokenizer::new(vocab_from_gguf(&gguf)).unwrap();
    drop(gguf);

    let prompts = [
        ("code", "<|im_start|>user\nWrite a clean Rust implementation of a lock-free ring buffer (SPSC) using std::sync::atomic, with push, pop, and unit tests.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
        ("prose", "<|im_start|>user\nExplain how FlashAttention reduces HBM memory bandwidth compared to standard scaled dot-product attention, including the online softmax tiling recurrence.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
        ("math", "<|im_start|>user\nProve that there are infinitely many prime numbers and then explain how Euler's product formula for the Riemann zeta function gives an analytic proof of the same theorem.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
    ];

    let mut be = NvBackend::try_new().expect("NVIDIA backend");
    if !std::env::var("DECODRS_Q4_REPLAY").is_ok_and(|v| v == "0") {
        be.set_pass_replay(true).unwrap();
    }
    // Leave 1200 MiB free for DFlash2 weights (277 MiB) + scratch (~120 MiB) + driver
    let opts = Q4BatchOptions { n_ctx: 8192, page_rows: 128, max_rows: 256, max_seq_rows: 256, max_seqs: 8, split: Some(usize::MAX), budget_bytes: 0, keep_free: 1280 << 20, kv_q4: false };
    let target = Qwen4Batch::load(target_path, be, &opts).unwrap();
    let draft_model = DFlashModel::load(draft_path).unwrap();
    let mut sess = DFlashSession::new(target, draft_model).unwrap();
    eprintln!("DFlash2 uploaded: {:.1} MiB on GPU", sess.draft.bytes as f64 / (1 << 20) as f64);

    // 1. Greedy equivalence verification on 64 tokens of prompt 0 ("code")
    let code_ids = tok.encode(prompts[0].1, true);
    let check_n = 64usize;
    let (plain_toks, p_ms, d_ms) = plain_greedy(&mut sess.target, &code_ids, check_n);
    let (spec_toks, spec_st) = sess.generate_greedy(&code_ids, check_n, |_| false, |_| true).unwrap();
    let first_diff = plain_toks.iter().zip(&spec_toks).position(|(a, b)| a != b);
    println!(
        "EQUIV CHECK (code, {check_n} toks): match={} (first_diff={:?}) | plain={:.1} tok/s ({:.1} ms) | dflash2={:.1} tok/s ({:.1} ms, avg_acc={:.2} tok/step, acc_rate={:.1}%)",
        first_diff.is_none() && plain_toks.len() == spec_toks.len(),
        first_diff,
        check_n as f64 / (d_ms * 1e-3),
        d_ms,
        spec_st.decode_tok_s(),
        spec_st.decode_ms,
        spec_st.avg_accepted_per_step(),
        spec_st.accept_rate() * 100.0,
    );
    let _ = p_ms;
    if let Some(idx) = first_diff {
        eprintln!("MISMATCH at token {idx}: plain={} spec={}", plain_toks[idx], spec_toks[idx]);
        eprintln!("plain[..16]: {:?}", &plain_toks[..16.min(plain_toks.len())]);
        eprintln!("spec[..16]:  {:?}", &spec_toks[..16.min(spec_toks.len())]);
    }

    // 2. Full benchmark across all 3 prompts (max_tokens each)
    let mut tot_gen = 0usize;
    let mut tot_ms = 0.0f64;
    let mut tot_steps = 0usize;
    let mut tot_prop = 0usize;
    let mut tot_acc = 0usize;
    for (name, text) in prompts {
        sess.close();
        let ids = tok.encode(text, true);
        let (plain_out, _, plain_dec_ms) = plain_greedy(&mut sess.target, &ids, max_tokens);
        let (spec_out, st) = sess.generate_greedy(&ids, max_tokens, |_| false, |_| true).unwrap();
        let exact = plain_out == spec_out;
        let plain_tps = plain_out.len() as f64 / (plain_dec_ms * 1e-3);
        let spec_tps = st.decode_tok_s();
        println!(
            "[{name:5}] exact={exact} | plain={plain_tps:6.1} tok/s | dflash2={spec_tps:6.1} tok/s ({:.2}x) | avg_acc={:.2} tok/step ({:.1}%) | draft={:.2}ms verify={:.2}ms rb={:.2}ms per step",
            spec_tps / plain_tps,
            st.avg_accepted_per_step(),
            st.accept_rate() * 100.0,
            st.draft_ms / st.verify_steps.max(1) as f64,
            st.verify_ms / st.verify_steps.max(1) as f64,
            st.rollback_ms / st.verify_steps.max(1) as f64,
        );
        tot_gen += st.generated_tokens;
        tot_ms += st.decode_ms;
        tot_steps += st.verify_steps;
        tot_prop += st.draft_proposed;
        tot_acc += st.draft_accepted;
    }
    println!(
        "OVERALL ({tot_gen} toks): {:.1} tok/s, avg_acc={:.2} tok/step ({:.1}%)",
        tot_gen as f64 / (tot_ms * 1e-3),
        tot_gen as f64 / tot_steps.max(1) as f64,
        tot_acc as f64 / tot_prop.max(1) as f64 * 100.0,
    );
}
