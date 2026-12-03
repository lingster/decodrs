//! Real-model tests: through `CpuForward` (slow CPU reference: keep it tiny)
//! and, when an NVIDIA device is present, through `GpuModel` with and without
//! draft-and-verify decoding.
//! Needs `DECODRS_MODEL=<Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf>`; skipped otherwise.

use decodrs_api::{Engine, GenParams, StopReason};
use decodrs_engine::{CacheConfig, CpuForward, ModelEngine, Resume, SnapKind};

#[test]
fn cpu_model_generates_and_reuses_cache() {
    let Ok(path) = std::env::var("DECODRS_MODEL") else {
        eprintln!("DECODRS_MODEL not set; skipping");
        return;
    };
    let fwd = CpuForward::load(&path, 64).expect("load model");
    let cache = CacheConfig {
        max_snapshots: 4,
        ..CacheConfig::default()
    };
    let e = ModelEngine::from_gguf(&path, Box::new(fwd), cache).expect("engine");
    assert_eq!(e.eos_token(), "<|im_end|>");
    assert!(e
        .chat_template()
        .is_some_and(|t| t.contains("<|im_start|>")));

    let prompt = e.tokenize(
        "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        true,
    );
    let p = GenParams {
        max_tokens: 3,
        temperature: 0.0,
        ..Default::default()
    };
    let gen = |e: &ModelEngine| {
        let mut toks = Vec::new();
        let (stats, reason) = e
            .generate(&prompt, &p, &mut |t| {
                toks.push(t);
                true
            })
            .expect("generate");
        (toks, stats, reason)
    };
    let (t1, s1, r1) = gen(&e);
    let text = String::from_utf8_lossy(
        &t1.iter()
            .flat_map(|&t| e.token_bytes(t))
            .collect::<Vec<_>>(),
    )
    .into_owned();
    eprintln!("first: {text:?} {s1:?}");
    assert_eq!(r1, StopReason::Length);
    assert_eq!(s1.prompt_eval_tokens, prompt.len());
    assert!(
        text.contains("Paris") || text.contains("capital"),
        "{text:?}"
    );

    // Exact repeat: resumes just before the generation prefix, same tokens.
    let (t2, s2, _) = gen(&e);
    eprintln!("repeat: {s2:?} resume {:?}", e.session().last_resume());
    assert_eq!(t2, t1);
    assert!(s2.prompt_eval_tokens < 10, "{s2:?}");
    // Single message: the first and last message boundary coincide (after <|im_end|>).
    assert!(matches!(
        e.session().last_resume(),
        Resume::Snapshot(_, SnapKind::Tail | SnapKind::System)
    ));
}

/// The whole engine on the GPU: drafting must not change what is generated,
/// greedy or sampled (same seed), and must be worth it.
#[test]
fn gpu_drafted_generation_equals_plain_generation() {
    let Ok(path) = std::env::var("DECODRS_MODEL") else {
        eprintln!("DECODRS_MODEL not set; skipping");
        return;
    };
    let Some(nv) = decodrs_gpu::nv::NvBackend::try_new() else { return };
    let fwd = decodrs_model::GpuModel::load(&path, nv, 2048).expect("load model onto the GPU");
    assert!(fwd.has_draft_head());
    let cache = CacheConfig { max_snapshots: 2, ..CacheConfig::default() };
    let e = ModelEngine::from_gguf(&path, Box::new(fwd), cache).expect("engine");
    let prompts = [
        "<|im_start|>user\nExplain in a few sentences why the sky is blue during the day and red at sunset.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nWrite a Rust function that returns the n-th Fibonacci number, with a short doc comment.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ];
    let gen = |prompt: &[u32], p: &GenParams| {
        let mut toks = Vec::new();
        let (stats, reason) = e
            .generate(prompt, p, &mut |t| {
                toks.push(t);
                true
            })
            .expect("generate");
        (toks, stats, reason)
    };
    for (i, text) in prompts.iter().enumerate() {
        let prompt = e.tokenize(text, true);
        for (what, temperature, seed) in [("greedy", 0.0f32, None), ("default sampling, seed 7", 1.0, Some(7u64)), ("default sampling, seed 8", 1.0, Some(8))] {
            // cache_prompt off: both runs evaluate the prompt the same way
            let p = GenParams { max_tokens: 240, temperature, seed, cache_prompt: false, ..Default::default() };
            let (plain, s0, r0) = gen(&prompt, &GenParams { draft: false, ..p.clone() });
            let (drafted, s1, r1) = gen(&prompt, &p);
            assert_eq!(drafted, plain, "prompt {i}, {what}: tokens");
            assert_eq!(r1, r0, "prompt {i}, {what}: stop reason");
            assert_eq!((s0.draft_tokens, s0.draft_accepted), (0, 0));
            assert!(s1.draft_tokens > 0 && s1.draft_accepted * 2 > s1.draft_tokens, "prompt {i}, {what}: {s1:?}");
            let tps = |s: &decodrs_api::GenStats| 1e3 * s.completion_tokens as f64 / s.completion_ms;
            eprintln!(
                "prompt {i}, {what}: {} tokens identical ({r1:?}); plain {:.1} tok/s, drafted {:.1} tok/s, draft acceptance = {:.5} ({} accepted / {} generated)",
                plain.len(),
                tps(&s0),
                tps(&s1),
                s1.draft_accepted as f64 / s1.draft_tokens as f64,
                s1.draft_accepted,
                s1.draft_tokens
            );
        }
    }
    // the conversation continues from the live state after a drafted turn
    let prompt = e.tokenize(prompts[0], true);
    let p = GenParams { max_tokens: 40, temperature: 0.0, ..Default::default() };
    let (first, _, _) = gen(&prompt, &p);
    let mut next = prompt.clone();
    next.extend_from_slice(&first);
    next.extend(e.tokenize("<|im_end|>\n<|im_start|>user\nAnd at night?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true));
    let (drafted, s, _) = gen(&next, &p);
    assert!(matches!(e.session().last_resume(), Resume::Live(n) if *n == prompt.len() + first.len() - 1), "{:?}", e.session().last_resume());
    assert!(s.prompt_eval_tokens < 30, "{s:?}");
    let (plain, _, _) = gen(&next, &GenParams { draft: false, cache_prompt: false, ..p.clone() });
    assert_eq!(drafted, plain, "second turn resumed from the live state of a drafted turn");
}
