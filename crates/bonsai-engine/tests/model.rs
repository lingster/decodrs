//! Real-model test through `CpuForward` (slow CPU reference: keep it tiny).
//! Needs `BONSAI_MODEL=<Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf>`; skipped otherwise.

use bonsai_api::{Engine, GenParams, StopReason};
use bonsai_engine::{CacheConfig, CpuForward, ModelEngine, Resume, SnapKind};

#[test]
fn cpu_model_generates_and_reuses_cache() {
    let Ok(path) = std::env::var("BONSAI_MODEL") else {
        eprintln!("BONSAI_MODEL not set; skipping");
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
