//! The real Gemma 4 model on the CPU pass through the HTTP layer, against
//! the reference llama-server. Skipped unless `GEMMA_MODEL` is set (the
//! greedy check also needs `GEMMA_FIXTURES`, the oracle directory with
//! `greedy.json`). Slow: a few dozen prompt tokens, seconds per token.
//!
//! ```text
//! RAYON_NUM_THREADS=8 GEMMA_MODEL=.../gemma-4-12B-it-Q4_K_M.gguf GEMMA_FIXTURES=.../gemma-fixtures \
//!   cargo test --release -p bonsai-server --test gemma_model -- --nocapture --test-threads 1
//! ```

use std::sync::{Arc, OnceLock};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use bonsai_api::Forward;
use bonsai_engine::{CacheConfig, ModelEngine};
use bonsai_model::gemma4::{Gemma4Forward, Gemma4Model};
use bonsai_server::{router, ServerConfig};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

struct Rig {
    model: Arc<Gemma4Model>,
    app: Router,
}

fn rig() -> Option<&'static Rig> {
    static RIG: OnceLock<Option<Rig>> = OnceLock::new();
    RIG.get_or_init(|| {
        let Some(path) = std::env::var_os("GEMMA_MODEL") else {
            eprintln!("GEMMA_MODEL not set; skipping the real-model checks");
            return None;
        };
        let model = Arc::new(Gemma4Model::load(&path).expect("load GEMMA_MODEL"));
        let fwd = Gemma4Forward::new(model.clone(), 4096);
        let engine = ModelEngine::from_gguf(&path, Box::new(fwd), CacheConfig::default())
            .expect("engine");
        let app = router(Arc::new(engine), ServerConfig::default()).unwrap();
        Some(Rig { model, app })
    })
    .as_ref()
}

async fn post(app: &Router, path: &str, body: Value) -> Value {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

/// The reference's `/apply-template` + `/tokenize` of the `chat` greedy
/// fixture (no BOS: `add_special` was off there).
const CHAT_PROMPT: [u32; 22] = [
    105, 9731, 107, 98, 107, 106, 107, 105, 2364, 107, 3689, 563, 506, 5279, 529, 7001, 236881,
    106, 107, 105, 4368, 107,
];

/// Prompt tokens equal the reference's for two chat requests, and the
/// tokenizer endpoints agree with it. Reference numbers: llama-server
/// b10738-285542d98 (`-ngl 0 --jinja`), usage.prompt_tokens / timings.prompt_n.
#[tokio::test(flavor = "multi_thread")]
async fn prompt_tokens_match_reference() {
    let Some(r) = rig() else { return };
    let msgs = json!([{"role": "user", "content": "What is the capital of France?"}]);
    let p = post(&r.app, "/apply-template", json!({"messages": msgs})).await;
    let toks = post(&r.app, "/tokenize", json!({"content": p["prompt"], "add_special": true})).await;
    let mut want = vec![2];
    want.extend(CHAT_PROMPT);
    assert_eq!(toks["tokens"], json!(want));
    let toks = post(&r.app, "/tokenize", json!({"content": "<bos>Hello", "add_special": true})).await;
    assert_eq!(toks["tokens"], json!([2, 2, 9259]));

    for (req, n) in [
        (json!({"messages": msgs}), 23),
        (
            json!({"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}],
                   "chat_template_kwargs": {"enable_thinking": false}}),
            22,
        ),
    ] {
        let mut req = req;
        req["max_tokens"] = json!(1);
        req["temperature"] = json!(0);
        req["cache_prompt"] = json!(false);
        let v = post(&r.app, "/v1/chat/completions", req).await;
        eprintln!("chat usage {} timings {}", v["usage"], v["timings"]);
        assert_eq!(v["usage"]["prompt_tokens"], n);
        assert_eq!(v["timings"]["prompt_n"], n);
    }
    // raw completion: "Hello" -> <bos> Hello (reference: tokens_evaluated 2,
    // and greedy "t" first, after `<image|>` is suppressed)
    let v = post(&r.app, "/completion",
        json!({"prompt": "Hello", "n_predict": 1, "temperature": 0, "cache_prompt": false, "return_tokens": true})).await;
    assert_eq!(v["tokens_evaluated"], 2);
    assert_eq!(v["tokens"], json!([236745]));
}

/// Greedy generation on the `chat` fixture (13 reference tokens), compared
/// token by token. The CPU pass agrees with the reference on 11 of the 13
/// teacher-forced arg-max steps, and step 1 is one where the reference's
/// own CPU and GPU builds disagree, so free-running generation can leave
/// the reference's path there: this test asserts the first token and
/// reports the rest.
#[tokio::test(flavor = "multi_thread")]
async fn greedy_chat_against_reference() {
    let Some(r) = rig() else { return };
    let Some(dir) = std::env::var_os("GEMMA_FIXTURES") else {
        eprintln!("GEMMA_FIXTURES not set; skipping the greedy check");
        return;
    };
    let all: Value = serde_json::from_slice(
        &std::fs::read(std::path::Path::new(&dir).join("greedy.json")).unwrap(),
    )
    .unwrap();
    let fx = all.as_array().unwrap().iter().find(|f| f["name"] == "chat").unwrap();
    let ids = |v: &Value| -> Vec<u32> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
    };
    let prompt = ids(&fx["prompt"]);
    assert_eq!(prompt, CHAT_PROMPT);
    let want = ids(&fx["gen"]);
    let v = post(&r.app, "/completion", json!({"prompt": prompt, "n_predict": want.len(),
        "temperature": 0, "cache_prompt": false, "return_tokens": true})).await;
    let got = ids(&v["tokens"]);
    eprintln!("reference: {want:?} {:?}", fx["content"]);
    eprintln!("bonsai-rs: {got:?} {:?}", v["content"]);
    let same = want.iter().zip(&got).take_while(|(a, b)| a == b).count();
    eprintln!("identical prefix: {same}/{} tokens", want.len());
    if let Some(i) = (same < want.len()).then_some(same) {
        // margins at the first difference: the reference's top-2 log-prob gap
        // and this pass's logit gap between its pick and the reference's
        let steps = &fx["steps"][i];
        let mut f = Gemma4Forward::new(r.model.clone(), 4096);
        let mut seq = prompt.clone();
        seq.extend_from_slice(&got[..i]);
        let l = f.eval(&seq).unwrap();
        eprintln!(
            "step {i}: reference picks {} (top-2 margin {:.3} nats), bonsai-rs picks {} \
             (logit {:.3} vs {:.3} for the reference's token: {:.3} apart)",
            want[i],
            steps[1].as_f64().unwrap() - steps[2].as_f64().unwrap(),
            got[i],
            l[got[i] as usize],
            l[want[i] as usize],
            l[got[i] as usize] - l[want[i] as usize],
        );
    }
    assert_eq!(got.first(), want.first(), "first greedy token");
}

/// The same question as a real chat request (with the BOS the reference
/// adds): the reference's CPU build (`llama-server -ngl 0 -t 8`, captured
/// 2026-12-02) answers with these 13 greedy tokens and this message.
#[tokio::test(flavor = "multi_thread")]
async fn greedy_chat_with_bos_matches_reference_cpu() {
    let Some(r) = rig() else { return };
    const WANT: [u32; 13] = [100, 45518, 107, 818, 2430, 563, 10980, 573, 506, 5279, 529, 7001, 236761];
    let mut prompt = vec![2];
    prompt.extend(CHAT_PROMPT);
    let v = post(&r.app, "/completion", json!({"prompt": prompt, "n_predict": 13,
        "temperature": 0, "cache_prompt": false, "return_tokens": true})).await;
    let got: Vec<u32> = v["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let same = WANT.iter().zip(&got).take_while(|(a, b)| a == b).count();
    eprintln!("with BOS: {got:?}, identical prefix {same}/13");
    assert!(same >= 10, "{got:?}");

    let v = post(&r.app, "/v1/chat/completions", json!({
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 13, "temperature": 0, "cache_prompt": false})).await;
    eprintln!("chat: {}", v["choices"][0]);
    if same == 13 {
        assert_eq!(
            v["choices"][0]["message"],
            json!({"role": "assistant", "content": "", "reasoning_content": "The user is asking for the capital of France."})
        );
        assert_eq!(v["choices"][0]["finish_reason"], "length");
    }
    assert_eq!(v["usage"]["prompt_tokens"], 23);
}
