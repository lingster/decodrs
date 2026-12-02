//! Gemma 4 through the HTTP layer, without the model: `MockEngine::gemma4`
//! (the GGUF's chat template, `<bos>` added like llama.cpp, Gemma's special
//! tokens as single control / user-defined ids) replaying the reference's
//! real outputs (`bonsai-chat/tests/fixtures/gemma4_outputs.json`).
//!
//! Also: BOS and special-token handling of `/tokenize`, `/completion`,
//! `/v1/completions` and chat for both chat formats.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use bonsai_server::mock::{MockEngine, Script};
use bonsai_server::{router, ServerConfig};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const GEMMA_TEMPLATE: &str =
    include_str!("../../bonsai-chat/tests/fixtures/gemma4_chat_template.jinja");
const OUTPUTS: &str = include_str!("../../bonsai-chat/tests/fixtures/gemma4_outputs.json");

fn gemma(script: &str) -> Arc<MockEngine> {
    Arc::new(MockEngine::gemma4(Script::Fixed(script.into()), GEMMA_TEMPLATE))
}

fn app(engine: Arc<MockEngine>) -> Router {
    router(engine, ServerConfig::default()).unwrap()
}

async fn call(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String) {
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(match body {
            Some(b) => Body::from(b.to_string()),
            None => Body::empty(),
        })
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(app: &Router, path: &str, body: Value) -> Value {
    let (s, text) = call(app, "POST", path, Some(body)).await;
    assert_eq!(s, StatusCode::OK, "{text}");
    serde_json::from_str(&text).unwrap_or_else(|_| panic!("not JSON: {text}"))
}

/// SSE `data:` payloads (without `[DONE]`) and whether `[DONE]` ended the stream.
fn sse(body: &str) -> (Vec<Value>, bool) {
    let mut out = Vec::new();
    let mut done = false;
    for ev in body.split("\n\n").filter(|e| !e.is_empty()) {
        let data = ev.strip_prefix("data: ").unwrap_or_else(|| panic!("bad event {ev:?}"));
        if data == "[DONE]" {
            done = true;
        } else {
            out.push(serde_json::from_str(data).unwrap());
        }
    }
    (out, done)
}

/// The message of a chat response without the random tool-call ids.
fn strip_ids(mut m: Value) -> Value {
    if let Some(tcs) = m.get_mut("tool_calls").and_then(|t| t.as_array_mut()) {
        for tc in tcs {
            assert!(tc["id"].as_str().is_some_and(|s| !s.is_empty()));
            tc.as_object_mut().unwrap().remove("id");
        }
    }
    m
}

/// Rebuild an OpenAI message from streamed chunks.
fn from_stream(chunks: &[Value]) -> (Value, String) {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut finish = String::new();
    for c in chunks {
        let Some(ch) = c["choices"].get(0) else { continue };
        if let Some(f) = ch["finish_reason"].as_str() {
            finish = f.into();
        }
        let d = &ch["delta"];
        if let Some(s) = d["reasoning_content"].as_str() {
            reasoning.push_str(s);
        }
        if let Some(s) = d["content"].as_str() {
            content.push_str(s);
        }
        for tc in d["tool_calls"].as_array().into_iter().flatten() {
            let i = tc["index"].as_u64().unwrap() as usize;
            if i == calls.len() {
                assert!(tc["id"].is_string() && tc["function"]["name"].is_string());
                calls.push((tc["function"]["name"].as_str().unwrap().into(), String::new()));
            }
            calls[i].1.push_str(tc["function"]["arguments"].as_str().unwrap_or(""));
        }
    }
    let mut m = json!({"role": "assistant", "content": content});
    if !reasoning.is_empty() {
        m["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        m["tool_calls"] = calls
            .iter()
            .map(|(n, a)| json!({"type": "function", "function": {"name": n, "arguments": a}}))
            .collect();
    }
    (m, finish)
}

/// Every reference output (thinking on / off, tools, parallel calls, after a
/// tool result, `reasoning_format: none`, truncated) replayed through the
/// real template and parser gives the reference's message, streamed and not.
#[tokio::test]
async fn reference_outputs_reasoning_and_tool_calls() {
    let cases: Value = serde_json::from_str(OUTPUTS).unwrap();
    for (name, case) in cases.as_object().unwrap() {
        let engine = gemma(case["raw"].as_str().unwrap());
        let app = app(engine.clone());
        let mut req = case["request"].clone();
        // the mock emits the whole raw output (its token count differs)
        req.as_object_mut().unwrap().remove("max_tokens");
        let want = strip_ids(case["message"].clone());

        let v = post(&app, "/v1/chat/completions", req.clone()).await;
        let got = strip_ids(v["choices"][0]["message"].clone());
        assert_eq!(got, want, "{name}");
        // the prompt the engine saw: BOS + the reference's /apply-template prompt
        let prompt = engine.record.prompts.lock().unwrap()[0].clone();
        assert_eq!(prompt, format!("<bos>{}", case["prompt"].as_str().unwrap()), "{name}");
        let fr = case["finish_reason"].as_str().unwrap();
        if fr != "length" {
            assert_eq!(v["choices"][0]["finish_reason"], fr, "{name}");
        }
        // the BOS is a prompt token
        let n_prompt = engine.tokenize_count(&prompt);
        assert_eq!(v["usage"]["prompt_tokens"], n_prompt, "{name}");
        assert_eq!(v["timings"]["prompt_n"], n_prompt, "{name}");

        req["stream"] = json!(true);
        req["stream_options"] = json!({"include_usage": true});
        let (s, body) = call(&app, "POST", "/v1/chat/completions", Some(req)).await;
        assert_eq!(s, StatusCode::OK);
        let (chunks, done) = sse(&body);
        assert!(done, "{name}");
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": null}));
        let (m, finish) = from_stream(&chunks);
        assert_eq!(m, want, "{name} (stream)");
        if fr != "length" {
            assert_eq!(finish, fr, "{name} (stream)");
        }
        let last = chunks.last().unwrap();
        assert_eq!(last["usage"]["prompt_tokens"], n_prompt);
        assert!(last["timings"]["prompt_n"].is_u64());
    }
}

trait Count {
    fn tokenize_count(&self, text: &str) -> usize;
}

impl Count for MockEngine {
    fn tokenize_count(&self, text: &str) -> usize {
        bonsai_api::Engine::tokenize(self, text, true).len()
    }
}

/// Control tokens a Gemma model generates are dropped from chat output
/// unless preserved (`<|turn>`); user-defined ones (`<|channel>` ...) are
/// text anyway. `/completion` preserves none.
#[tokio::test]
async fn gemma_special_token_rendering() {
    let out = "A<|turn>B<|think|>C<bos>D";
    let engine = gemma(out);
    let app = app(engine);
    let v = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": false}}),
    )
    .await;
    assert_eq!(v["choices"][0]["message"]["content"], "A<|turn>BCD");
    let (_, body) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({"messages": [{"role": "user", "content": "x"}], "stream": true,
                    "chat_template_kwargs": {"enable_thinking": false}})),
    )
    .await;
    let (chunks, _) = sse(&body);
    assert_eq!(from_stream(&chunks).0["content"], "A<|turn>BCD");

    let v = post(&app, "/completion", json!({"prompt": "x"})).await;
    assert_eq!(v["content"], "ABCD");
    let v = post(&app, "/v1/completions", json!({"prompt": "x"})).await;
    assert_eq!(v["choices"][0]["text"], "ABCD");
    // /detokenize renders everything
    let e = MockEngine::gemma4(Script::Fixed(String::new()), GEMMA_TEMPLATE);
    let ids = bonsai_api::Engine::tokenize(&e, "<bos><|turn>x<|channel>", true);
    assert_eq!(ids.len(), 4);
    let v = post(&app, "/detokenize", json!({"tokens": ids})).await;
    assert_eq!(v["content"], "<bos><|turn>x<|channel>");
}

/// The Ternary-Bonsai-2 chat path keeps rendering every token (its format
/// specifies no preserved tokens); `/completion` follows the reference.
#[tokio::test]
async fn qwen_special_token_rendering_unchanged() {
    let mut m = MockEngine::new(Script::Fixed("a<|im_start|>b".into()));
    m.specials = vec![("<|im_start|>".into(), true)];
    let app = app(Arc::new(m));
    let v = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": false}}),
    )
    .await;
    assert_eq!(v["choices"][0]["message"]["content"], "a<|im_start|>b");
    let v = post(&app, "/completion", json!({"prompt": "x"})).await;
    assert_eq!(v["content"], "ab");
}

#[tokio::test]
async fn tokenize_add_special_and_mixed_content() {
    let e = gemma("");
    let bos = e.special_id("<bos>").unwrap();
    let turn = e.special_id("<|turn>").unwrap();
    let app = app(e);
    // llama-server: add_special defaults to false, parse_special to true
    let v = post(&app, "/tokenize", json!({"content": "Hi"})).await;
    assert_eq!(v["tokens"], json!([72, 105]));
    let v = post(&app, "/tokenize", json!({"content": "Hi", "add_special": true})).await;
    assert_eq!(v["tokens"], json!([bos, 72, 105]));
    // a BOS in the text is not merged with the added one (as llama.cpp)
    let v = post(&app, "/tokenize", json!({"content": "<bos>H", "add_special": true})).await;
    assert_eq!(v["tokens"], json!([bos, bos, 72]));
    let v = post(&app, "/tokenize", json!({"content": "<|turn>H", "add_special": true, "parse_special": false})).await;
    assert_eq!(v["tokens"].as_array().unwrap().len(), 9);
    assert_eq!(v["tokens"][0], bos);
    // mixed: only a leading string gets the BOS
    let v = post(&app, "/tokenize", json!({"content": [turn, "H"], "add_special": true})).await;
    assert_eq!(v["tokens"], json!([turn, 72]));
    let v = post(&app, "/tokenize", json!({"content": ["H", turn, "i"], "add_special": true})).await;
    assert_eq!(v["tokens"], json!([bos, 72, turn, 105]));
    let v = post(&app, "/tokenize", json!({"content": "<|turn>", "with_pieces": true})).await;
    assert_eq!(v["tokens"], json!([{"id": turn, "piece": "<|turn>"}]));

    // Ternary-Bonsai-2 adds no BOS
    let app = app_qwen();
    let v = post(&app, "/tokenize", json!({"content": "Hi", "add_special": true})).await;
    assert_eq!(v["tokens"], json!([72, 105]));
}

fn app_qwen() -> Router {
    app(Arc::new(MockEngine::new(Script::Fixed("ok".into()))))
}

#[tokio::test]
async fn completion_prompts_and_response_shape() {
    let e = gemma("t\u{92a}\n");
    let bos = e.special_id("<bos>").unwrap();
    let app = app(e.clone());
    // a string prompt gets the BOS, like the reference ("Hello" -> 2 tokens there)
    let v = post(&app, "/completion", json!({"prompt": "Hey", "n_predict": 8, "return_tokens": true})).await;
    assert_eq!(v["tokens_evaluated"], 4);
    assert_eq!(v["prompt"], "<bos>Hey");
    assert_eq!(v["content"], "t\u{92a}\n");
    assert_eq!(v["tokens"], json!([116, 0x92a, 10]));
    assert_eq!(v["tokens_predicted"], 3);
    assert_eq!(v["stop"], true);
    assert_eq!(v["stop_type"], "eos");
    assert_eq!(v["has_new_line"], true);
    assert_eq!(v["tokens_cached"], 7);
    assert_eq!(v["timings"]["prompt_n"], 4);
    assert_eq!(e.record.prompts.lock().unwrap().last().unwrap(), "<bos>Hey");
    // a token array is used as is (no BOS)
    let v = post(&app, "/completion", json!({"prompt": [bos, 72], "n_predict": 1})).await;
    assert_eq!(v["tokens_evaluated"], 2);
    assert_eq!(v["stop_type"], "limit");
    assert_eq!(v["content"], "t");
    assert_eq!(v["tokens"], json!([]));
    // mixed: leading string -> BOS
    let v = post(&app, "/completion", json!({"prompt": ["Hey", 44], "n_predict": 1})).await;
    assert_eq!(v["tokens_evaluated"], 5);
    let v = post(&app, "/completions", json!({"prompt": "Hey", "stop": ["\u{92a}"]})).await;
    assert_eq!((v["content"].as_str(), v["stop_type"].as_str()), (Some("t"), Some("word")));
    assert_eq!(v["stopping_word"], "\u{92a}");
    // errors
    let (s, _) = call(&app, "POST", "/completion", Some(json!({"n_predict": 1}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = call(&app, "POST", "/completion", Some(json!({"prompt": ["a", "b"]}))).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // native stream: one chunk per token with its ids, a final chunk with
    // stop = true and the timings, no [DONE] (as the reference)
    let (s, body) = call(&app, "POST", "/completion", Some(json!({"prompt": "Hey", "stream": true}))).await;
    assert_eq!(s, StatusCode::OK);
    let (chunks, done) = sse(&body);
    assert!(!done);
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0], json!({"index": 0, "content": "t", "tokens": [116], "stop": false,
        "id_slot": -1, "tokens_predicted": 1, "tokens_evaluated": 4}));
    let last = chunks.last().unwrap();
    assert_eq!((last["stop"].as_bool(), last["content"].as_str()), (Some(true), Some("")));
    assert_eq!(last["tokens_predicted"], 3);
    assert!(last["timings"]["predicted_n"].is_u64());

    // OpenAI text completions, streamed with usage (what bench scripts read)
    let v = post(&app, "/v1/completions", json!({"prompt": "Hey", "max_tokens": 2})).await;
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], "t\u{92a}");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["prompt_tokens"], 4);
    let (_, body) = call(&app, "POST", "/v1/completions",
        Some(json!({"prompt": "Hey", "stream": true, "stream_options": {"include_usage": true}}))).await;
    let (chunks, done) = sse(&body);
    assert!(done);
    let text: String = chunks.iter().filter_map(|c| c["choices"].get(0)?["text"].as_str().map(String::from)).collect();
    assert_eq!(text, "t\u{92a}\n");
    assert_eq!(chunks.last().unwrap()["usage"]["completion_tokens"], 3);
}

#[tokio::test]
async fn props_and_models_for_gemma() {
    let app = app(gemma(""));
    let (_, body) = call(&app, "GET", "/props", None).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["bos_token"], "<bos>");
    assert_eq!(v["eos_token"], "<eos>");
    assert_eq!(v["chat_template"], GEMMA_TEMPLATE);
    assert_eq!(v["default_generation_settings"]["n_ctx"], 4096);
    let (_, body) = call(&app, "GET", "/v1/models", None).await;
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][0]["meta"]["n_ctx"], 4096);
}

/// The reference's `/apply-template` prompts (thinking on by default:
/// `<|think|>` in the system turn).
#[tokio::test]
async fn apply_template_matches_reference() {
    let app = app(gemma(""));
    let cases: Value = serde_json::from_str(include_str!(
        "../../bonsai-chat/tests/fixtures/gemma4_apply_template.json"
    ))
    .unwrap();
    let mut n = 0;
    for case in cases.as_array().unwrap() {
        let (Some(req), Some(want)) = (case.get("request"), case.get("prompt")) else { continue };
        let v = post(&app, "/apply-template", req.clone()).await;
        assert_eq!(&v["prompt"], want, "{}", case.get("name").unwrap_or(&json!("?")));
        n += 1;
    }
    assert!(n > 0);
}
