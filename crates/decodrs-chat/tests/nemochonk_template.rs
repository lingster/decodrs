//! Smoke-test that `decodrs-chat`'s Jinja engine compiles and renders
//! NemoChonk-Nano-95B-A7B-Preview's Mistral v15 chat template cleanly.
use decodrs_chat::{ChatDefaults, ChatFormatter};
use serde_json::json;

#[test]
fn nemochonk_chat_template_renders() {
    let Ok(path) = std::env::var("DECODRS_NEMOCHONK_TEMPLATE") else {
        return;
    };
    let tmpl = std::fs::read_to_string(&path).expect("read template");
    let f = ChatFormatter::new(&tmpl, "<s>", "</s>", ChatDefaults::default())
        .expect("compile NemoChonk Mistral v15 chat template");
    let req = json!({
        "messages": [
            {"role": "user", "content": "Hello, what is 2+2?"}
        ]
    });
    let prep = f.prepare(&req).expect("render user message");
    eprintln!("Rendered NemoChonk prompt:\n{:?}", prep.prompt);
    assert!(prep.prompt.starts_with("<s>"), "expected BOS: {:?}", prep.prompt);
    assert!(prep.prompt.contains("[INST]"), "expected [INST]: {:?}", prep.prompt);
    assert!(prep.prompt.contains("[/INST]"), "expected [/INST]: {:?}", prep.prompt);
}
