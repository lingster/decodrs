//! Renders the Inkling 2 template through `ChatTemplate` (no reference needed).

use decodrs_chat::ChatTemplate;
use serde_json::json;

fn tmpl() -> ChatTemplate {
    ChatTemplate::new(include_str!("fixtures/inkling2/chat_template.jinja")).unwrap()
}

#[test]
fn plain_user_turn() {
    let out = tmpl()
        .render(&json!({"messages": [{"role": "user", "content": "Hi"}]}))
        .unwrap();
    assert_eq!(
        out,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
    );
}
