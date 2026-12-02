//! `ModelEngine` over a tiny tokenizer and a scripted forward: Engine trait
//! plumbing and the locking contract (tokenizer calls from inside `on_token`).

use std::sync::Arc;

use bonsai_api::{Engine, Forward, GenParams, SnapshotId, StopReason};
use bonsai_engine::{CacheConfig, ChatMeta, ModelEngine};
use bonsai_tok::{Tokenizer, VocabData};

/// GPT-2 byte -> unicode char table.
fn byte_chars() -> Vec<char> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = vec!['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

const IM_END: u32 = 256;
const IM_START: u32 = 257;

fn tiny_tokenizer() -> Tokenizer {
    let bc = byte_chars();
    let mut tokens: Vec<Vec<u8>> = (0..256).map(|b| bc[b].to_string().into_bytes()).collect();
    tokens.push(b"<|im_end|>".to_vec());
    tokens.push(b"<|im_start|>".to_vec());
    let mut types = vec![1i32; 256];
    types.extend([3, 3]);
    Tokenizer::new(VocabData {
        model: "gpt2".into(),
        pre: "qwen35".into(),
        tokens,
        token_types: types,
        eos_id: Some(IM_END),
        ..Default::default()
    })
    .unwrap()
}

/// After a newline, emits the bytes of "hello" then <|im_end|>.
struct Scripted {
    hist: Vec<u32>,
    snaps: std::collections::HashMap<SnapshotId, Vec<u32>>,
    next: SnapshotId,
}

impl Forward for Scripted {
    fn n_ctx(&self) -> usize {
        256
    }
    fn n_vocab(&self) -> usize {
        260
    }
    fn n_past(&self) -> usize {
        self.hist.len()
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.hist.extend_from_slice(tokens);
        // Continue "hello" after the last newline token.
        let nl = self
            .hist
            .iter()
            .rposition(|&t| t == b'\n' as u32)
            .map_or(0, |i| i + 1);
        let k = self.hist.len() - nl;
        let mut l = vec![0.0f32; 260];
        let next = b"hello".get(k).map(|&b| b as u32).unwrap_or(IM_END);
        l[next as usize] = 50.0;
        Ok(l)
    }
    fn reset(&mut self) {
        self.hist.clear();
    }
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        self.next += 1;
        self.snaps.insert(self.next, self.hist.clone());
        Ok(self.next)
    }
    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        self.hist = self.snaps[&id].clone();
        Ok(())
    }
    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }
}

fn engine() -> Arc<ModelEngine> {
    let fwd = Scripted {
        hist: vec![],
        snaps: Default::default(),
        next: 0,
    };
    let meta = ChatMeta {
        chat_template: Some("{{ messages }}".into()),
        bos_token: "<|im_end|>".into(),
        eos_token: "<|im_end|>".into(),
    };
    Arc::new(ModelEngine::new(
        Box::new(fwd),
        tiny_tokenizer(),
        meta,
        CacheConfig::default(),
    ))
}

#[test]
fn engine_generates_and_tokenizer_is_usable_inside_callback() {
    let e = engine();
    let prompt = e.tokenize(
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
        true,
    );
    assert_eq!(prompt[0], IM_START);
    assert!(prompt.contains(&IM_END));
    assert!(e.is_eog(IM_END));
    assert_eq!(e.n_ctx(), 256);
    assert_eq!(e.eos_token(), "<|im_end|>");

    let mut text = Vec::new();
    let e2 = e.clone();
    let p = GenParams {
        temperature: 0.0,
        max_tokens: 50,
        ..Default::default()
    };
    let (stats, reason) = e
        .generate(&prompt, &p, &mut |t| {
            // Would deadlock if these took the generation lock.
            assert!(!e2.is_eog(t));
            assert!(e2.n_ctx() > 0);
            let _ = e2.tokenize("x", false);
            text.extend(e2.token_bytes(t));
            true
        })
        .unwrap();
    assert_eq!(reason, StopReason::Eos);
    assert_eq!(text, b"hello");
    assert_eq!(stats.completion_tokens, 5);
    assert_eq!(stats.prompt_eval_tokens, prompt.len());
}

#[test]
fn concurrent_generate_calls_queue() {
    let e = engine();
    let prompt = e.tokenize("<|im_start|>user\nhi<|im_end|>\n", true);
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let e = e.clone();
            let prompt = prompt.clone();
            std::thread::spawn(move || {
                let p = GenParams {
                    temperature: 0.0,
                    max_tokens: 50,
                    ..Default::default()
                };
                let mut out = Vec::new();
                e.generate(&prompt, &p, &mut |t| {
                    out.push(t);
                    true
                })
                .unwrap();
                out
            })
        })
        .collect();
    for h in handles {
        assert_eq!(
            h.join().unwrap(),
            b"hello".iter().map(|&b| b as u32).collect::<Vec<_>>()
        );
    }
}

/// Ternary-Bonsai-2's vocab adds no BOS, renders every token as before, and
/// its message boundaries for the prompt cache are its EOG ids.
#[test]
fn qwen_vocab_adds_no_bos_and_keeps_eog_boundaries() {
    let e = engine();
    assert_eq!(e.add_bos_id(), None);
    assert_eq!(e.token_bytes(IM_START), b"<|im_start|>");
    assert_eq!(e.token_piece(IM_START, true), b"<|im_start|>");
    // a control token renders as nothing only when asked
    assert_eq!(e.token_piece(IM_START, false), b"");
    assert_eq!(e.token_piece(b'a' as u32, false), b"a");
    let tok = tiny_tokenizer();
    assert_eq!(bonsai_engine::message_boundaries(&tok), tok.eog_ids().to_vec());
}
