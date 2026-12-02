//! Gemma 4 through `ModelEngine`, without the model: the vocab from the
//! committed mini fixture (`bonsai-tok/tests/fixtures/gemma4_mini.json`, the
//! real ids of every special token) and a fake pure-attention `Forward`.
//!
//! * BOS / special-token rendering / message boundaries of the Gemma vocab;
//! * [`Suppress`] (the vocab's `suppress_tokens`);
//! * the prompt cache on a multi-turn Gemma conversation: the second turn
//!   evaluates only the tokens after the cached prefix.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bonsai_api::{Engine, Forward, GenParams, Logits, SnapshotId, StopReason};
use bonsai_engine::{
    message_boundaries, CacheConfig, ChatMeta, ModelEngine, Resume, SnapKind, Suppress,
};
use bonsai_tok::{Tokenizer, TokenizerKind, VocabData};
use serde_json::Value;

const N_VOCAB: usize = 262_144;
const BOS: u32 = 2;
const TURN: u32 = 105; // <|turn>, control
const TURN_END: u32 = 106; // <turn|>, control, EOG
const CHANNEL: u32 = 100; // <|channel>, user-defined
const TOOL_RESPONSE_END: u32 = 51; // <tool_response|>

fn mini_tokenizer() -> Tokenizer {
    let v: Value = serde_json::from_str(include_str!(
        "../../bonsai-tok/tests/fixtures/gemma4_mini.json"
    ))
    .unwrap();
    let n = v["n_vocab"].as_u64().unwrap() as usize;
    let mut tokens = vec![Vec::new(); n];
    let mut token_types = vec![1; n];
    for (id, tt) in v["tokens"].as_object().unwrap() {
        let id: usize = id.parse().unwrap();
        tokens[id] = tt[0].as_str().unwrap().as_bytes().to_vec();
        token_types[id] = tt[1].as_i64().unwrap() as i32;
    }
    let merges = v["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m.as_str().unwrap().to_string())
        .collect();
    Tokenizer::new(VocabData {
        model: "gemma4".into(),
        pre: String::new(),
        tokens,
        token_types,
        merges,
        bos_id: Some(BOS),
        eos_id: Some(1),
        add_bos: true,
        ..Default::default()
    })
    .unwrap()
}

/// What the fake model generates after a given prompt prefix.
type Script = Arc<Mutex<Vec<(Vec<u32>, Vec<u32>)>>>;

/// Pure attention: the state is the token history; a snapshot is a copy of
/// it, restore returns to exactly that position (like `Gemma4Forward`).
struct Attn {
    hist: Vec<u32>,
    snaps: HashMap<SnapshotId, Vec<u32>>,
    next: SnapshotId,
    /// `(position, n_tokens)` of every eval.
    evals: Arc<Mutex<Vec<(usize, usize)>>>,
    script: Script,
}

impl Attn {
    fn logits(&self) -> Vec<f32> {
        let mut next = TURN_END;
        for (prefix, out) in self.script.lock().unwrap().iter() {
            if self.hist.len() >= prefix.len() && self.hist[..prefix.len()] == prefix[..] {
                next = out.get(self.hist.len() - prefix.len()).copied().unwrap_or(TURN_END);
            }
        }
        let mut l = vec![0.0f32; N_VOCAB];
        l[next as usize] = 10.0;
        l
    }
}

impl Forward for Attn {
    fn n_ctx(&self) -> usize {
        4096
    }
    fn n_vocab(&self) -> usize {
        N_VOCAB
    }
    fn n_past(&self) -> usize {
        self.hist.len()
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.evals.lock().unwrap().push((self.hist.len(), tokens.len()));
        self.hist.extend_from_slice(tokens);
        Ok(self.logits())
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
        self.hist = self.snaps.get(&id).ok_or("unknown snapshot")?.clone();
        Ok(())
    }
    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }
}

struct Rig {
    engine: ModelEngine,
    evals: Arc<Mutex<Vec<(usize, usize)>>>,
    script: Script,
}

fn rig() -> Rig {
    let evals = Arc::new(Mutex::new(Vec::new()));
    let script: Script = Arc::new(Mutex::new(Vec::new()));
    let fwd = Attn {
        hist: Vec::new(),
        snaps: HashMap::new(),
        next: 0,
        evals: evals.clone(),
        script: script.clone(),
    };
    let meta = ChatMeta {
        chat_template: None,
        bos_token: "<bos>".into(),
        eos_token: "<eos>".into(),
    };
    let cache = CacheConfig {
        // small enough that the test is about message structure, not chunks
        snapshot_interval: 0,
        ..CacheConfig::default()
    };
    Rig {
        engine: ModelEngine::new(Box::new(fwd), mini_tokenizer(), meta, cache),
        evals,
        script,
    }
}

impl Rig {
    /// `[BOS] + tokenize(text)`, as the server tokenizes a chat prompt.
    fn prompt(&self, text: &str) -> Vec<u32> {
        let mut p: Vec<u32> = self.engine.add_bos_id().into_iter().collect();
        p.extend(self.engine.tokenize(text, true));
        p
    }

    /// Greedy generation; returns (text, prompt tokens evaluated).
    fn run(&self, prompt: &[u32], output: &str) -> (String, usize) {
        let out = self.engine.tokenize(output, true);
        self.script.lock().unwrap().push((prompt.to_vec(), out));
        self.evals.lock().unwrap().clear();
        let p = GenParams {
            temperature: 0.0,
            max_tokens: 100,
            ..Default::default()
        };
        let mut text = Vec::new();
        let (stats, reason) = self
            .engine
            .generate(prompt, &p, &mut |t| {
                text.extend(self.engine.token_bytes(t));
                true
            })
            .unwrap();
        assert_eq!(reason, StopReason::Eos);
        // the first eval starts where the cache left off
        let first = self.evals.lock().unwrap()[0].0;
        assert_eq!(first, prompt.len() - stats.prompt_eval_tokens);
        (String::from_utf8(text).unwrap(), stats.prompt_eval_tokens)
    }

    fn resume(&self) -> Resume {
        self.engine.session().last_resume().clone()
    }
}

#[test]
fn gemma_vocab_bos_pieces_and_boundaries() {
    let tok = mini_tokenizer();
    assert_eq!(tok.kind(), TokenizerKind::Gemma4);
    let r = rig();
    let e = &r.engine;
    // llama.cpp forces add_bos for gemma4; tokenize itself never adds it
    assert_eq!(e.add_bos_id(), Some(BOS));
    assert_eq!(e.tokenize("<bos>x", true)[0], BOS);
    assert_ne!(e.tokenize("Hi", true)[0], BOS);
    // control tokens render as nothing without `special`, user-defined ones always
    assert_eq!(e.token_bytes(TURN), b"<|turn>");
    assert_eq!(e.token_piece(TURN, true), b"<|turn>");
    assert_eq!(e.token_piece(TURN, false), b"");
    assert_eq!(e.token_piece(BOS, false), b"");
    assert_eq!(e.token_piece(CHANNEL, false), b"<|channel>");
    // stop tokens
    assert!(e.is_eog(TURN_END) && e.is_eog(1) && e.is_eog(50));
    // message boundaries: end of turn and end of tool response
    let mut b = message_boundaries(&tok);
    b.sort_unstable();
    assert_eq!(b, vec![TOOL_RESPONSE_END, TURN_END]);
}

#[test]
fn second_turn_resumes_from_cached_prefix_thinking_on() {
    let r = rig();
    let sys = "<|turn>system\n<|think|>\n<turn|>\n";
    let p1 = r.prompt(&format!("{sys}<|turn>user\nHi<turn|>\n<|turn>model\n"));
    let (text, n_eval) = r.run(&p1, "<|channel>thought\nhmm<channel|>Hello!");
    assert_eq!(text, "<|channel>thought\nhmm<channel|>Hello!");
    assert_eq!(n_eval, p1.len());
    assert_eq!(r.resume(), Resume::Reset);
    // snapshots: after the system turn, after the user turn, end of prompt
    let snaps: Vec<(usize, SnapKind)> = r
        .engine
        .session()
        .snapshots()
        .iter()
        .map(|s| (s.pos, s.kind))
        .collect();
    let sys_end = r.prompt(sys).len() - 1; // up to and including <turn|>
    let user_end = p1.len() - 4; // before "\n<|turn>model\n"
    assert_eq!(
        snaps,
        vec![
            (sys_end, SnapKind::System),
            (user_end, SnapKind::Tail),
            (p1.len(), SnapKind::End)
        ]
    );

    // The template drops the reasoning from history, so the live state
    // (prompt + generated thought) diverges right after the first prompt:
    // resume from its End snapshot and evaluate only the new tokens.
    let p2 = r.prompt(&format!(
        "{sys}<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nAgain<turn|>\n<|turn>model\n"
    ));
    assert_eq!(p2[..p1.len()], p1[..]);
    let (_, n_eval) = r.run(&p2, "Hi again");
    assert_eq!(r.resume(), Resume::Snapshot(p1.len(), SnapKind::End));
    assert_eq!(n_eval, p2.len() - p1.len());

    // Third turn: the history now matches what was generated (no
    // reasoning), so the live state itself is the prefix.
    let p3 = r.prompt(&format!(
        "{sys}<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nAgain<turn|>\n<|turn>model\nHi again<turn|>\n<|turn>user\nBye<turn|>\n<|turn>model\n"
    ));
    let live = p2.len() + r.engine.tokenize("Hi again", true).len();
    let (_, n_eval) = r.run(&p3, "Bye!");
    assert_eq!(r.resume(), Resume::Live(live));
    assert_eq!(n_eval, p3.len() - live);
}

#[test]
fn second_turn_resumes_after_last_user_turn_thinking_off() {
    let r = rig();
    // thinking off: the generation prompt carries an empty thought channel,
    // which the next turn's history does not, so the End snapshot is not a
    // prefix; the one after the user's <turn|> is (4 tokens earlier).
    let p1 = r.prompt("<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    r.run(&p1, "Hello!");
    let p2 = r.prompt(
        "<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nAgain<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
    );
    let tail = r.prompt("<|turn>user\nHi<turn|>").len();
    let (_, n_eval) = r.run(&p2, "Hi");
    // (the first message boundary, so planned as the System snapshot)
    assert_eq!(r.resume(), Resume::Snapshot(tail, SnapKind::System));
    assert_eq!(n_eval, p2.len() - tail);

    // an exact retry resumes after the last user turn (its Tail snapshot)
    // and evaluates only the generation prompt again
    let (_, n_eval) = r.run(&p2, "Hi");
    let tail2 = r
        .prompt("<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nAgain<turn|>")
        .len();
    assert_eq!(r.resume(), Resume::Snapshot(tail2, SnapKind::Tail));
    assert_eq!(n_eval, p2.len() - tail2);
}

#[test]
fn tool_round_trip_resumes_at_tool_call() {
    let r = rig();
    let head = "<|turn>system\n<|tool>declaration:f{}<tool|><turn|>\n<|turn>user\nGo<turn|>\n<|turn>model\n";
    let p1 = r.prompt(head);
    // the model calls the tool; <|tool_response> is a stop token
    let (text, _) = r.run(&p1, "<|tool_call>call:f{}<tool_call|><|tool_response>");
    assert_eq!(text, "<|tool_call>call:f{}<tool_call|>");
    let p2 = r.prompt(&format!(
        "{head}<|tool_call>call:f{{}}<tool_call|><|tool_response>response:f{{value:<|\"|>ok<|\"|>}}<tool_response|>"
    ));
    let (_, n_eval) = r.run(&p2, "Done.");
    // the live state (prompt + tool call) is a prefix of the next prompt
    let live = p1.len() + r.engine.tokenize("<|tool_call>call:f{}<tool_call|>", true).len();
    assert_eq!(r.resume(), Resume::Live(live));
    assert_eq!(n_eval, p2.len() - live);
}

/// A forward pass returning fixed logits, for the `Suppress` adapter.
struct Fixed(Vec<f32>);

impl Forward for Fixed {
    fn n_ctx(&self) -> usize {
        8
    }
    fn n_vocab(&self) -> usize {
        self.0.len()
    }
    fn n_past(&self) -> usize {
        0
    }
    fn eval(&mut self, _: &[u32]) -> Result<Vec<f32>, String> {
        Ok(self.0.clone())
    }
    fn reset(&mut self) {}
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        Ok(0)
    }
    fn restore(&mut self, _: SnapshotId) -> Result<(), String> {
        Ok(())
    }
    fn drop_snapshot(&mut self, _: SnapshotId) {}
    fn eval_k(&mut self, _: &[u32], k: usize) -> Result<Logits, String> {
        let mut v: Vec<(u32, f32)> = self.0.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.truncate(k);
        Ok(Logits::Sparse(v))
    }
}

#[test]
fn suppressed_tokens_are_never_the_best() {
    let l = vec![0.0, 5.0, 9.0, 1.0, 8.0];
    // dense: -inf on the suppressed ids (out-of-range ids are ignored)
    let mut s = Suppress::new(Box::new(Fixed(l.clone())), vec![4, 2, 99]);
    assert_eq!(s.ids(), &[2, 4]);
    let d = s.eval(&[0]).unwrap();
    assert_eq!(d[2], f32::NEG_INFINITY);
    assert_eq!(d[4], f32::NEG_INFINITY);
    assert_eq!(d[1], 5.0);
    // top-k: asks the inner pass for k + n_suppressed, then drops them
    match s.eval_k(&[0], 1).unwrap() {
        Logits::Sparse(v) => assert_eq!(v, vec![(1, 5.0)]),
        other => panic!("{other:?}"),
    }
    // nothing to suppress: not wrapped
    let w = Suppress::wrap(Box::new(Fixed(l)), vec![]);
    assert!(matches!(w.eval_k_probe(), Logits::Sparse(v) if v[0].0 == 2));
}

trait Probe {
    fn eval_k_probe(self) -> Logits;
}

impl Probe for Box<dyn Forward> {
    fn eval_k_probe(mut self) -> Logits {
        self.eval_k(&[0], 1).unwrap()
    }
}
