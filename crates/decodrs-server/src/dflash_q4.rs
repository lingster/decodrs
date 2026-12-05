//! Single-stream DFlash2 speculative decoding [`Engine`] for `qwen4exp`
//! (activated when `DECODRS_Q4_DFLASH=/path/to/Qwen4-35B-A3B-Dflash2.gguf` is set).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use decodrs_api::{Engine, EngineMetric, GenParams, GenStats, StopReason};
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::dflash::session::DFlashSession;
use decodrs_sched::Vocab;

use crate::sched_engine::Tok;

pub struct Q4DFlashEngine<B: Qwen4Ops + Send + 'static> {
    sess: Mutex<DFlashSession<B>>,
    tok: Tok,
    n_ctx: usize,
    proposed: AtomicU64,
    accepted: AtomicU64,
    steps: AtomicU64,
}

impl<B: Qwen4Ops + Send + 'static> Q4DFlashEngine<B> {
    pub fn new(sess: DFlashSession<B>, tok: Tok) -> Self {
        let n_ctx = sess.target.layout().n_ctx;
        Self {
            sess: Mutex::new(sess),
            tok,
            n_ctx,
            proposed: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
            steps: AtomicU64::new(0),
        }
    }
}

impl<B: Qwen4Ops + Send + 'static> Engine for Q4DFlashEngine<B> {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.tokenize(text, parse_special)
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.tok.token_bytes(token)
    }
    fn is_eog(&self, token: u32) -> bool {
        self.tok.is_eog(token)
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn chat_template(&self) -> Option<String> {
        self.tok.chat_template()
    }
    fn bos_token(&self) -> String {
        self.tok.bos_token()
    }
    fn eos_token(&self) -> String {
        self.tok.eos_token()
    }

    fn generate(&self, prompt: &[u32], params: &GenParams, on_token: &mut dyn FnMut(u32) -> bool) -> Result<(GenStats, StopReason), String> {
        let mut sess = self.sess.lock().map_err(|_| "dflash2 engine lock poisoned".to_string())?;
        let ignore_eos = params.ignore_eos;
        let mut hit_eos = false;
        let mut cancelled = false;
        let (out, st) = sess.generate_greedy(
            prompt,
            params.max_tokens,
            |t| {
                if !ignore_eos && self.tok.is_eog(t) {
                    hit_eos = true;
                    true
                } else {
                    false
                }
            },
            |t| {
                if !on_token(t) {
                    cancelled = true;
                    false
                } else {
                    true
                }
            },
        )?;
        self.proposed.fetch_add(st.draft_proposed as u64, Ordering::Relaxed);
        self.accepted.fetch_add(st.draft_accepted as u64, Ordering::Relaxed);
        self.steps.fetch_add(st.verify_steps as u64, Ordering::Relaxed);
        let reason = if cancelled {
            StopReason::Cancelled
        } else if hit_eos {
            StopReason::Eos
        } else {
            StopReason::Length
        };
        let stats = GenStats {
            prompt_tokens: prompt.len(),
            prompt_eval_tokens: prompt.len(),
            prompt_ms: st.prompt_ms,
            completion_tokens: out.len(),
            completion_ms: st.decode_ms,
            draft_tokens: st.draft_proposed,
            draft_accepted: st.draft_accepted,
        };
        Ok((stats, reason))
    }

    fn metrics(&self) -> Vec<EngineMetric> {
        vec![
            EngineMetric {
                name: "decodrs_dflash_draft_proposed_total",
                help: "Total DFlash2 speculative draft tokens proposed.",
                counter: true,
                label: None,
                value: self.proposed.load(Ordering::Relaxed) as f64,
            },
            EngineMetric {
                name: "decodrs_dflash_draft_accepted_total",
                help: "Total DFlash2 speculative draft tokens accepted.",
                counter: true,
                label: None,
                value: self.accepted.load(Ordering::Relaxed) as f64,
            },
            EngineMetric {
                name: "decodrs_dflash_verify_steps_total",
                help: "Total DFlash2 speculative verification passes.",
                counter: true,
                label: None,
                value: self.steps.load(Ordering::Relaxed) as f64,
            },
        ]
    }
}
