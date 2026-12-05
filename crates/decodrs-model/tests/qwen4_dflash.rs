//! Verifies `Qwen4Batch::eval_verify` + `commit_verify` O(1) recurrent-state
//! rollback against plain non-speculative `Qwen4Batch::eval` for every accepted
//! prefix length `m = 1..=8` on a tiny synthetic Qwen4 model (with GDN, PLE,
//! QSA attention, and MoE).

mod common;

use common::q4_driver::tiny_options;
use common::qwen4_tiny::tiny_qwen4_a3b;
use decodrs_api::Logits;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::spec::{PassCapture, PassRollback};
use decodrs_model::qwen4::batch::{Q4Entry, Qwen4Batch};

fn dense(l: Logits) -> Vec<f32> {
    match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("expected dense logits"),
    }
}

fn check_rollback<B: Qwen4Ops>(be: B) {
    let f = tiny_qwen4_a3b(77);
    let mut o = tiny_options();
    o.split = Some(usize::MAX);
    o.page_rows = 4;
    o.max_rows = 32;
    o.max_seq_rows = 32;
    o.max_seqs = 8;
    let mut b = Qwen4Batch::load(&f, be, &o).unwrap();
    let hp = b.hparams().clone();

    let cap_layers = vec![1, 2];
    let (cap_buf, mut rb) = {
        let be = b.backend();
        let cap_buf = be.alloc(o.max_rows * cap_layers.len() * hp.n_embd * 4).unwrap();
        let rb = PassRollback::new(be, &hp, 8).unwrap();
        (cap_buf, rb)
    };
    let mut cap = PassCapture { layers: cap_layers, buf: cap_buf };

    let prompt = [3u32, 7, 1, 9, 4, 2, 5];
    let verify = [8u32, 6, 0, 11, 2, 3, 10, 1];
    let tail = [12u32, 4, 9];
    let pages: Vec<u32> = (0..8).collect();

    for m in 1..=verify.len() {
        // 1. Plain reference: prompt + verify[..m] + tail
        b.seq_open(0, 0, None, 0).unwrap();
        let mut plain_seq = Vec::new();
        plain_seq.extend_from_slice(&prompt);
        plain_seq.extend_from_slice(&verify[..m]);
        let _ = b.eval(&[Q4Entry { seq: 0, pos: 0, tokens: &plain_seq, pages: &pages, logits: Some(0) }]).unwrap();
        let ref_tail = dense(
            b.eval(&[Q4Entry { seq: 0, pos: plain_seq.len(), tokens: &tail, pages: &pages, logits: Some(0) }]).unwrap()[0]
                .clone()
                .unwrap(),
        );
        b.seq_close(0);
        b.release(&pages, &[0]);

        // 2. Speculative: eval_capture(prompt) -> eval_verify(verify[..8]) -> commit_verify(m) -> eval(tail)
        b.seq_open(0, 0, None, 0).unwrap();
        let _ = b.eval_capture(Q4Entry { seq: 0, pos: 0, tokens: &prompt, pages: &pages, logits: Some(0) }, &mut cap).unwrap();
        let (v_logits, handle) = b.eval_verify(0, 1, prompt.len(), &verify, &pages, 0, &mut cap, &mut rb).unwrap();
        assert_eq!(v_logits.len(), verify.len());
        b.commit_verify(handle, m, &rb).unwrap();
        assert_eq!(b.pos(0), Some(prompt.len() + m));
        let got_tail = dense(
            b.eval(&[Q4Entry { seq: 0, pos: prompt.len() + m, tokens: &tail, pages: &pages, logits: Some(0) }]).unwrap()[0]
                .clone()
                .unwrap(),
        );
        b.seq_close(0);
        b.release(&pages, &[0, 1]);

        let max_d = ref_tail.iter().zip(&got_tail).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "rollback m={m}: tail logits max_diff={max_d}");
    }
}

#[test]
fn verify_and_rollback_match_plain_cpu() {
    check_rollback(CpuBackend::new());
}

#[test]
fn verify_and_rollback_match_plain_gpu() {
    let Some(be) = decodrs_gpu::nv::NvBackend::try_new() else {
        if std::env::var("DECODRS_REQUIRE_GPU").is_ok_and(|v| v != "0") {
            panic!("GPU required");
        }
        return;
    };
    check_rollback(be);
}
