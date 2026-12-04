//! Measurement, not a gate: the sparse-attention pool selection of the CPU
//! reference at the last position of a long Qwen4-35B-A3B prompt, with the
//! cache rounded to f16 (the gate's setting) and kept in f32. Per attention
//! block: how many of the selected pools differ, the margin at the budget
//! edge (last pool in minus best pool out) and the largest score change.
//! `DECODRS_Q4_POOL_DUMP=dir` writes each run's selected pool ids (one line
//! per block, ascending) to `dir/pools-f16.txt` and `pools-f32.txt`.
//!
//! ```text
//! DECODRS_QWEN4_35B_MODEL=... [DECODRS_Q4_POOL_PROMPT=p10000_chat] RAYON_NUM_THREADS=8 \
//!     cargo test --release -p decodrs-model --test qwen4_35b_pools -- --ignored --nocapture
//! ```

#[path = "common/qwen4.rs"]
mod q4;

use decodrs_model::inkling::TraceItem;
use decodrs_model::qwen4::model::CHUNK;
use decodrs_model::qwen4::Qwen4Model;
use q4::{ids, top_of};

/// `(block, score of every pool the last token sees)` per attention block, and the logits.
fn run(m: &Qwen4Model, toks: &[u32], f16: bool) -> (Vec<(usize, Vec<f32>)>, Vec<f32>) {
    let mut st = m.new_state();
    st.f16_cache = f16;
    // every chunk but the last untraced (the trace costs a score pass per token), chunked as eval() does
    let split = (toks.len() - 1) / CHUNK * CHUNK;
    if split > 0 {
        m.eval(&mut st, &toks[..split]);
    }
    let mut rows = Vec::new();
    let mut cb = |it: TraceItem<'_>| {
        if it.name == "indexer_scores_last" {
            rows.push((it.slot.unwrap(), it.data.to_vec()));
        }
    };
    let logits = m.eval_traced(&mut st, &toks[split..], Some(&mut cb));
    (rows, logits)
}

/// The `n_top` best pools (ties to the lower index), ascending, and the edge margin.
fn select(s: &[f32], n_top: usize) -> (Vec<usize>, f32) {
    let mut idx: Vec<usize> = (0..s.len()).collect();
    idx.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    let margin = if s.len() > n_top { s[idx[n_top - 1]] - s[idx[n_top]] } else { f32::INFINITY };
    idx.truncate(n_top);
    idx.sort_unstable();
    (idx, margin)
}

#[test]
#[ignore]
fn pool_selection_f16_vs_f32() {
    let Some(p) = std::env::var_os("DECODRS_QWEN4_35B_MODEL") else { return };
    let m = Qwen4Model::load(p).expect("load");
    let name = std::env::var("DECODRS_Q4_POOL_PROMPT").unwrap_or_else(|_| "p10000_chat".into());
    let f: serde_json::Value = serde_json::from_str(include_str!("fixtures/qwen4_35b/next_token_top20.json")).unwrap();
    let c = &f["cases"][name.as_str()];
    let (toks, top) = (ids(&c["prompt_ids"]), top_of(&c["top20"]));
    let hp = m.hparams();
    let n_top = hp.idx_top_k / hp.kpool();
    let ((a, la), (b, lb)) = std::thread::scope(|s| {
        let h = s.spawn(|| run(&m, &toks, true));
        let b = run(&m, &toks, false);
        (h.join().unwrap(), b)
    });
    for (tag, l) in [("f16", &la), ("f32", &lb)] {
        let (head, mean) = q4::distance(&q4::log_softmax(l), &top);
        eprintln!("{name} {tag} cache: head max |d| {head:.4}, mean |d| {mean:.4}, argmax {}", q4::argmax(l));
    }
    let dump = std::env::var("DECODRS_Q4_POOL_DUMP").ok();
    let (mut fa, mut fb) = (String::new(), String::new());
    for ((il, sa), (_, sb)) in a.iter().zip(&b) {
        let ((ia, ma), (ib, mb)) = (select(sa, n_top), select(sb, n_top));
        let differ = ia.iter().filter(|j| !ib.contains(j)).count();
        let worst = sa.iter().zip(sb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let top_score = sa.iter().cloned().fold(0.0f32, f32::max);
        eprintln!("block {il:2}: {} pools visible, {n_top} selected; {differ} differ between f16 and f32; edge margin f16 {ma:.3e}, f32 {mb:.3e}; max |score change| {worst:.3e} (scores up to {top_score:.3})", sa.len());
        let line = |v: &[usize]| format!("block {il}: {}\n", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
        fa += &line(&ia);
        fb += &line(&ib);
    }
    if let Some(d) = dump {
        std::fs::write(format!("{d}/pools-f16.txt"), fa).unwrap();
        std::fs::write(format!("{d}/pools-f32.txt"), fb).unwrap();
    }
}
