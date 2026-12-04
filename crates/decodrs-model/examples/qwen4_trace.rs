//! Per-checkpoint sums of the qwen4exp CPU reference, to line up with a
//! `llama-eval-callback` dump of the same tokens (its `sum = ` lines):
//!
//! ```text
//! cargo run --release -p decodrs-model --example qwen4_trace -- MODEL.gguf [--f16-cache] [--rows NAME] ID ID ID ...
//! ```
//!
//! Prints `name-layer sum` for every checkpoint (upstream names where they
//! exist: `model.input_embed`, `ple_embd`, `l_last-N`, `result_output`; the
//! last block's `l_last` is printed for the last token only, as upstream
//! crops the outputs before it).

use decodrs_model::inkling::TraceItem;
use decodrs_model::qwen4::Qwen4Model;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = &args[0];
    let f16 = args.iter().any(|a| a == "--f16-cache");
    let ids: Vec<u32> = args[1..].iter().filter(|a| a.parse::<u32>().is_ok()).map(|a| a.parse().unwrap()).collect();
    let m = Qwen4Model::load(path).expect("load");
    let n_layer = m.hparams().n_layer;
    let mut st = m.new_state();
    st.f16_cache = f16;
    // `--rows NAME`: print every row of that checkpoint instead of its sum
    let rows_of = args.iter().position(|a| a == "--rows").map(|i| args[i + 1].clone());
    let mut cb = |it: TraceItem<'_>| {
        if rows_of.as_deref() == Some(it.name) {
            let w = it.data.len() / it.n_tokens;
            for (t, r) in it.data.chunks_exact(w).enumerate() {
                println!("{}-{} row {t} {r:?}", it.name, it.slot.unwrap_or(0));
            }
            return;
        }
        let data = if it.name == "l_last" && it.slot == Some(n_layer - 1) {
            &it.data[it.data.len() - it.data.len() / it.n_tokens..]
        } else {
            it.data
        };
        let sum: f64 = data.iter().map(|&x| x as f64).sum();
        match it.slot {
            Some(l) => println!("{}-{l} {sum:.6}", it.name),
            None => println!("{} {sum:.6}", it.name),
        }
    };
    m.eval_traced(&mut st, &ids, Some(&mut cb));
}
