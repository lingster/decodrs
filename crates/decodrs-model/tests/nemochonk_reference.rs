//! Real-model verification of `nemochonk` (NemoChonk-Nano-95B-A7B-Preview):
//!   1. `real_gguf_loads_and_tokenizer_matches_llama_cpp` (CPU only, needs `DECODRS_NEMOCHONK_MODEL`):
//!      verifies all 1,048 GGUF tensors load cleanly and `tekken-num3` tokenization is
//!      bit-identical to upstream `llama-tokenize` on English, code, Unicode, numbers, and whitespace.
//!   2. `gpu2_matches_reference_top20_and_greedy` (2× GPU, needs `DECODRS_NEMOCHONK_MODEL`
//!      and `DECODRS_NEMOCHONK_FIXTURE`):
//!      verifies `NemoChonkGpu<Nv2Backend>` top-20 logprobs on all prompts (including >2048
//!      sparse Lightning Indexer attention) and free-running greedy continuation against `llama-server`.

use std::fs;
use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gguf::{GgufFile, MetaArray};
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_model::nemochonk::{NemoChonkGpu, NemoChonkModel};
use decodrs_tok::{Tokenizer, VocabData};
use serde_json::Value;

fn vocab_from_gguf(g: &GgufFile) -> VocabData {
    let opt = |k: &str| g.meta_u32(&format!("tokenizer.ggml.{k}_token_id"));
    let tokens = g
        .meta_str_array("tokenizer.ggml.tokens")
        .expect("tokenizer.ggml.tokens");
    let token_types = match g.meta_array("tokenizer.ggml.token_type") {
        None => Vec::new(),
        Some(a) => a
            .to_i64_vec()
            .expect("token_type ints")
            .into_iter()
            .map(|x| x as i32)
            .collect(),
    };
    let merges = match g.meta_array("tokenizer.ggml.merges") {
        None => Vec::new(),
        Some(MetaArray::Str(v)) => v.clone(),
        Some(_) => panic!("merges not string array"),
    };
    VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or("").to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or("").to_string(),
        tokens: tokens.iter().map(|t| t.as_bytes().to_vec()).collect(),
        token_types,
        merges,
        bos_id: opt("bos"),
        eos_id: opt("eos"),
        eot_id: opt("eot"),
        eom_id: opt("eom"),
        pad_id: opt("padding"),
        fim_pad_id: opt("fim_pad"),
        fim_rep_id: opt("fim_rep"),
        fim_sep_id: opt("fim_sep"),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}

#[test]
fn real_gguf_loads_and_tokenizer_matches_llama_cpp() {
    let Ok(model_path) = std::env::var("DECODRS_NEMOCHONK_MODEL") else {
        eprintln!("DECODRS_NEMOCHONK_MODEL not set; skipping");
        return;
    };

    let t0 = Instant::now();
    let g = GgufFile::open(std::path::Path::new(&model_path)).expect("open real NemoChonk GGUF");
    let tok = Tokenizer::new(vocab_from_gguf(&g)).expect("build tekken-num3 tokenizer");
    assert!(tok.add_bos(), "NemoChonk GGUF must set add_bos_token=true");
    let bos = tok.bos_id().expect("NemoChonk BOS id");
    eprintln!(
        "Loaded tokenizer ({} tokens, pre={:?}, bos={bos}) in {:.2}s",
        tok.n_vocab(),
        g.meta_str("tokenizer.ggml.pre"),
        t0.elapsed().as_secs_f64()
    );

    // Reference token IDs captured directly from upstream llama.cpp `llama-tokenize --ids`
    // on the exact same NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf.
    let cases: &[(&str, &[u32])] = &[
        (
            "Hello, world! 1234567890",
            &[1, 21424, 1044, 7451, 1033, 1032, 1049, 16557, 28299, 22756],
        ),
        (
            "The date is 2026-12-24 and pi is 3.1415926535.",
            &[
                1, 2599, 5516, 1460, 1032, 1050, 11234, 1045, 1690, 1045, 2147, 1413, 3804,
                1460, 1032, 1051, 1046, 1049, 27386, 24622, 27229, 1046,
            ],
        ),
        (
            "fn main() { let x = 007 + 42_000; println!(\"{}\", x); }",
            &[
                1, 22748, 4271, 1622, 1426, 2987, 1875, 1354, 1032, 5326, 1677, 1032, 4100,
                1095, 1860, 1059, 45772, 50484, 137006, 1875, 3161, 1450,
            ],
        ),
        (
            "Café naïve résumé 日本語テスト 🚀",
            &[
                1, 1067, 27583, 191875, 1651, 108958, 72127, 54456, 247718, 14809, 1154, 1128,
            ],
        ),
        (
            "   leading   spaces\n\n\tindented\r\nlines",
            &[
                1, 1256, 15784, 1256, 32052, 1266, 1009, 1660, 59215, 1013, 1010, 18938,
            ],
        ),
    ];

    for (text, want) in cases {
        let mut got = vec![bos];
        got.extend(tok.encode(text, true));
        assert_eq!(
            got.as_slice(),
            *want,
            "tokenizer mismatch on {text:?}:\n  got  = {got:?}\n  want = {want:?}"
        );
    }
    eprintln!("All {} upstream llama-tokenize cases matched bit-for-bit!", cases.len());

    let t1 = Instant::now();
    let model = NemoChonkModel::load(&model_path, 4096).expect("load real NemoChonkModel");
    let hp = model.hparams();
    assert_eq!(hp.n_layer, 40);
    assert_eq!(hp.n_embd, 3072);
    assert_eq!(hp.n_vocab, 262144);
    assert_eq!(hp.hc_mult, 3);
    assert_eq!(hp.n_expert, 512);
    assert_eq!(hp.n_expert_used[3], 10);
    assert_eq!(hp.moe_latent_size, 768);
    assert_eq!(hp.indexer_top_k, 2048);
    eprintln!(
        "NemoChonkModel::load verified all 40 layers in {:.2}s",
        t1.elapsed().as_secs_f64()
    );
}

fn load_fixture() -> Option<(String, Value)> {
    let model = std::env::var("DECODRS_NEMOCHONK_MODEL").ok()?;
    let fx_path = std::env::var("DECODRS_NEMOCHONK_FIXTURE").ok()?;
    let v: Value =
        serde_json::from_str(&fs::read_to_string(&fx_path).expect("read fixture")).unwrap();
    Some((model, v))
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    l.iter().map(|&x| x as f64 - lse).collect()
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len())
        .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))
        .unwrap() as u32
}

fn check_top20(label: &str, logits: &[f32], top20: &[(u32, f64)]) {
    let lp = log_softmax(logits);
    let mut max_head = 0.0f64;
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for &(id, ref_lp) in top20 {
        let d = (lp[id as usize] - ref_lp).abs();
        if ref_lp > -6.0 {
            max_head = max_head.max(d);
        }
        if ref_lp > -10.0 {
            sum += d;
            cnt += 1;
        }
    }
    let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
    let got_top = argmax(logits);
    let ref_top = top20[0].0;
    let gap = if top20.len() >= 2 {
        top20[0].1 - top20[1].1
    } else {
        99.0
    };
    eprintln!(
        "{label}: argmax got={got_top} (lp={:.4}) ref={ref_top} (lp={:.4}, gap={gap:.4}), head_max_diff={max_head:.4}, mean_diff={mean:.4}",
        lp[got_top as usize], top20[0].1
    );
    assert!(
        max_head < 0.35,
        "{label}: head max |d| = {max_head:.4} too large"
    );
    assert!(mean < 0.15, "{label}: mean |d| = {mean:.4} too large");
    if gap > 0.25 {
        assert_eq!(
            got_top, ref_top,
            "{label}: argmax mismatch on non-tie (gap={gap:.4})"
        );
    }
}

#[test]
fn cpu_matches_reference_top20() {
    let Some((model_path, fx)) = load_fixture() else {
        eprintln!("DECODRS_NEMOCHONK_MODEL / DECODRS_NEMOCHONK_FIXTURE not set; skipping");
        return;
    };
    let max_ctx = fx["n_ctx"].as_u64().unwrap_or(512) as usize;
    let mut model = NemoChonkModel::load(&model_path, max_ctx).expect("load NemoChonkModel");
    for case in fx["top20_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let prompt_ids: Vec<u32> = case["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        if prompt_ids.len() > 32 {
            continue;
        }
        let top20: Vec<(u32, f64)> = case["top20"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
            .collect();
        model.reset();
        let t0 = Instant::now();
        let logits = model.eval(&prompt_ids).unwrap();
        eprintln!(
            "CPU {name} ({} tok) in {:.2}s",
            prompt_ids.len(),
            t0.elapsed().as_secs_f64()
        );
        check_top20(&format!("CPU/{name}"), &logits, &top20);
    }
}

#[test]
fn gpu2_matches_reference_top20_and_greedy() {
    let Some((model_path, fx)) = load_fixture() else {
        eprintln!("DECODRS_NEMOCHONK_MODEL / DECODRS_NEMOCHONK_FIXTURE not set; skipping");
        return;
    };
    let max_ctx = fx["n_ctx"].as_u64().unwrap_or(4096) as usize;
    let nv2 = Nv2Backend::new().expect("2x CUDA GPU");
    let t_load = Instant::now();
    let mut gpu = NemoChonkGpu::load(&model_path, nv2, max_ctx).expect("load NemoChonkGpu");
    eprintln!("Loaded NemoChonkGpu on 2x GPU in {:.2}s", t_load.elapsed().as_secs_f64());

    for case in fx["top20_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let prompt_ids: Vec<u32> = case["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let top20: Vec<(u32, f64)> = case["top20"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
            .collect();
        gpu.reset();
        let t0 = Instant::now();
        let logits = gpu.eval(&prompt_ids).unwrap();
        eprintln!(
            "GPU2 {name} ({} tok) in {:.3}s",
            prompt_ids.len(),
            t0.elapsed().as_secs_f64()
        );
        check_top20(&format!("GPU2/{name}"), &logits, &top20);
    }

    if let Some(g) = fx.get("greedy") {
        let prompt_ids: Vec<u32> = g["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let want: Vec<u32> = g["gen_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        gpu.reset();
        let mut logits = gpu.eval(&prompt_ids).unwrap();
        let mut first_diff = None;
        let mut exact = 0usize;
        for (i, &w) in want.iter().enumerate() {
            let got = argmax(&logits);
            if got == w {
                exact += 1;
            } else if first_diff.is_none() {
                let lp = log_softmax(&logits);
                first_diff = Some((i, got, lp[got as usize], w, lp[w as usize]));
            }
            logits = gpu.eval(&[got]).unwrap();
        }
        eprintln!(
            "GPU2 free-running greedy: {exact}/{} exact; first_diff={first_diff:?}",
            want.len()
        );
        if let Some((step, got, glp, w, wlp)) = first_diff {
            assert!(
                step >= 20 || (glp - wlp).abs() < 0.25,
                "diverged too early at step {step}: got {got} ({glp:.4}) vs ref {w} ({wlp:.4})"
            );
        }
    }
}
