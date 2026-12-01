//! Checks against the original llama.cpp fork (`llama-server`, commit 285542d,
//! `-ngl 0 -c 4096`) for the real model. Skipped unless `BONSAI_MODEL` points
//! at `Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf`:
//!
//! ```text
//! BONSAI_MODEL=/path/to/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf \
//!     cargo test --release -p bonsai-model --test reference -- --nocapture
//! ```
//!
//! The fixtures below were captured from the reference server with
//! `POST /tokenize {"content": .., "parse_special": true}` and
//! `POST /completion {"prompt": [ids], "n_predict": 1, "temperature": 0,
//! "n_probs": 20, "cache_prompt": false, "post_sampling_probs": false}`
//! (`tokens_evaluated` confirmed that no BOS is prepended).
//!
//! Tolerances: the reference quantises activations to 8 bits before every
//! ternary mat-vec, which makes its logprobs noisy at the 1e-2 level (see the
//! crate docs, "Numerics"); deep-tail tokens (logprob < -7) are noisier still.

use std::sync::OnceLock;

use bonsai_model::{CpuModel, Numerics};

struct Fixture {
    name: &'static str,
    /// What the prompt is (the text itself went through the server tokenizer).
    #[allow(dead_code)]
    what: &'static str,
    tokens: &'static [u32],
    /// Reference top-20 `(token id, logprob)`, most likely first.
    top: &'static [(u32, f32)],
}

const ONE_TOKEN: Fixture = Fixture {
    name: "ONE_TOKEN",
    what: "\"Hello\"",
    tokens: &[9419],
    top: &[
        (11, -1.63812),
        (13, -2.91633),
        (198, -3.43313),
        (25, -3.66554),
        (220, -3.66789),
        (318, -4.25406),
        (30, -4.50496),
        (321, -4.51261),
        (271, -4.59059),
        (314, -4.63091),
        (26, -4.9901),
        (310, -5.00216),
        (279, -5.06388),
        (12, -5.12334),
        (579, -5.1693),
        (303, -5.2454),
        (1076, -5.2909),
        (364, -5.29389),
        (264, -5.44205),
        (471, -5.76367),
    ],
};

const PLAIN_TEXT: Fixture = Fixture {
    name: "PLAIN_TEXT",
    what: "plain text: \"The three primary colors are red, yellow and blue. Mixing red and yellow gives orange, mixing yellow and blue gives\"",
    tokens: &[
        760, 2250, 5839, 7736, 513, 2438, 11, 13358, 321, 6105, 13, 93261, 2438, 321, 13358,
        6486, 18016, 11, 25936, 13358, 321, 6105, 6486,
    ],
    top: &[
        (5983, -0.00871463),
        (3000, -6.88182),
        (6105, -7.14112),
        (1076, -7.17365),
        (198, -7.25657),
        (264, -7.60735),
        (13358, -7.68823),
        (271, -7.93592),
        (7592, -8.14476),
        (18016, -8.36947),
        (91338, -8.73315),
        (49199, -8.75346),
        (2972, -8.96594),
        (248046, -9.06386),
        (2423, -9.0852),
        (40341, -9.22942),
        (328, -9.23631),
        (279, -9.30416),
        (19177, -9.32535),
        (318, -9.35568),
    ],
};

const CHAT_SHORT: Fixture = Fixture {
    name: "CHAT_SHORT",
    what: "chat: user \"What is the capital of France?\" + assistant header + \"<think>\\n\"",
    tokens: &[
        248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198,
        248068, 198,
    ],
    top: &[
        (760, -0.00191777),
        (90700, -6.69491),
        (1919, -8.13673),
        (1421, -8.93458),
        (77264, -9.75833),
        (15893, -9.89459),
        (40, -11.4087),
        (9764, -11.5844),
        (13784, -11.9361),
        (2381, -12.4002),
        (8160, -12.4439),
        (1596, -12.45),
        (623, -12.5599),
        (3710, -12.6034),
        (32, -12.6156),
        (248069, -12.7067),
        (3733, -12.71),
        (79420, -12.7445),
        (85797, -12.9041),
        (31248, -13.0231),
    ],
};

const CHAT_LONG: Fixture = Fixture {
    name: "CHAT_LONG",
    what: "chat: system prompt + a ~180 token user message about Rust with a code block + assistant header with an empty think block",
    tokens: &[
        248045, 8678, 198, 2523, 513, 264, 16097, 17313, 421, 10926, 4602, 883, 3061, 14246, 13,
        248046, 198, 248045, 846, 198, 760, 32671, 15019, 3992, 34475, 4779, 6925, 1973, 264,
        25053, 30901, 539, 59724, 14834, 321, 50804, 5426, 506, 18612, 854, 13, 8618, 869, 682,
        264, 3074, 6171, 11, 321, 948, 279, 6171, 5601, 680, 314, 6676, 279, 869, 369, 11878,
        13, 42618, 1902, 2496, 680, 24037, 279, 795, 781, 1406, 310, 11, 321, 506, 866, 2574,
        854, 488, 628, 599, 2892, 799, 24983, 5604, 466, 866, 1324, 314, 49835, 14619, 13, 4081,
        5426, 5190, 795, 19963, 11, 88463, 26564, 321, 1923, 69031, 13, 733, 12503, 11, 351,
        992, 32530, 383, 46194, 24559, 11, 7539, 26564, 321, 43015, 1680, 430, 27526, 5370, 11,
        1345, 5805, 321, 7693, 958, 43900, 25053, 49716, 421, 6355, 17548, 2942, 321, 4779,
        29997, 364, 18554, 13, 271, 8160, 369, 264, 2526, 709, 25, 271, 8556, 2542, 51532, 25,
        43112, 72, 18, 17, 2387, 1411, 585, 18, 17, 313, 198, 262, 1042, 5041, 2702, 283, 220,
        15, 26, 198, 262, 364, 830, 303, 11604, 313, 198, 285, 2702, 1373, 830, 26, 198, 262,
        333, 198, 262, 2702, 198, 92, 271, 814, 20139, 303, 1330, 22157, 1092, 411, 709, 1503,
        321, 3315, 424, 1362, 16000, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069,
        271,
    ],
    top: &[
        (1919, -0.472073),
        (760, -1.054),
        (2064, -3.94301),
        (1061, -6.97601),
        (63, -7.22443),
        (623, -7.2317),
        (9175, -7.25847),
        (561, -7.88965),
        (71093, -8.32874),
        (332, -8.43494),
        (16, -8.67326),
        (8917, -8.74862),
        (40, -8.92013),
        (49, -9.23973),
        (3710, -9.30448),
        (8160, -9.39573),
        (12, -9.45438),
        (4639, -9.49856),
        (2592, -9.60896),
        (32, -9.65871),
    ],
};

/// The model, loaded once for the whole test binary; `None` when
/// `BONSAI_MODEL` is unset (tests then pass trivially).
fn model() -> Option<&'static CpuModel> {
    static MODEL: OnceLock<Option<CpuModel>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let Some(path) = std::env::var_os("BONSAI_MODEL") else {
                eprintln!("BONSAI_MODEL not set; skipping real-model tests");
                return None;
            };
            Some(CpuModel::load(path).expect("load BONSAI_MODEL"))
        })
        .as_ref()
}

/// log-softmax over the full vocabulary, in f64.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max
        + logits
            .iter()
            .map(|&l| (l as f64 - max).exp())
            .sum::<f64>()
            .ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

fn top_ids(logits: &[f32], n: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    idx.truncate(n);
    idx
}

struct Agreement {
    top1_delta: f64,
    mean_abs: f64,
    max_abs: f64,
    overlap: usize,
}

fn compare(fx: &Fixture, logits: &[f32], label: &str) -> Agreement {
    let lp = log_softmax(logits);
    let mine = top_ids(logits, fx.top.len());
    assert_eq!(
        mine[0], fx.top[0].0,
        "{} ({label}): argmax differs from the reference",
        fx.name
    );
    let deltas: Vec<f64> = fx
        .top
        .iter()
        .map(|&(id, r)| lp[id as usize] - r as f64)
        .collect();
    let a = Agreement {
        top1_delta: deltas[0],
        mean_abs: deltas.iter().map(|d| d.abs()).sum::<f64>() / deltas.len() as f64,
        max_abs: deltas.iter().map(|d| d.abs()).fold(0.0, f64::max),
        overlap: fx.top.iter().filter(|(id, _)| mine.contains(id)).count(),
    };
    eprintln!(
        "{:<11} {:>3} tokens ({label}): argmax {} ok, top-20 overlap {}/20, top-1 dlogprob {:+.5}, \
         mean|d| {:.5}, max|d| {:.5}",
        fx.name,
        fx.tokens.len(),
        mine[0],
        a.overlap,
        a.top1_delta,
        a.mean_abs,
        a.max_abs
    );
    a
}

fn assert_close(a: &Agreement, fx: &Fixture) {
    assert!(a.overlap >= 18, "{}: top-20 overlap {}", fx.name, a.overlap);
    assert!(
        a.top1_delta.abs() < 0.02,
        "{}: top-1 logprob off by {}",
        fx.name,
        a.top1_delta
    );
    assert!(
        a.mean_abs < 0.06,
        "{}: mean |dlogprob| {}",
        fx.name,
        a.mean_abs
    );
    assert!(
        a.max_abs < 0.15,
        "{}: max |dlogprob| {}",
        fx.name,
        a.max_abs
    );
}

#[test]
fn hparams_of_the_real_model() {
    let Some(model) = model() else { return };
    let hp = model.hparams();
    assert_eq!(hp.arch, "qwen35");
    assert_eq!((hp.n_vocab, hp.n_embd, hp.n_ff), (248320, 5120, 17408));
    assert_eq!((hp.n_layer, hp.n_layer_all, hp.n_layer_nextn), (64, 65, 1));
    assert_eq!((hp.n_head, hp.n_head_kv), (24, 4));
    assert_eq!(
        (hp.n_embd_head_k, hp.n_embd_head_v, hp.n_rot),
        (256, 256, 64)
    );
    assert_eq!(hp.rope_sections, [11, 11, 10, 0]);
    assert_eq!(hp.rope_freq_base, 1e7);
    assert_eq!(hp.f_norm_rms_eps, 1e-6);
    assert_eq!(
        (
            hp.ssm_d_conv,
            hp.ssm_d_state,
            hp.ssm_n_group,
            hp.ssm_dt_rank,
            hp.ssm_d_inner
        ),
        (4, 128, 16, 48, 6144)
    );
    assert_eq!(hp.full_attention_interval, 4);
    for il in 0..64 {
        assert_eq!(hp.is_recurrent(il), il % 4 != 3, "layer {il}");
    }
    assert_eq!((hp.n_embd_attn(), hp.n_embd_kv()), (6144, 1024));
    assert_eq!(
        (hp.gdn_key_dim(), hp.gdn_value_dim(), hp.gdn_conv_dim()),
        (2048, 6144, 10240)
    );
    assert_eq!((hp.conv_state_len(), hp.gdn_state_len()), (30720, 786432));
    assert_eq!(
        (hp.bos_token_id, hp.eos_token_id, hp.add_bos_token),
        (Some(248044), Some(248046), false)
    );
    let h = hp.hadamard.as_ref().expect("prism.hadamard metadata");
    assert_eq!(h.block_size, 1024);
    assert_eq!(h.weight_names.len(), 401);
    assert!(
        h.inverse_weight_names.contains("token_embd.weight") && h.inverse_weight_names.len() == 1
    );
    assert!(h.gdn_v_grouped);
    let mut widths: Vec<usize> = h.signs.keys().cloned().collect();
    widths.sort();
    assert_eq!(widths, vec![5120, 6144, 17408]);
}

/// Prompts of 1, 17, 23 and 217 tokens, each evaluated as one batch.
#[test]
fn matches_reference_server() {
    let Some(model) = model() else { return };
    for fx in [&ONE_TOKEN, &CHAT_SHORT, &PLAIN_TEXT, &CHAT_LONG] {
        let t0 = std::time::Instant::now();
        let logits = model.eval(&mut model.new_state(), fx.tokens);
        let a = compare(fx, &logits, "one batch");
        eprintln!(
            "            evaluated in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        assert_close(&a, fx);
    }
}

/// Token-by-token and chunked evaluation must reproduce the single-batch
/// result (recurrent conv/delta-net state, KV cache, RoPE positions) and
/// therefore the reference too.
#[test]
fn stepwise_matches_batch_and_reference() {
    let Some(model) = model() else { return };
    let fx = &PLAIN_TEXT;

    let batch = model.eval(&mut model.new_state(), fx.tokens);

    let mut state = model.new_state();
    let mut step = Vec::new();
    for &t in fx.tokens {
        step = model.eval(&mut state, &[t]);
    }
    assert_eq!(state.n_past, fx.tokens.len());

    let mut state = model.new_state();
    model.eval(&mut state, &fx.tokens[..9]);
    let chunked = model.eval(&mut state, &fx.tokens[9..]);

    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let (d_step, d_chunk) = (max_diff(&batch, &step), max_diff(&batch, &chunked));
    eprintln!(
        "{}: max |dlogit| over the whole vocab: stepwise vs batch {d_step:.2e}, 9+14 chunks vs batch {d_chunk:.2e}",
        fx.name
    );
    assert!(
        d_step < 5e-3,
        "stepwise logits differ from batch by {d_step}"
    );
    assert!(
        d_chunk < 5e-3,
        "chunked logits differ from batch by {d_chunk}"
    );
    assert_close(&compare(fx, &step, "token by token"), fx);
}

/// The emulation of the reference CPU backend's lossy arithmetic stays within
/// the same noise band (it cannot be bit-identical; see the crate docs).
#[test]
fn ggml_cpu_numerics_within_noise_band() {
    let Some(path) = std::env::var_os("BONSAI_MODEL") else {
        return;
    };
    let emu = CpuModel::load_with(path, Numerics::GgmlCpu).unwrap();
    for fx in [&ONE_TOKEN, &CHAT_SHORT] {
        let logits = emu.eval(&mut emu.new_state(), fx.tokens);
        let a = compare(fx, &logits, "ggml-cpu numerics");
        assert!(
            a.overlap >= 18 && a.top1_delta.abs() < 0.05 && a.mean_abs < 0.1 && a.max_abs < 0.25
        );
    }
}
