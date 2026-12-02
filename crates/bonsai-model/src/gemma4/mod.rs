//! Gemma 4 (`general.architecture = gemma4`): hyper-parameters, a plain-Rust
//! CPU reference forward pass ([`Gemma4Model`]) and a [`bonsai_api::Forward`]
//! over it ([`Gemma4Forward`]).
//!
//! This page is the specification a device implementation should be written
//! from. It was transcribed from the reference llama.cpp checkout (commit
//! 285542d: `src/models/gemma4.cpp`, `llama-graph.cpp` `build_norm` /
//! `build_ffn` / `build_attn`, `llama-model.cpp` / `llama-hparams.*`,
//! `llama-kv-cache.cpp` for the mask, ggml's rope with `freq_factors`) and
//! checked against that server's log-probabilities (`tests/gemma4_reference.rs`).
//!
//! ```no_run
//! use bonsai_model::gemma4::Gemma4Model;
//! let model = Gemma4Model::load("gemma-4-12B-it-Q4_K_M.gguf").unwrap();
//! let mut state = model.new_state();
//! let logits = model.eval(&mut state, &[2, 9259]);   // <bos> Hello, positions 0..2
//! let logits = model.eval(&mut state, &[236745]);    // position 2
//! # let _ = logits;
//! ```
//!
//! # Notation
//!
//! * `T` tokens per `eval` call at positions `p = n_past .. n_past + T`.
//!   A batch of width-`n` vectors is `[T][n]`, token-major (= ggml `[n, T]`).
//! * A weight with GGUF dims `[n_in, n_out]` is `n_out` rows of `n_in`;
//!   `W(x)[r] = sum_i W[r][i] x[i]`. No layer has a bias.
//! * `rms_n(x; w)`: per consecutive group of `n`,
//!   `x / sqrt(mean(x^2) + eps) * w`, `eps = 1e-6`. `rms_n(x)` is the same
//!   without a weight.
//! * `gelu(x) = 0.5 x (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x^2)))` (tanh
//!   approximation, ggml's `ggml_gelu` / `geglu`), in f32.
//!
//! # Hyper-parameters (`gemma-4-12B-it-Q4_K_M.gguf`)
//!
//! | name | value | key / source |
//! |---|---|---|
//! | `n_vocab` | 262144 | rows of `token_embd.weight` |
//! | `n_embd` | 3840 | `embedding_length` |
//! | `n_layer` | 48 | `block_count` |
//! | `n_ff` | 15360 | `feed_forward_length` |
//! | `n_head` | 16 | `attention.head_count` (every layer) |
//! | sliding-window (SWA) layers | 40: every layer with `il % 6 != 5` | `attention.sliding_window_pattern` |
//! | full layers | 8: 5, 11, 17, …, 47 | |
//! | SWA: kv heads / head dim / n_rot / rope base | 8 / 256 / 256 / 1e4 | `head_count_kv[il]`, `key_length_swa`, `rope.dimension_count_swa`, `rope.freq_base_swa` |
//! | full: kv heads / head dim / n_rot / rope base | 1 / 512 / 512 / 1e6 | `head_count_kv[il]`, `key_length`, `rope.dimension_count`, `rope.freq_base` |
//! | `n_swa` | 1024 | `attention.sliding_window` |
//! | attention scale | 1.0 | hard-coded by the gemma4 loader (not `1/sqrt(d)`) |
//! | `eps` | 1e-6 | `attention.layer_norm_rms_epsilon` |
//! | final soft-cap `c` | 30 | `final_logit_softcapping` (default 30 if the key is absent!) |
//! | embedding scale | `sqrtf(3840)` = 61.967735 | |
//! | BOS / EOS | 2 / 1, `add_bos_token = true` | the fixtures' prompts already start with 2 |
//!
//! Not supported (refused at load): per-layer embeddings
//! (`embedding_length_per_layer_input > 0`), shared KV layers, MoE layers,
//! RoPE scaling keys. All are absent from this file.
//!
//! Tensors: `token_embd` Q6_K `[3840, 262144]`, also the LM head (no
//! `output.weight`: tied); per layer `attn_q` / `attn_k` / `attn_v` /
//! `attn_output` / `ffn_gate` / `ffn_up` / `ffn_down` in Q4_K, Q5_K or Q6_K
//! (the type varies by layer; see `gguf_dump`); norms, `layer_output_scale`
//! (`[1]`) and the global `rope_freqs` (`[256]`) are F32. Full layers have
//! **no `attn_v`**.
//!
//! # Forward pass
//!
//! ```text
//! x = sqrtf(3840) * token_embd[tokens]                     [T][3840]   "inp_scaled"
//! for il in 0..48:
//!     h = rms_3840(x; attn_norm)
//!     a = attention_il(h)                                  [T][3840]   (below)
//!     x = x + rms_3840(a; post_attention_norm)                         "attn_out"
//!     h = rms_3840(x; ffn_norm)
//!     f = ffn_down( gelu(ffn_gate(h)) * ffn_up(h) )        [T][15360] -> [T][3840]
//!     x = (x + rms_3840(f; post_ffw_norm)) * layer_output_scale[il]    "l_out"
//! h = rms_3840(x; output_norm)                                         "result_norm"
//! logits = 30 * tanh( token_embd(h[last]) / 30 )           [262144]    "result_output"
//! ```
//!
//! Note: `layer_output_scale` multiplies the **whole residual stream**
//! after the FFN residual add, not just the FFN branch (gemma4.cpp applies
//! `ggml_mul(cur, out_scale)` to `cur = ffn_post_norm + attn_out`). Its
//! values in this file range over roughly 0.07 .. 0.9.
//!
//! ## Attention of a sliding-window layer (e.g. `il = 0`)
//!
//! ```text
//! q = attn_q(h)                       [T][16][256]
//! q = rms_256(q; attn_q_norm)         per head                         "Qcur_normed"
//! k = attn_k(h)                       [T][8][256]
//! v = attn_v(h)                       [T][8][256]
//! k = rms_256(k; attn_k_norm)         per head
//! v = rms_256(v)                      per head, no weight
//! q, k = rope(q, p), rope(k, p)       n_rot 256, base 1e4, no freq factors
//! append k, v to the cache
//! for token at position p, head hh (kv head g = hh / 2):
//!     visible j:  p - 1024 < j <= p                  (1024 keys including p)
//!     w_j = softmax_j( 1.0 * <q[hh], K[j][g]> )
//!     o[hh] = sum_j w_j V[j][g]                       [T][16][256] = [T][4096]
//! a = attn_output(o)                  [T][3840]
//! ```
//!
//! ## Attention of a full layer (e.g. `il = 5`)
//!
//! ```text
//! q = attn_q(h)                       [T][16][512]
//! q = rms_512(q; attn_q_norm)         per head
//! kr = attn_k(h)                      [T][1][512]
//! k = rms_512(kr; attn_k_norm)
//! v = rms_512(kr)                     V is the *raw K projection*, normed without weight, not rotated
//! q, k = rope(q, p), rope(k, p)       n_rot 512, base 1e6, freq factors rope_freqs[256]
//! append k, v to the cache
//! for token at position p, head hh (the single kv head):
//!     visible j:  0 <= j <= p
//!     w_j = softmax_j( 1.0 * <q[hh], K[j]> )
//!     o[hh] = sum_j w_j V[j]                          [T][16][512] = [T][8192]
//! a = attn_output(o)                  [T][3840]
//! ```
//!
//! **RoPE** (NeoX pairing, `GGML_ROPE_TYPE_NEOX`): for pair `i` in
//! `0..n_rot/2`, `θ_i = p · base^(-2i/n_rot) / ff_i`, rotate
//! `(x[i], x[i + n_rot/2])`:
//! `x[i]' = x[i] cos θ_i − x[i+n/2] sin θ_i`, `x[i+n/2]' = x[i] sin θ_i + x[i+n/2] cos θ_i`.
//! `ff_i = 1` on SWA layers. On full layers `ff = rope_freqs.weight`:
//! 1.0 for `i < 64` and 1e30 for `i >= 64`, so only pairs `(i, i+256)`
//! with `i < 64` rotate ("proportional RoPE": 128 of the 512 dims) and the
//! other 384 dims pass through (θ ≈ 0). The reference implements this with
//! the generic factors, not a shorter `n_rot`; a device kernel may do
//! either. This implementation computes θ in f64 (ggml-CUDA computes
//! `p * powf(theta_scale, i)` in f32; ggml-CPU multiplies `theta_scale`
//! repeatedly, which is up to ~1e-2 rad off at p = 3000).
//!
//! **Mask**: `LLAMA_SWA_TYPE_STANDARD`, `is_masked_swa`: key `j` is hidden
//! from query `p` iff `p - j >= n_swa`, plus the causal `j > p`. No
//! attention soft-cap (`attn_soft_cap` is not set by the gemma4 loader).
//!
//! # Cache ([`Gemma4State`])
//!
//! * `n_past`: tokens evaluated so far.
//! * per layer a [`KvCache`] `{pos0, k, v}`, rows `[rows][n_head_kv][head_dim]`
//!   for positions `pos0 .. n_past`:
//!   * SWA layer: K after `attn_k_norm` and RoPE, V after the weightless
//!     norm; row width 8 × 256 = 2048 floats each. After every `eval` only
//!     the last `n_swa - 1 = 1023` rows are kept (the next query sees
//!     positions `> p - 1024`). A batch of `T` needs `1023 + T` rows while
//!     it runs; a device ring buffer of `n_swa + T_max - 1` rows suffices.
//!   * full layer: K (normed, rotated) and V (normed raw K), width 1 × 512
//!     each, every position kept.
//! * per token of context: 40 × 2 × 2048 + 8 × 2 × 512 = 172,032 floats
//!   (for the first 1023 tokens; beyond that only the 8 full layers grow,
//!   by 8,192 floats per token).
//!
//! The reference server keeps K and V in f16 (the fixtures' setting);
//! [`Gemma4Model::set_kv_f16`] reproduces that rounding. Default: f32.
//!
//! # Trace points
//!
//! [`Gemma4Model::eval_traced`] reports, in order (names are llama.cpp's
//! `cb()` names where one exists): model `inp_scaled` (3840); per layer
//! `attn_norm`, `Qcur` (raw q), `Qcur_normed`, `Kcur` (raw k), `Vcur`
//! (raw v, = `Kcur` on full layers), `Kcur_normed`, `Vcur_normed`,
//! `Qcur_pos`, `Kcur_pos`, `kqv_out` (attention output before `attn_output`),
//! `attn_wo` (after it), `attn_post_norm`, `attn_out` (residual),
//! `ffn_norm`, `ffn_geglu` (15360), `ffn_out`, `ffn_post_norm`, `l_out`
//! (after `layer_output_scale`); model `result_norm`, `result_output`
//! (last token, soft-capped).
//!
//! [`Gemma4Model::eval_layer`] runs one layer from a given input, so one
//! layer can be compared with another implementation without the noise
//! accumulated before it (see "Verification").
//!
//! # Numerics: this model is chaotic under the reference's rounding
//!
//! Everything here is f32 ("exact"). Both reference backends round every
//! mat-mul *input* to 8 bits (ggml-CPU: Q8_K, one scale per 256 values;
//! CUDA: q8_1, one per 32), and Gemma 4's activations have outliers, so
//! that rounding is a ~1 % relative error at the very first projection.
//! It then grows through the layers (~5 % by layer 5, ~30 % of the hidden
//! state by layer 23), and the final log-probabilities move by up to a few
//! nats in the top-20 tail, sometimes enough to flip a close arg-max.
//! Concretely, on the oracle fixtures the reference's own CPU and GPU
//! builds differ by up to 0.76 in the top-1 log-probability on short
//! prompts and flip the arg-max at 1501 tokens (top-1 logprob 5.8 apart).
//! This pass is inside that band everywhere (see `tests/gemma4_reference.rs`).
//! Do not expect a GPU implementation to match the oracle fixtures more
//! tightly than that; compare it with this pass instead (it has no
//! rounding noise), checkpoint by checkpoint, with relative tolerances.
//!
//! **Open: a long-context bifurcation.** On the `t3000` greedy fixture,
//! at 3007 tokens (prompt + 6 generated), both reference backends predict
//! token 19896 with a 12-nat margin, while this exact-f32 pass gives
//! nearly flat logits (top logit 0.55, most saturated at -30). With
//! `set_act_q8(Some(256))` + `set_kv_f16(true)` this pass predicts 19896
//! at log-prob -2e-5, like the reference; f16 cache alone does not, and
//! 8-bit activation rounding alone does, at block 256 (ggml-CPU's Q8_K) and
//! at block 32 (CUDA's q8_1) alike (margins 11.7 / 12.4 vs the oracle's
//! 11.9). Three different roundings agreeing with each other and with the
//! reference, against exact f32, points at a systematic effect of
//! rounding small activations (values below `amax/254` of their block
//! become 0), not at random chaos.
//! A per-layer trace of the last token shows no overflow and no
//! non-finite value: exact and rounded agree to <1 % through layer 21,
//! part gradually from layer 22 (`kqv_out` ~5 %), jump at layer 26
//! (`ffn_geglu`), and end in different regimes by layer 30. So this
//! looks like a genuine sensitivity of the model at that point, not a
//! masking/RoPE error (those are verified locally at 1501 tokens), but
//! it is not proven which side is "right": the only references both round.
//! A device decode path in exact f32 will inherit it.
//!
//! [`Gemma4Model::set_act_q8`] (a diagnostic) rounds mat-mul inputs like
//! the reference CPU backend; [`Gemma4Model::set_kv_f16`] rounds the cache
//! like the reference's default f16 cache (an effect ~100x smaller).
//!
//! # Verification
//!
//! With `set_act_q8(Some(256))`, run one layer at a time from the
//! reference CPU backend's own layer input (llama.cpp built CPU-only,
//! intermediate tensors dumped with a `cb_eval` callback, flash attention
//! off, f32 cache), this pass reproduces the reference to float rounding:
//! `Qcur`, `Kcur`, `Vcur`, their norms, RoPE and `kqv_out` to 2e-7..8e-7
//! relative on a 22-token prompt for layers 0 (SWA), 5, 11, 23, 47 (full)
//! and 6 (SWA); and to 2e-5..6e-5 on a 1501-token prompt for layers 5, 6
//! and 47, with no change at the tokens beyond the 1024 window. The FFN
//! differs at ~3e-4 only because ggml-CPU evaluates GELU from an f16 table.
//!
//! # Speed (16-core Ryzen, 32 threads)
//!
//! Weights are decoded from their packed format on use (resident memory ≈
//! the 7.6 GB file; no f32 copy of the weights). Mat-muls decode 16 rows at
//! a time and multiply them with every token of the batch through an
//! AVX2/FMA 4x4 tile ([`crate::ops::dequant_matmul`], ~350 GFLOP/s),
//! parallel over rows with rayon. One token at a time ≈ 0.5 s (decoding
//! the 7.6 GB of weights dominates); a 22-token batch ≈ 4 s; 201 tokens
//! ≈ 16 s; 1501 tokens ≈ 100 s.

pub mod cpu;
pub mod forward;
pub mod gpu;
pub mod hparams;

pub use cpu::{Gemma4Model, Gemma4State, Gemma4Trace, KvCache};
pub use forward::Gemma4Forward;
pub use gpu::{gemma4_mem_plan, Gemma4Gpu, Gemma4GpuOptions, Gemma4MemPlan};
pub use hparams::Gemma4Hparams;
