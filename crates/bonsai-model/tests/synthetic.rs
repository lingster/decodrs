//! Model-free tests: build tiny random `qwen35` GGUFs on disk and check the
//! properties that do not need the real weights — batch/stepwise/chunked
//! equivalence (KV cache, conv state, delta-net state), causality, and that
//! the Hadamard fold is exactly undone by the forward pass.

use std::collections::BTreeMap;
use std::path::PathBuf;

use bonsai_model::{CpuModel, Hparams, LayerState, Numerics};

// ---- tiny model geometry -------------------------------------------------

const N_VOCAB: usize = 32;
const N_EMBD: usize = 128;
const N_FF: usize = 384;
const N_HEAD: usize = 4;
const N_HEAD_KV: usize = 2;
const HEAD_DIM: usize = 64;
const N_ROT: usize = 16;
const GDN_D: usize = 64;
const GDN_NK: usize = 2;
const GDN_NV: usize = 4;
const D_CONV: usize = 4;
const N_LAYER: usize = 8; // layers 3 and 7 are full attention
const HAD_BLOCK: usize = 64;

const ATTN_W: usize = N_HEAD * HEAD_DIM; // 256
const KV_W: usize = N_HEAD_KV * HEAD_DIM; // 128
const KEY_DIM: usize = GDN_NK * GDN_D; // 128
const VALUE_DIM: usize = GDN_NV * GDN_D; // 256
const CONV_DIM: usize = 2 * KEY_DIM + VALUE_DIM; // 512

// ---- deterministic pseudo-random numbers ----------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// uniform in [-1, 1)
    fn uniform(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 30) as f32 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform() * scale).collect()
    }
    fn signs(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| if self.next() & 1 == 0 { 1.0 } else { -1.0 })
            .collect()
    }
}

// ---- minimal GGUF writer ----------------------------------------------------

enum Kv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
}

struct Tensor {
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

#[derive(Default)]
struct Builder {
    kvs: Vec<(String, Kv)>,
    tensors: BTreeMap<String, Tensor>,
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

impl Builder {
    fn kv(&mut self, key: &str, v: Kv) {
        self.kvs.push((key.to_string(), v));
    }

    fn f32_tensor(&mut self, name: &str, dims: &[usize], data: &[f32]) {
        assert_eq!(dims.iter().product::<usize>(), data.len(), "{name}");
        self.tensors.insert(
            name.to_string(),
            Tensor {
                dims: dims.iter().map(|&d| d as u64).collect(),
                ggml_type: 0,
                data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
        );
    }

    /// Random PTQ1_0 tensor `[n_in, n_out]`.
    fn ternary_tensor(&mut self, name: &str, n_in: usize, n_out: usize, rng: &mut Rng) {
        assert_eq!(n_in % 128, 0);
        let mut data = Vec::new();
        for _ in 0..n_in / 128 * n_out {
            let mut blk = [0u8; 28];
            for b in blk[..26].iter_mut() {
                // ceil(q * 256 / 243) for a random 5-trit number q: a valid code
                let q = rng.next() % 243;
                *b = (q * 256).div_ceil(243) as u8;
            }
            let scale = (0.5 + 0.5 * rng.uniform().abs()) / (n_in as f32).sqrt();
            blk[26..].copy_from_slice(&bonsai_gguf::quant::f32_to_f16(scale).to_le_bytes());
            data.extend_from_slice(&blk);
        }
        self.tensors.insert(
            name.to_string(),
            Tensor {
                dims: vec![n_in as u64, n_out as u64],
                ggml_type: 143,
                data,
            },
        );
    }

    fn write(&self, tag: &str) -> PathBuf {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            put_str(&mut b, k);
            match v {
                Kv::U32(x) => {
                    b.extend_from_slice(&4u32.to_le_bytes());
                    b.extend_from_slice(&x.to_le_bytes());
                }
                Kv::F32(x) => {
                    b.extend_from_slice(&6u32.to_le_bytes());
                    b.extend_from_slice(&x.to_le_bytes());
                }
                Kv::Bool(x) => {
                    b.extend_from_slice(&7u32.to_le_bytes());
                    b.push(*x as u8);
                }
                Kv::Str(x) => {
                    b.extend_from_slice(&8u32.to_le_bytes());
                    put_str(&mut b, x);
                }
                Kv::StrArr(x) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&8u32.to_le_bytes());
                    b.extend_from_slice(&(x.len() as u64).to_le_bytes());
                    x.iter().for_each(|s| put_str(&mut b, s));
                }
                Kv::I32Arr(x) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&5u32.to_le_bytes());
                    b.extend_from_slice(&(x.len() as u64).to_le_bytes());
                    x.iter().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
                }
            }
        }
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for (name, t) in &self.tensors {
            put_str(&mut b, name);
            b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            t.dims
                .iter()
                .for_each(|d| b.extend_from_slice(&d.to_le_bytes()));
            b.extend_from_slice(&t.ggml_type.to_le_bytes());
            b.extend_from_slice(&offset.to_le_bytes());
            offsets.push(offset);
            offset = (offset + t.data.len() as u64).div_ceil(32) * 32;
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        let data_start = b.len();
        for (t, off) in self.tensors.values().zip(offsets) {
            b.resize(data_start + off as usize, 0);
            b.extend_from_slice(&t.data);
        }
        let path = std::env::temp_dir().join(format!(
            "bonsai-model-test-{}-{tag}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, b).unwrap();
        path
    }
}

fn base_metadata(b: &mut Builder) {
    let u = |b: &mut Builder, k: &str, v: usize| b.kv(&format!("qwen35.{k}"), Kv::U32(v as u32));
    b.kv("general.architecture", Kv::Str("qwen35".into()));
    u(b, "block_count", N_LAYER + 1); // + 1 MTP block that is never loaded
    u(b, "nextn_predict_layers", 1);
    u(b, "context_length", 4096);
    u(b, "embedding_length", N_EMBD);
    u(b, "feed_forward_length", N_FF);
    u(b, "attention.head_count", N_HEAD);
    u(b, "attention.head_count_kv", N_HEAD_KV);
    u(b, "attention.key_length", HEAD_DIM);
    u(b, "attention.value_length", HEAD_DIM);
    u(b, "rope.dimension_count", N_ROT);
    u(b, "ssm.conv_kernel", D_CONV);
    u(b, "ssm.state_size", GDN_D);
    u(b, "ssm.group_count", GDN_NK);
    u(b, "ssm.time_step_rank", GDN_NV);
    u(b, "ssm.inner_size", VALUE_DIM);
    u(b, "full_attention_interval", 4);
    b.kv(
        "qwen35.rope.dimension_sections",
        Kv::I32Arr(vec![3, 3, 2, 0]),
    );
    b.kv("qwen35.rope.freq_base", Kv::F32(10000.0));
    b.kv("qwen35.attention.layer_norm_rms_epsilon", Kv::F32(1e-6));
    b.kv("tokenizer.ggml.add_bos_token", Kv::Bool(false));
}

/// `(name, n_in, n_out, folded)` of every projection weight.
fn projections() -> Vec<(String, usize, usize, bool)> {
    let mut v = vec![
        ("token_embd.weight".to_string(), N_EMBD, N_VOCAB, false),
        ("output.weight".to_string(), N_EMBD, N_VOCAB, true),
    ];
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        if (il + 1) % 4 == 0 {
            v.push((n("attn_q"), N_EMBD, 2 * ATTN_W, true));
            v.push((n("attn_k"), N_EMBD, KV_W, true));
            v.push((n("attn_v"), N_EMBD, KV_W, true));
            v.push((n("attn_output"), ATTN_W, N_EMBD, true));
        } else {
            v.push((n("attn_qkv"), N_EMBD, CONV_DIM, true));
            v.push((n("attn_gate"), N_EMBD, VALUE_DIM, true));
            v.push((n("ssm_alpha"), N_EMBD, GDN_NV, false));
            v.push((n("ssm_beta"), N_EMBD, GDN_NV, false));
            v.push((n("ssm_out"), VALUE_DIM, N_EMBD, true));
        }
        v.push((n("ffn_gate"), N_EMBD, N_FF, true));
        v.push((n("ffn_up"), N_EMBD, N_FF, true));
        v.push((n("ffn_down"), N_FF, N_EMBD, true));
    }
    v
}

/// Norm gains, conv kernels and gate parameters (always F32).
fn small_tensors(b: &mut Builder, rng: &mut Rng) {
    let gain = |rng: &mut Rng, n: usize| -> Vec<f32> {
        (0..n).map(|_| 1.0 + 0.3 * rng.uniform()).collect()
    };
    b.f32_tensor("output_norm.weight", &[N_EMBD], &gain(rng, N_EMBD));
    for il in 0..N_LAYER {
        let n = |s: &str| format!("blk.{il}.{s}");
        b.f32_tensor(&n("attn_norm.weight"), &[N_EMBD], &gain(rng, N_EMBD));
        b.f32_tensor(
            &n("post_attention_norm.weight"),
            &[N_EMBD],
            &gain(rng, N_EMBD),
        );
        if (il + 1) % 4 == 0 {
            b.f32_tensor(&n("attn_q_norm.weight"), &[HEAD_DIM], &gain(rng, HEAD_DIM));
            b.f32_tensor(&n("attn_k_norm.weight"), &[HEAD_DIM], &gain(rng, HEAD_DIM));
        } else {
            b.f32_tensor(
                &n("ssm_conv1d.weight"),
                &[D_CONV, CONV_DIM],
                &rng.vec(D_CONV * CONV_DIM, 0.7),
            );
            b.f32_tensor(&n("ssm_dt.bias"), &[GDN_NV], &rng.vec(GDN_NV, 1.0));
            // ssm_a = -exp(A_log) < 0
            let a: Vec<f32> = (0..GDN_NV).map(|_| -(0.2 + rng.uniform().abs())).collect();
            b.f32_tensor(&n("ssm_a"), &[GDN_NV], &a);
            b.f32_tensor(&n("ssm_norm.weight"), &[GDN_D], &gain(rng, GDN_D));
        }
    }
}

// ---- an independent (O(n^2), definition-based) fold -------------------------

fn hadamard_naive(x: &[f32], block: usize) -> Vec<f32> {
    let norm = 1.0 / (block as f64).sqrt();
    let mut y = vec![0.0f32; x.len()];
    for (xs, ys) in x.chunks_exact(block).zip(y.chunks_exact_mut(block)) {
        for (r, y) in ys.iter_mut().enumerate() {
            let s: f64 = xs
                .iter()
                .enumerate()
                .map(|(c, &v)| {
                    if (r & c).count_ones() % 2 == 1 {
                        -(v as f64)
                    } else {
                        v as f64
                    }
                })
                .sum();
            *y = (s * norm) as f32;
        }
    }
    y
}

/// `Q v = H (s ⊙ P v)`, the activation-side transform of a folded weight.
/// Because `Q` is orthogonal, a plain weight row `w` folds to `Q w`.
fn fold(v: &[f32], signs: &[f32], grouped: bool) -> Vec<f32> {
    let mut p = v.to_vec();
    if grouped {
        let rep = GDN_NV / GDN_NK;
        for k in 0..GDN_NK {
            for r in 0..rep {
                let (src, dst) = ((k + GDN_NK * r) * GDN_D, (r + rep * k) * GDN_D);
                p[dst..dst + GDN_D].copy_from_slice(&v[src..src + GDN_D]);
            }
        }
    }
    p.iter_mut().zip(signs).for_each(|(v, s)| *v *= s);
    hadamard_naive(&p, HAD_BLOCK)
}

/// Build two models computing the same function: `plain` with ordinary F32
/// weights and no fold metadata, `folded` with every foldable weight stored
/// as `W Qᵀ`, the embedding stored latent, and `prism.hadamard.*` set.
fn dense_pair(seed: u64) -> (PathBuf, PathBuf) {
    let mut rng = Rng(seed);
    let mut plain = Builder::default();
    let mut folded = Builder::default();
    base_metadata(&mut plain);
    base_metadata(&mut folded);

    let widths = [N_EMBD, ATTN_W, N_FF];
    let signs: Vec<Vec<f32>> = widths.iter().map(|&w| rng.signs(w)).collect();
    let signs_for = |w: usize| &signs[widths.iter().position(|&x| x == w).unwrap()];

    let mut folded_names = Vec::new();
    for (name, n_in, n_out, is_folded) in projections() {
        let w = rng.vec(n_in * n_out, 1.5 / (n_in as f32).sqrt());
        plain.f32_tensor(&name, &[n_in, n_out], &w);
        if name == "token_embd.weight" {
            // latent row z with s ⊙ H z = e  <=>  z = H (s ⊙ e)
            let z: Vec<f32> = w
                .chunks_exact(n_in)
                .flat_map(|e| fold(e, signs_for(n_in), false))
                .collect();
            folded.f32_tensor(&name, &[n_in, n_out], &z);
        } else if is_folded {
            let grouped = name.contains(".ssm_out.");
            let wf: Vec<f32> = w
                .chunks_exact(n_in)
                .flat_map(|r| fold(r, signs_for(n_in), grouped))
                .collect();
            folded.f32_tensor(&name, &[n_in, n_out], &wf);
            folded_names.push(name);
        } else {
            folded.f32_tensor(&name, &[n_in, n_out], &w);
        }
    }
    let mut small_rng = Rng(seed ^ 0xABCD);
    small_tensors(&mut plain, &mut small_rng);
    let mut small_rng = Rng(seed ^ 0xABCD);
    small_tensors(&mut folded, &mut small_rng);

    folded.kv("prism.hadamard.version", Kv::U32(1));
    folded.kv("prism.hadamard.block_size", Kv::U32(HAD_BLOCK as u32));
    folded.kv(
        "prism.hadamard.transform",
        Kv::Str("normalized-sylvester-walsh-hadamard".into()),
    );
    folded.kv(
        "prism.hadamard.axis",
        Kv::Str("input-last-dimension".into()),
    );
    folded.kv("prism.hadamard.sign_mode", Kv::Str("explicit".into()));
    folded.kv("prism.hadamard.weight_names", Kv::StrArr(folded_names));
    folded.kv(
        "prism.hadamard.inverse_weight_names",
        Kv::StrArr(vec!["token_embd.weight".into()]),
    );
    folded.kv(
        "prism.hadamard.sign_widths",
        Kv::I32Arr(widths.iter().map(|&w| w as i32).collect()),
    );
    folded.kv(
        "prism.hadamard.sign_values",
        Kv::I32Arr(signs.iter().flatten().map(|&s| s as i32).collect()),
    );
    folded.kv("prism.hadamard.gdn_v_grouped", Kv::Bool(true));

    (
        plain.write(&format!("plain-{seed}")),
        folded.write(&format!("folded-{seed}")),
    )
}

/// A model with random PTQ1_0 projections (F32 alpha/beta), unfolded.
fn ternary_model(seed: u64) -> PathBuf {
    let mut rng = Rng(seed);
    let mut b = Builder::default();
    base_metadata(&mut b);
    for (name, n_in, n_out, _) in projections() {
        if name.contains("ssm_alpha") || name.contains("ssm_beta") {
            let w = rng.vec(n_in * n_out, 1.5 / (n_in as f32).sqrt());
            b.f32_tensor(&name, &[n_in, n_out], &w);
        } else {
            b.ternary_tensor(&name, n_in, n_out, &mut rng);
        }
    }
    small_tensors(&mut b, &mut rng);
    b.write(&format!("ternary-{seed}"))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.next() % N_VOCAB as u32).collect()
}

struct TempModel(PathBuf);

impl Drop for TempModel {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

#[test]
fn hparams_of_synthetic_model() {
    let file = TempModel(ternary_model(1));
    let g = bonsai_gguf::GgufFile::open(&file.0).unwrap();
    let hp = Hparams::from_gguf(&g).unwrap();
    assert_eq!((hp.n_vocab, hp.n_embd, hp.n_ff), (N_VOCAB, N_EMBD, N_FF));
    assert_eq!(
        (hp.n_layer, hp.n_layer_all, hp.n_layer_nextn),
        (N_LAYER, N_LAYER + 1, 1)
    );
    assert_eq!(
        (hp.n_head, hp.n_head_kv, hp.n_embd_head_k, hp.n_rot),
        (N_HEAD, N_HEAD_KV, HEAD_DIM, N_ROT)
    );
    assert_eq!(hp.rope_sections, [3, 3, 2, 0]);
    assert_eq!(
        hp.recurrent,
        vec![true, true, true, false, true, true, true, false]
    );
    assert_eq!(hp.gdn_conv_dim(), CONV_DIM);
    assert_eq!(hp.conv_state_len(), (D_CONV - 1) * CONV_DIM);
    assert_eq!(hp.gdn_state_len(), GDN_NV * GDN_D * GDN_D);
    assert!(hp.hadamard.is_none());
}

/// One batch, token-by-token and uneven chunks must agree: this exercises the
/// KV cache, RoPE positions, the conv window and the delta-net memory.
#[test]
fn stepwise_and_chunked_match_batch() {
    for (path, tol) in [(ternary_model(2), 2e-4f32), (dense_pair(3).1, 2e-4)] {
        let file = TempModel(path);
        let model = CpuModel::load(&file.0).unwrap();
        let toks = tokens(13, 77);

        let mut s_batch = model.new_state();
        let h_batch = model.eval_hidden(&mut s_batch, &toks);
        assert!(h_batch.iter().all(|v| v.is_finite()));

        let mut s_step = model.new_state();
        let mut h_step = Vec::new();
        for &t in &toks {
            h_step.extend(model.eval_hidden(&mut s_step, &[t]));
        }
        let d = max_abs_diff(&h_batch, &h_step);
        assert!(d < tol, "stepwise hidden states differ from batch by {d}");

        let mut s_chunk = model.new_state();
        let mut h_chunk = Vec::new();
        for chunk in [&toks[..1], &toks[1..3], &toks[3..10], &toks[10..]] {
            h_chunk.extend(model.eval_hidden(&mut s_chunk, chunk));
        }
        let d = max_abs_diff(&h_batch, &h_chunk);
        assert!(d < tol, "chunked hidden states differ from batch by {d}");

        // the states themselves must agree too
        assert_eq!(s_batch.n_past, 13);
        assert_eq!(s_step.n_past, 13);
        for (a, b) in s_batch.layers.iter().zip(&s_step.layers) {
            match (a, b) {
                (LayerState::Attn { k: ka, v: va }, LayerState::Attn { k: kb, v: vb }) => {
                    assert_eq!(ka.len(), 13 * KV_W);
                    assert!(max_abs_diff(ka, kb) < tol && max_abs_diff(va, vb) < tol);
                }
                (LayerState::Gdn { conv: ca, s: sa }, LayerState::Gdn { conv: cb, s: sb }) => {
                    assert!(max_abs_diff(ca, cb) < tol && max_abs_diff(sa, sb) < tol);
                    assert!(
                        sa.iter().any(|&v| v != 0.0),
                        "delta-net state never written"
                    );
                }
                _ => panic!("layer kinds differ"),
            }
        }

        // eval() returns the logits of the last token
        let logits = model.eval(&mut model.new_state(), &toks);
        let want = model.logits(&h_batch[h_batch.len() - N_EMBD..]);
        assert_eq!(logits.len(), N_VOCAB);
        assert!(max_abs_diff(&logits, &want) < 1e-6);
    }
}

/// A token's output must not depend on later tokens, and must depend on
/// earlier ones (through attention *and* through the recurrent layers).
#[test]
fn causal_and_history_dependent() {
    let file = TempModel(ternary_model(4));
    let model = CpuModel::load(&file.0).unwrap();
    let a = tokens(8, 5);
    let mut b = a.clone();
    b[7] = (b[7] + 1) % N_VOCAB as u32; // change the last token only
    let ha = model.eval_hidden(&mut model.new_state(), &a);
    let hb = model.eval_hidden(&mut model.new_state(), &b);
    assert!(
        max_abs_diff(&ha[..7 * N_EMBD], &hb[..7 * N_EMBD]) < 1e-6,
        "future token leaked"
    );
    assert!(max_abs_diff(&ha[7 * N_EMBD..], &hb[7 * N_EMBD..]) > 1e-3);

    let mut c = a.clone();
    c[0] = (c[0] + 1) % N_VOCAB as u32; // change the first token only
    let hc = model.eval_hidden(&mut model.new_state(), &c);
    assert!(
        max_abs_diff(&ha[7 * N_EMBD..], &hc[7 * N_EMBD..]) > 1e-3,
        "last token ignores history"
    );
}

/// A snapshot of the state can be resumed independently.
#[test]
fn state_clone_forks_the_sequence() {
    let file = TempModel(ternary_model(6));
    let model = CpuModel::load(&file.0).unwrap();
    let toks = tokens(10, 9);
    let mut s = model.new_state();
    model.eval(&mut s, &toks[..6]);
    let mut fork = s.clone();
    let l1 = model.eval(&mut s, &toks[6..]);
    model.eval(&mut fork.clone(), &[1, 2, 3]); // must not disturb `fork`
    let l2 = model.eval(&mut fork, &toks[6..]);
    assert_eq!(l1, l2);
}

/// The folded model must compute the same function as the plain one: the
/// forward pass has to undo signs, block Hadamard, head regrouping and the
/// latent embedding exactly as the fold applied them.
#[test]
fn hadamard_fold_is_undone() {
    let (plain, folded) = dense_pair(11);
    let (plain, folded) = (TempModel(plain), TempModel(folded));
    let m_plain = CpuModel::load(&plain.0).unwrap();
    let m_fold = CpuModel::load(&folded.0).unwrap();
    assert!(m_plain.hparams().hadamard.is_none());
    let h = m_fold.hparams().hadamard.as_ref().unwrap();
    assert_eq!(h.block_size, HAD_BLOCK);
    assert_eq!(h.signs.len(), 3);
    assert!(h.gdn_v_grouped);

    let toks = tokens(9, 21);
    assert!(max_abs_diff(&m_plain.embed(&toks), &m_fold.embed(&toks)) < 1e-5);

    // compare every checkpoint of every layer
    let mut trace_plain = Vec::new();
    let l_plain = m_plain.eval_traced(&mut m_plain.new_state(), &toks, &mut |it| {
        trace_plain.push((it.layer, it.name, it.data.to_vec()));
    });
    let mut i = 0;
    let l_fold = m_fold.eval_traced(&mut m_fold.new_state(), &toks, &mut |it| {
        let (layer, name, data) = &trace_plain[i];
        assert_eq!((it.layer, it.name), (*layer, *name));
        let d = max_abs_diff(it.data, data);
        assert!(
            d < 2e-3,
            "layer {layer:?} {name}: folded differs from plain by {d}"
        );
        i += 1;
    });
    assert_eq!(i, trace_plain.len());
    assert!(max_abs_diff(&l_plain, &l_fold) < 2e-3);
    // and the output is not trivially constant
    let spread = l_plain.iter().cloned().fold(f32::MIN, f32::max)
        - l_plain.iter().cloned().fold(f32::MAX, f32::min);
    assert!(spread > 0.1, "degenerate logits (spread {spread})");
}

/// Trace checkpoints: names, order and widths are part of the public contract.
#[test]
fn trace_checkpoints() {
    let file = TempModel(ternary_model(8));
    let model = CpuModel::load(&file.0).unwrap();
    let toks = tokens(3, 4);
    let mut seen: Vec<(Option<usize>, &'static str, usize)> = Vec::new();
    let logits = model.eval_traced(&mut model.new_state(), &toks, &mut |it| {
        assert_eq!(it.data.len() % it.n_tokens, 0);
        seen.push((it.layer, it.name, it.data.len() / it.n_tokens));
    });
    let layer = |il: usize| -> Vec<(&'static str, usize)> {
        seen.iter()
            .filter(|s| s.0 == Some(il))
            .map(|s| (s.1, s.2))
            .collect()
    };
    let tail = [
        ("attn_residual", N_EMBD),
        ("attn_post_norm", N_EMBD),
        ("ffn_swiglu", N_FF),
        ("ffn_out", N_EMBD),
        ("l_out", N_EMBD),
    ];
    let mut gdn = vec![
        ("attn_norm", N_EMBD),
        ("linear_attn_qkv_mixed", CONV_DIM),
        ("z", VALUE_DIM),
        ("beta", GDN_NV),
        ("alpha", GDN_NV),
        ("conv_output_raw", CONV_DIM),
        ("conv_output_silu", CONV_DIM),
        ("q_conv_predelta", KEY_DIM),
        ("k_conv_predelta", KEY_DIM),
        ("v_conv_predelta", VALUE_DIM),
        ("gdn_output", VALUE_DIM),
        ("final_output", VALUE_DIM),
        ("linear_attn_out", N_EMBD),
    ];
    gdn.extend(tail);
    let mut attn = vec![
        ("attn_norm", N_EMBD),
        ("Qcur_full", 2 * ATTN_W),
        ("Qcur_normed", ATTN_W),
        ("Kcur_normed", KV_W),
        ("Qcur", ATTN_W),
        ("Kcur", KV_W),
        ("Vcur", KV_W),
        ("attn_pregate", ATTN_W),
        ("attn_gated", ATTN_W),
        ("attn_output", N_EMBD),
    ];
    attn.extend(tail);
    assert_eq!(layer(0), gdn);
    assert_eq!(layer(3), attn);
    assert_eq!(seen.first().unwrap(), &(None, "input_embed", N_EMBD));
    let n = seen.len();
    assert_eq!(seen[n - 2], (None, "result_norm", N_EMBD));
    assert_eq!(seen[n - 1], (None, "result_output", N_VOCAB));
    assert_eq!(logits.len(), N_VOCAB);
}

/// The ggml-CPU emulation only adds rounding noise.
#[test]
fn ggml_cpu_numerics_stay_close_to_exact() {
    let file = TempModel(ternary_model(10));
    let exact = CpuModel::load(&file.0).unwrap();
    let emu = CpuModel::load_with(&file.0, Numerics::GgmlCpu).unwrap();
    assert_eq!(emu.numerics(), Numerics::GgmlCpu);
    let toks = tokens(6, 3);
    let a = exact.eval(&mut exact.new_state(), &toks);
    let b = emu.eval(&mut emu.new_state(), &toks);
    let d = max_abs_diff(&a, &b);
    let scale = a.iter().map(|v| v.abs()).fold(0.0, f32::max);
    assert!(d > 0.0, "emulation had no effect");
    assert!(
        d < 0.25 * scale.max(1.0),
        "emulation diverged: {d} (logit scale {scale})"
    );
}

#[test]
#[should_panic(expected = "out of range")]
fn rejects_out_of_range_token() {
    let file = TempModel(ternary_model(12));
    let model = CpuModel::load(&file.0).unwrap();
    model.eval(&mut model.new_state(), &[N_VOCAB as u32]);
}
