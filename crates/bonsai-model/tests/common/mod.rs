//! Tiny random `qwen35` GGUFs built on disk, shared by the model-free tests
//! (`synthetic.rs` for the CPU reference, `gpu_synthetic.rs` for the device
//! forward pass). Gemma 4 models: [`gemma`].
#![allow(dead_code)]

pub mod fixtures;
pub mod gemma;

use std::collections::BTreeMap;
use std::path::PathBuf;

// ---- tiny model geometry -------------------------------------------------

pub const N_VOCAB: usize = 32;
pub const N_EMBD: usize = 128;
pub const N_FF: usize = 384;
pub const N_HEAD: usize = 4;
pub const N_HEAD_KV: usize = 2;
pub const HEAD_DIM: usize = 64;
pub const N_ROT: usize = 16;
pub const GDN_D: usize = 64;
pub const GDN_NK: usize = 2;
pub const GDN_NV: usize = 4;
pub const D_CONV: usize = 4;
pub const N_LAYER: usize = 8; // layers 3 and 7 are full attention
pub const HAD_BLOCK: usize = 64;

pub const ATTN_W: usize = N_HEAD * HEAD_DIM; // 256
pub const KV_W: usize = N_HEAD_KV * HEAD_DIM; // 128
pub const KEY_DIM: usize = GDN_NK * GDN_D; // 128
pub const VALUE_DIM: usize = GDN_NV * GDN_D; // 256
pub const CONV_DIM: usize = 2 * KEY_DIM + VALUE_DIM; // 512

// ---- deterministic pseudo-random numbers ----------------------------------

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// uniform in [-1, 1)
    pub fn uniform(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 30) as f32 - 1.0
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform() * scale).collect()
    }
    pub fn signs(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| if self.next() & 1 == 0 { 1.0 } else { -1.0 })
            .collect()
    }
}

// ---- minimal GGUF writer ----------------------------------------------------

pub enum Kv {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
    BoolArr(Vec<bool>),
}

pub struct Tensor {
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub data: Vec<u8>,
}

#[derive(Default)]
pub struct Builder {
    pub kvs: Vec<(String, Kv)>,
    pub tensors: BTreeMap<String, Tensor>,
}

pub fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

impl Builder {
    pub fn kv(&mut self, key: &str, v: Kv) {
        self.kvs.push((key.to_string(), v));
    }

    pub fn f32_tensor(&mut self, name: &str, dims: &[usize], data: &[f32]) {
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
    pub fn ternary_tensor(&mut self, name: &str, n_in: usize, n_out: usize, rng: &mut Rng) {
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

    pub fn write(&self, tag: &str) -> PathBuf {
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
                Kv::BoolArr(x) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&7u32.to_le_bytes());
                    b.extend_from_slice(&(x.len() as u64).to_le_bytes());
                    x.iter().for_each(|&v| b.push(v as u8));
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
        // unique per call: tests run in parallel and the readers mmap the
        // file, so two tests must never write the same path
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "bonsai-model-test-{}-{}-{tag}.gguf",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, b).unwrap();
        path
    }
}

pub fn base_metadata(b: &mut Builder) {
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
pub fn projections() -> Vec<(String, usize, usize, bool)> {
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
pub fn small_tensors(b: &mut Builder, rng: &mut Rng) {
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

pub fn hadamard_naive(x: &[f32], block: usize) -> Vec<f32> {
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
pub fn fold(v: &[f32], signs: &[f32], grouped: bool) -> Vec<f32> {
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
pub fn dense_pair(seed: u64) -> (PathBuf, PathBuf) {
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
pub fn ternary_model(seed: u64) -> PathBuf {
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

/// [`ternary_model`] plus `prism.hadamard.*` metadata that declares every
/// PTQ1_0 projection folded (explicit signs, grouped `ssm_out` heads, latent
/// embedding table). The weights are random either way, so this is simply a
/// different random function whose evaluation needs every fold step.
pub fn ternary_model_folded(seed: u64) -> PathBuf {
    let mut rng = Rng(seed);
    let mut b = Builder::default();
    base_metadata(&mut b);
    let mut folded_names = Vec::new();
    for (name, n_in, n_out, is_folded) in projections() {
        if name.contains("ssm_alpha") || name.contains("ssm_beta") {
            let w = rng.vec(n_in * n_out, 1.5 / (n_in as f32).sqrt());
            b.f32_tensor(&name, &[n_in, n_out], &w);
        } else {
            b.ternary_tensor(&name, n_in, n_out, &mut rng);
            if is_folded {
                folded_names.push(name);
            }
        }
    }
    small_tensors(&mut b, &mut rng);
    let widths = [N_EMBD, ATTN_W, N_FF];
    let signs: Vec<Vec<f32>> = widths.iter().map(|&w| rng.signs(w)).collect();
    b.kv("prism.hadamard.version", Kv::U32(1));
    b.kv("prism.hadamard.block_size", Kv::U32(HAD_BLOCK as u32));
    b.kv("prism.hadamard.transform", Kv::Str("normalized-sylvester-walsh-hadamard".into()));
    b.kv("prism.hadamard.axis", Kv::Str("input-last-dimension".into()));
    b.kv("prism.hadamard.sign_mode", Kv::Str("explicit".into()));
    b.kv("prism.hadamard.weight_names", Kv::StrArr(folded_names));
    b.kv("prism.hadamard.inverse_weight_names", Kv::StrArr(vec!["token_embd.weight".into()]));
    b.kv("prism.hadamard.sign_widths", Kv::I32Arr(widths.iter().map(|&w| w as i32).collect()));
    b.kv("prism.hadamard.sign_values", Kv::I32Arr(signs.iter().flatten().map(|&s| s as i32).collect()));
    b.kv("prism.hadamard.gdn_v_grouped", Kv::Bool(true));
    b.write(&format!("ternary-folded-{seed}"))
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

pub fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.next() % N_VOCAB as u32).collect()
}

pub struct TempModel(pub PathBuf);

impl Drop for TempModel {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}


// ---- CPU reference vs device forward pass, checkpoint by checkpoint --------

/// Agreement of one trace-point name over all layers.
#[derive(Clone, Debug, Default)]
pub struct PointDiff {
    pub name: &'static str,
    /// checkpoints compared (layers)
    pub count: usize,
    /// worst `max|got - want| / rms(want)` and the layer it occurred in
    pub max_rel: f64,
    pub max_rel_layer: Option<usize>,
    /// worst `rms(got - want) / rms(want)`
    pub rms_rel: f64,
}

/// `(max|a-b| / rms(b), rms(a-b) / rms(b))`; the denominator is floored at
/// 1e-6 so all-zero checkpoints compare absolutely.
pub fn rel_err(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut max, mut sd, mut sw) = (0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let d = (*g as f64 - *w as f64).abs();
        assert!(d.is_finite(), "non-finite value: got {g}, want {w}");
        max = max.max(d);
        sd += d * d;
        sw += (*w as f64) * (*w as f64);
    }
    let rms = (sw / want.len() as f64).sqrt().max(1e-6);
    (max / rms, (sd / want.len() as f64).sqrt() / rms)
}

/// Run `tokens` through the CPU reference (on a helper thread) and through
/// `gpu_eval` (which must call the given sink for every device checkpoint,
/// e.g. `GpuModel::eval_traced`) in lockstep, comparing each checkpoint the
/// device reports with the CPU checkpoint of the same `(layer, name)`.
/// Returns per-name statistics in first-seen order, the CPU logits and the
/// device logits. `per_layer` receives `(layer, name, max_rel, rms_rel)`.
pub fn diff_traces(
    cpu: &bonsai_model::CpuModel,
    cpu_state: &mut bonsai_model::CpuState,
    tokens: &[u32],
    gpu_eval: impl FnOnce(&mut dyn FnMut(bonsai_model::TraceItem<'_>)) -> Vec<f32>,
    mut per_layer: impl FnMut(Option<usize>, &'static str, f64, f64),
) -> (Vec<PointDiff>, Vec<f32>, Vec<f32>) {
    type Item = (Option<usize>, &'static str, usize, Vec<f32>);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Item>(2);
    std::thread::scope(|scope| {
        let cpu_thread = scope.spawn(move || {
            cpu.eval_traced(cpu_state, tokens, &mut |it| {
                tx.send((it.layer, it.name, it.n_tokens, it.data.to_vec())).ok();
            })
        });
        let mut stats: Vec<PointDiff> = Vec::new();
        let gpu_logits = gpu_eval(&mut |it| {
            // the device reports a subset of the CPU checkpoints, in the same order
            let (layer, name, n_tokens, want) = loop {
                let item = rx.recv().expect("CPU trace ended before the device trace");
                if (item.0, item.1) == (it.layer, it.name) {
                    break item;
                }
                assert!(item.1 == "conv_output_raw", "device skipped checkpoint {:?} {} (at {:?} {})", item.0, item.1, it.layer, it.name);
            };
            assert_eq!(n_tokens, it.n_tokens, "{layer:?} {name}: token count");
            assert_eq!(want.len(), it.data.len(), "{layer:?} {name}: width");
            let (max_rel, rms_rel) = rel_err(it.data, &want);
            per_layer(layer, name, max_rel, rms_rel);
            let i = match stats.iter().position(|s| s.name == name) {
                Some(i) => i,
                None => {
                    stats.push(PointDiff { name, ..Default::default() });
                    stats.len() - 1
                }
            };
            let s = &mut stats[i];
            s.count += 1;
            if max_rel >= s.max_rel {
                s.max_rel = max_rel;
                s.max_rel_layer = layer;
            }
            s.rms_rel = s.rms_rel.max(rms_rel);
        });
        drop(rx);
        let cpu_logits = cpu_thread.join().unwrap();
        (stats, cpu_logits, gpu_logits)
    })
}

/// log-softmax over the full vocabulary, in f64.
pub fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

pub fn top_ids(logits: &[f32], n: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    idx.truncate(n);
    idx
}

pub fn argmax(logits: &[f32]) -> u32 {
    top_ids(logits, 1)[0]
}

/// Agreement of two logit vectors.
#[derive(Clone, Debug)]
pub struct LogitDiff {
    pub argmax_same: bool,
    /// ids common to both top-`k` lists
    pub overlap: usize,
    pub k: usize,
    /// |logprob difference| of the reference argmax
    pub top1: f64,
    /// mean / max |logprob difference| over the reference top-`k`
    pub mean: f64,
    pub max: f64,
    /// max |logit difference| over the whole vocabulary
    pub max_logit: f64,
}

pub fn logit_diff(got: &[f32], want: &[f32], k: usize) -> LogitDiff {
    let k = k.min(want.len());
    let (lg, lw) = (log_softmax(got), log_softmax(want));
    let (tg, tw) = (top_ids(got, k), top_ids(want, k));
    let d: Vec<f64> = tw.iter().map(|&i| (lg[i as usize] - lw[i as usize]).abs()).collect();
    LogitDiff {
        argmax_same: tg[0] == tw[0],
        overlap: tw.iter().filter(|i| tg.contains(i)).count(),
        k,
        top1: d[0],
        mean: d.iter().sum::<f64>() / k as f64,
        max: d.iter().cloned().fold(0.0, f64::max),
        max_logit: got.iter().zip(want).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max),
    }
}

impl std::fmt::Display for LogitDiff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "argmax {}, top-{} overlap {}/{}, |dlogprob| top-1 {:.2e} mean {:.2e} max {:.2e}, max |dlogit| {:.2e}",
            if self.argmax_same { "same" } else { "DIFFERENT" },
            self.k,
            self.overlap,
            self.k,
            self.top1,
            self.mean,
            self.max,
            self.max_logit
        )
    }
}

/// `VocabData` for `bonsai_tok::Tokenizer` from GGUF `tokenizer.ggml.*` metadata.
pub fn vocab_from_gguf(g: &bonsai_gguf::GgufFile) -> bonsai_tok::VocabData {
    let strs = |k: &str| g.meta_str_array(k).map(|v| v.to_vec()).unwrap_or_default();
    bonsai_tok::VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or_default().to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or_default().to_string(),
        tokens: strs("tokenizer.ggml.tokens").into_iter().map(String::into_bytes).collect(),
        token_types: g.meta_i64_array("tokenizer.ggml.token_type").unwrap_or_default().into_iter().map(|t| t as i32).collect(),
        merges: strs("tokenizer.ggml.merges"),
        bos_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
        eos_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
        eot_id: g.meta_u32("tokenizer.ggml.eot_token_id"),
        eom_id: g.meta_u32("tokenizer.ggml.eom_token_id"),
        pad_id: g.meta_u32("tokenizer.ggml.padding_token_id"),
        fim_pad_id: g.meta_u32("tokenizer.ggml.fim_pad_token_id"),
        fim_rep_id: g.meta_u32("tokenizer.ggml.fim_rep_token_id"),
        fim_sep_id: g.meta_u32("tokenizer.ggml.fim_sep_token_id"),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}
