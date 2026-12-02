//! The Gemma 4 device forward pass: [`Gemma4Gpu`], the math of
//! [`crate::gemma4`] (the specification; [`super::Gemma4Model`] is the
//! oracle) sequenced as [`bonsai_gpu::Backend`] ops. Nothing here knows
//! which backend it runs on: `Gemma4Gpu<NvBackend>` is the RTX 3080 path,
//! `Gemma4Gpu<CpuBackend>` runs the same code on the scalar oracle backend.
//!
//! ```no_run
//! use bonsai_api::Forward;
//! use bonsai_gpu::nv::NvBackend;
//! use bonsai_model::gemma4::{Gemma4Gpu, Gemma4GpuOptions};
//! let opts = Gemma4GpuOptions::new(8192);
//! let mut m = Gemma4Gpu::load_with("gemma-4-12B-it-Q4_K_M.gguf", NvBackend::new().unwrap(), opts).unwrap();
//! let logits = m.eval(&[2, 9259]).unwrap();     // soft-capped, n_vocab
//! let snap = m.snapshot().unwrap();
//! m.eval(&[236745]).unwrap();
//! m.restore(snap).unwrap();                     // back to position 2
//! # let _ = logits;
//! ```
//!
//! # Device memory ([`Gemma4MemPlan`], computed before anything is loaded)
//!
//! | what | size (12B Q4_K_M) | notes |
//! |---|---|---|
//! | weights | 7.19 GiB | K-quant matrices packed (`load_kquant`, Q6_K within 1 % of the file), one pool (`reserve_weights`); `token_embd` once for the gather and the tied head |
//! | sliding-window cache | 400 MiB | 40 layers x (K + V) x 2048 f16 x **1279 rows**, whatever the context |
//! | full-layer cache | 16 384 B per context token | 8 layers x (K + V) x 512 f16 |
//! | activation arena | 0.26 MB per chunk token | sized for [`Gemma4GpuOptions::chunk`] tokens |
//! | logits, RoPE tables, backend scratch | ~45 MiB | |
//!
//! [`Gemma4Gpu::load_with`] refuses with [`ModelError::Device`] when the plan
//! does not fit in the device's free memory minus
//! [`Gemma4GpuOptions::reserve`], and says the largest context that would.
//!
//! # The sliding-window cache is a compacted window, not full length
//!
//! A sliding-window layer's query at position `p` reads keys
//! `p - n_swa < j <= p` only, and those layers are where the cache bytes are
//! (328 KB per position against 16 KB for the full layers). Their cache is
//! therefore `swa_rows = n_swa - 1 + chunk` rows (1279) per layer, shared
//! row numbering for all of them: row `r` holds position `swa_base + r`.
//! The attention kernels need a query's keys contiguous, so this is not a
//! wrapping ring: when a pass of `n` tokens does not fit behind the rows in
//! use, the last `n_swa - 1` rows are moved to the front (device-to-device
//! copies in non-overlapping pieces) and `swa_base` advances. That happens
//! once per `chunk` tokens (every chunk of a long prefill, every 256 decoded
//! tokens) and costs a few milliseconds. `attention_window` is then called
//! on the buffer as it is: it only assumes that row `n_kv - 1` is the last
//! query and that the `window` rows before it are present.
//!
//! With `n_ctx <= swa_rows` nothing is ever moved (the cache is full
//! length). [`Gemma4GpuOptions::swa_rows`] can ask for more rows than the
//! minimum (fewer moves, and snapshots stay free for longer, see below).
//!
//! # Snapshots
//!
//! A snapshot is a position and the token prefix it was taken with; taking
//! one copies nothing and cannot fail. That is enough for the full layers
//! for the reason given in [`crate::gpu`]: rows are append-only by position,
//! a row is a function of the tokens up to it, and evaluating *different*
//! tokens below a snapshot's position marks it stale (`restore` then
//! errors, it is never silently wrong).
//!
//! The sliding-window rows a snapshot at `P` needs are `[P - (n_swa - 1), P)`.
//! They stay where they are until the buffer is compacted or rebased (after
//! `reset`, or by restoring another detached snapshot). Just before such an
//! event every live snapshot whose rows would be lost is **detached**: its
//! rows (at most 1023 x 328 KB = 335 MB) are downloaded to host memory, and
//! `restore` uploads them again. Host memory for detached snapshots is
//! bounded by [`Gemma4GpuOptions::snapshot_host_bytes`]; a snapshot that
//! cannot be detached within it becomes stale instead. A snapshot at the
//! current position survives a compaction without a copy (its rows are
//! exactly the ones kept).
//!
//! Rewinding without a snapshot would also be possible (it is not in the
//! `Forward` trait today): a `truncate(n)` is free whenever
//! `n - (n_swa - 1) >= swa_base` (or `swa_base == 0`), i.e. back to the last
//! compaction point: between 0 and `swa_rows - (n_swa - 1)` tokens, `chunk`
//! (256) at most with the default rows. `swa_rows = n_swa - 1 + chunk + N`
//! guarantees at least `N` tokens of free rewind at 328 KB per row.
//!
//! # Launches
//!
//! With primitive ops a layer is 31 kernel launches (1479 per decoded
//! token), about 2.5 us each plus whatever the op waits for memory.
//! [`Gemma4GpuOptions::fused`] (default) runs the glue as the backend's
//! fused gemma4 ops, each defined by a primitive sequence that a trace
//! still runs: `attn_prep` (three head norms, two RoPEs, two cache stores:
//! 7 launches -> 1) and `norm_add_norm` (post-norm, residual add, layer
//! scale, the next branch's input norm: 3-4 -> 1).
//! [`Gemma4GpuOptions::stack_ffn`] (default) loads `ffn_gate ++ ffn_up` as
//! one matrix where their formats agree. A one-token pass then runs
//! `attn_q`, `attn_k` and `attn_v` as one product launch
//! (`Backend::linear_kquant_multi`), the stacked gate / up product with the
//! GEGLU in its tail (`Backend::ffn_geglu_kquant`), and no reduce launch
//! after any product: 9 launches per layer, 440 per token (856 before
//! those three). Decode ms per token at 92 / 2076 tokens of context on the
//! 12B model: 16.45 / 16.97 (primitive), 15.15 / 15.66 (fused glue),
//! 14.89 / 15.41 (+ stacked ffn); see the README for the current numbers.
//!
//! # Activation rounding (`act_q8`, on by default)
//!
//! The reference llama.cpp backends round the input of every mat-mul to 8
//! bits per block (32 values on CUDA, 256 on the CPU), and this model's
//! output depends on it in places: at step 6 of the `t3000` greedy fixture
//! (3007 tokens of context) the exact pass, on the device as in the CPU
//! pass and with or without the f16 tensor-core prefill, is nearly flat
//! (top logit 0.5, the reference's token at logit -9), while with the
//! rounding it predicts the reference's token by 12 nats, as the reference
//! does (`tests/gemma4_gpu_reference.rs`, `long_context_report`). Matching
//! the reference therefore requires the rounding, and
//! [`Gemma4GpuOptions::act_q8`] is `Some(32)` by default (the reference's
//! CUDA block). `None` ([`Gemma4Gpu::set_act_q8`], `BONSAI_GEMMA_ACT_Q8=0`
//! in the server, `--act-q8 0` in the example) is the exact f32 pass.
//!
//! The rounding costs no launch: the K-quant products take the block size
//! (`Backend::linear_kquant_q8`) and round where their kernels stage the
//! activations. Batches are bit-identical to `Backend::round_q8` followed
//! by the plain product; one-token passes (decode) multiply the 8-bit
//! integers with the integer weight codes instead (`kq_rows`: exact
//! integer dot products per sub-block, as the reference's CUDA kernels do,
//! defined bit for bit by `bonsai_gpu::kq::matvec_q8_reference`), a few
//! 1e-7 of `sum |w x|` from the f32 products and faster
//! (`bonsai-gpu/tests/kquant.rs`). Only a trace, `fused: false`, a dense
//! matrix or a block other than 32 run the separate rounding kernel.
//!
//! # Numerics
//!
//! Passes of fewer than 32 tokens (the backend's K-quant batch threshold)
//! are exact f32 linears; larger passes round weights and activations to
//! f16 for the tensor cores (see `Backend::linear_kquant`). A prompt is cut
//! into equal passes of at most `chunk` tokens, so a long prompt has no
//! short exact tail. The K/V cache is f16 in both regimes (like the
//! reference server's default cache). RoPE angles are computed on the host
//! in f64 exactly as [`super::Gemma4Model`] does and uploaded per pass. The
//! final soft-cap is applied on the host, to the candidates of `eval_k` or
//! to the whole row of `eval`, with the oracle's arithmetic.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use bonsai_api::{Forward, Logits, SnapshotId};
use bonsai_gguf::{ggml_type, GgufFile, TensorInfo};
use bonsai_gpu::kq::{self, KqFormat};
use bonsai_gpu::{AttnArgs, AttnPrepArgs, Backend, Buf, DType, KqMat, NormKind, View};

use super::cpu::Gemma4Trace;
use super::hparams::Gemma4Hparams;
use crate::gpu::{LoadReport, Profile};
use crate::hparams::ModelError;

type DevResult<T> = bonsai_gpu::Result<T>;

fn dev(e: bonsai_gpu::Error) -> ModelError {
    ModelError::Device(e.to_string())
}

fn unsupported<T>(msg: String) -> Result<T, ModelError> {
    Err(ModelError::Unsupported(msg))
}

const MIB: usize = 1 << 20;

// ------------------------------------------------------------------ options

/// How to size a [`Gemma4Gpu`].
#[derive(Clone, Debug)]
pub struct Gemma4GpuOptions {
    /// Context window in tokens (rows of the full-attention layers' cache).
    pub n_ctx: usize,
    /// Most tokens run through the trunk in one pass; longer `eval` inputs
    /// are split into equal passes of at most this many.
    pub chunk: usize,
    /// Device memory to leave free for everyone else when deciding whether
    /// the model fits.
    pub reserve: usize,
    /// Rows of the sliding-window layers' cache. `None`: the minimum,
    /// `min(n_ctx, n_swa - 1 + chunk)`. More rows mean fewer compactions;
    /// `Some(n_ctx)` is a full-length cache (never compacted, snapshots
    /// never detach) at 328 KB per row on the 12B model.
    pub swa_rows: Option<usize>,
    /// Host memory that detached snapshots may hold in total (see the
    /// module docs, "Snapshots").
    pub snapshot_host_bytes: usize,
    /// Run the glue between the linears as the backend's fused ops (fewer
    /// kernel launches, same math). `false` runs the primitive sequences
    /// the fused ops are defined as (what a trace always does).
    pub fused: bool,
    /// Load `ffn_gate` and `ffn_up` as one row-stacked matrix where they
    /// have the same K-quant format (one product instead of two).
    pub stack_ffn: bool,
    /// Round the input of every mat-mul to 8 bits per block of this many
    /// values (`Backend::round_q8`), as the reference llama.cpp backends do
    /// (32: its CUDA backend, 256: its CPU backend). The default is
    /// `Some(32)`: matching the reference requires it. `None` is the exact
    /// f32 forward pass. See the module docs, "Activation rounding".
    pub act_q8: Option<usize>,
}

impl Gemma4GpuOptions {
    /// The value of an `act_q8` switch given as text (`BONSAI_GEMMA_ACT_Q8`,
    /// `--act-q8`): `0`, `off`, `none` or `exact` is the exact pass
    /// (`None`), a number the block size.
    pub fn parse_act_q8(s: &str) -> Result<Option<usize>, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "none" | "exact" => Ok(None),
            t => t.parse::<usize>().map(Some).map_err(|_| format!("act_q8: `{s}` is neither a block size nor 0 / off / none / exact")),
        }
    }

    pub fn new(n_ctx: usize) -> Self {
        Gemma4GpuOptions { n_ctx, chunk: 256, reserve: 300 * MIB, swa_rows: None, snapshot_host_bytes: 2048 * MIB, fused: true, stack_ffn: true, act_q8: Some(32) }
    }
}

/// Device memory needed by a Gemma 4 model, in bytes. See [`gemma4_mem_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gemma4MemPlan {
    /// All weights in their device layout, plus the small f32 tensors.
    pub weights: usize,
    /// Bytes of one sliding-window cache row over all sliding-window layers (K and V).
    pub swa_row: usize,
    /// Sliding-window cache rows for a long context: `n_swa - 1 + chunk`
    /// (or the option's larger value); a context shorter than that needs
    /// only `n_ctx` rows.
    pub swa_rows: usize,
    /// Full-attention layers' K and V rows for one context position.
    pub per_ctx_token: usize,
    /// Activation arena for one chunk, the logits row, RoPE tables and an
    /// allowance for the backend's own scratch.
    pub arena: usize,
}

impl Gemma4MemPlan {
    /// Sliding-window cache rows actually allocated for a context of `n_ctx`.
    pub fn swa_rows_for(&self, n_ctx: usize) -> usize {
        self.swa_rows.min(n_ctx)
    }
    /// Bytes of the sliding-window cache for a context of `n_ctx`.
    pub fn swa_cache(&self, n_ctx: usize) -> usize {
        self.swa_rows_for(n_ctx) * self.swa_row
    }
    /// Everything needed for a context of `n_ctx` tokens.
    pub fn total(&self, n_ctx: usize) -> usize {
        self.weights + self.arena + self.swa_cache(n_ctx) + n_ctx * self.per_ctx_token
    }
    /// Largest context that fits in `free` bytes of device memory while
    /// keeping `reserve` bytes free (0: not even an empty context fits).
    pub fn max_ctx(&self, free: usize, reserve: usize) -> usize {
        let avail = free.saturating_sub(reserve).saturating_sub(self.weights + self.arena);
        let long = avail.saturating_sub(self.swa_rows * self.swa_row) / self.per_ctx_token.max(1);
        if long >= self.swa_rows {
            long
        } else {
            (avail / (self.swa_row + self.per_ctx_token).max(1)).min(self.swa_rows)
        }
    }
}

/// Per-token widths (in f32) of the activation arena slots.
struct SlotWidths {
    e: usize,
    q: usize,
    kv: usize,
    ff: usize,
}

impl SlotWidths {
    fn new(hp: &Gemma4Hparams) -> Self {
        let l = 0..hp.n_layer;
        SlotWidths {
            e: hp.n_embd,
            q: l.clone().map(|il| hp.n_embd_q(il)).max().unwrap_or(0),
            kv: l.clone().map(|il| hp.n_embd_kv(il)).max().unwrap_or(0),
            ff: l.map(|il| hp.n_ff[il]).max().unwrap_or(0),
        }
    }
    /// x, h, t | q, ao | k, v | gate ++ up | act
    fn per_token(&self) -> usize {
        3 * self.e + 2 * self.q + 2 * self.kv + 3 * self.ff
    }
}

/// Dense element type of a non-K-quant matrix this pass can run.
fn dense_type(t: &TensorInfo) -> Option<DType> {
    match t.ggml_type {
        ggml_type::F32 => Some(DType::F32),
        ggml_type::F16 => Some(DType::F16),
        ggml_type::BF16 => Some(DType::BF16),
        _ => None,
    }
}

fn is_matrix(t: &TensorInfo) -> bool {
    t.dims.len() == 2 && (t.name == "token_embd.weight" || t.name == "output.weight" || t.name.starts_with("blk."))
}

/// Device bytes of a weight matrix (`None`: a type the device pass cannot run).
fn matrix_bytes(t: &TensorInfo) -> Option<(usize, bool)> {
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    if let Some(fmt) = KqFormat::from_ggml(t.ggml_type) {
        return (cols.is_multiple_of(kq::QK)).then(|| (kq::device_bytes(fmt, rows, cols), true));
    }
    dense_type(t).map(|_| ((t.nbytes as usize).next_multiple_of(256), false))
}

/// Device memory plan for the `gemma4` model in `gguf`, for passes of at
/// most `opts.chunk` tokens. Nothing is loaded.
pub fn gemma4_mem_plan(gguf: &GgufFile, hp: &Gemma4Hparams, opts: &Gemma4GpuOptions) -> Gemma4MemPlan {
    let mut weights = 0usize;
    for t in gguf.tensors() {
        weights += if is_matrix(t) { matrix_bytes(t).map_or(t.nbytes as usize, |b| b.0) } else { t.n_elements() as usize * 4 };
    }
    // the weight pool's own slack (see `reserve_weights`)
    weights += weights / 1024 + MIB;
    let (mut swa_row, mut per_ctx_token) = (0usize, 0usize);
    for il in 0..hp.n_layer {
        let row = 2 * hp.n_embd_kv(il) * 2;
        if hp.is_swa(il) {
            swa_row += row;
        } else {
            per_ctx_token += row;
        }
    }
    let chunk = opts.chunk.max(1);
    let min_rows = hp.n_swa - 1 + chunk;
    let swa_rows = opts.swa_rows.map_or(min_rows, |r| r.max(min_rows));
    let w = SlotWidths::new(hp);
    let n_head = hp.n_head.iter().copied().max().unwrap_or(1);
    let hd = hp.head_dim_full.max(hp.head_dim_swa);
    // backend scratch: f16 copy of the widest linear input, attention
    // partials (one record of head_dim + 2 per query head and key split),
    // mat-vec partial sums, and the allocator rounding of the few large buffers
    let backend = chunk * (w.ff * 2 + 4 * n_head * (hd + 2) * 4) + 32 * MIB;
    let rope = chunk * (hp.n_rot_swa + hp.n_rot_full) * 4;
    let arena = chunk * w.per_token() * 4 + hp.n_vocab * 4 + rope + backend;
    Gemma4MemPlan { weights, swa_row, swa_rows, per_ctx_token, arena }
}

// ------------------------------------------------------------------ weights

/// A bias-free projection on the device.
#[derive(Clone, Copy)]
enum Mat {
    Kq(KqMat),
    Dense { w: View, dtype: DType, rows: usize, cols: usize },
}

impl Mat {
    fn apply<B: Backend>(&self, be: &mut B, x: View, y: View, n: usize) -> DevResult<()> {
        match self {
            Mat::Kq(w) => be.linear_kquant(w, x, y, n),
            Mat::Dense { w, dtype, rows, cols } => be.linear_dense(*w, *dtype, *rows, *cols, x, y, n),
        }
    }

    /// The product of the activations rounded to 8 bits per `block`
    /// (`Backend::linear_kquant_q8`: `x` is left as it is). Only K-quant
    /// matrices fold the rounding in; see [`q8_in_place`].
    fn apply_q8<B: Backend>(&self, be: &mut B, x: View, y: View, n: usize, block: Option<usize>) -> DevResult<()> {
        match (self, block) {
            (Mat::Kq(w), Some(block)) => be.linear_kquant_q8(w, x, y, n, block),
            _ => self.apply(be, x, y, n),
        }
    }
}

/// Whether the 8-bit rounding of an input read by `mats` has to be done in
/// place by `Backend::round_q8` first (a dense matrix among them has no
/// product with the rounding folded in). Rounding twice is not the same as
/// rounding once, so it is one or the other for all readers of an input.
fn q8_in_place(mats: &[&Mat]) -> bool {
    mats.iter().any(|m| matches!(m, Mat::Dense { .. }))
}

/// `ffn_gate` and `ffn_up`: one row-stacked matrix, or two.
enum Ffn {
    Stacked(Mat),
    Split(Mat, Mat),
}

struct Layer {
    swa: bool,
    hd: usize,
    nh: usize,
    nkv: usize,
    n_rot: usize,
    attn_norm: View,
    wq: Mat,
    wk: Mat,
    /// `None`: V is the K projection (full layers of the 12B file).
    wv: Option<Mat>,
    wo: Mat,
    q_norm: View,
    k_norm: View,
    post_attn_norm: View,
    ffn_norm: View,
    ffn: Ffn,
    down: Mat,
    post_ffw_norm: View,
    out_scale: f32,
    /// f16 `[rows][nkv][hd]`; row 0 is position `swa_base` (sliding-window
    /// layers) or 0 (full layers).
    k_cache: View,
    v_cache: View,
}

/// Views of the activation arena (each holds `chunk` rows).
struct Slots {
    x: View,
    h: View,
    t: View,
    q: View,
    ao: View,
    k: View,
    v: View,
    gate: View,
    up: View,
    act: View,
    logits: View,
}

/// `theta_i = pos * pw[i] / ff[i]` per rotated pair, as the CPU oracle.
struct Rope {
    /// `base^(-2i/n_rot)`, f64
    pw: Vec<f64>,
    ff: Option<Vec<f32>>,
    /// device `[chunk][n_rot/2][2]` cos/sin of the current pass
    table: View,
}

impl Rope {
    fn new(n_rot: usize, base: f32, ff: Option<Vec<f32>>, table: View) -> Self {
        let pw = (0..n_rot / 2).map(|i| (base as f64).powf(-2.0 * i as f64 / n_rot as f64)).collect();
        Rope { pw, ff, table }
    }
    fn fill(&self, p0: usize, n: usize, out: &mut Vec<f32>) {
        out.clear();
        for p in p0..p0 + n {
            for (i, pw) in self.pw.iter().enumerate() {
                let f = self.ff.as_ref().map_or(1.0, |f| f[i] as f64);
                let theta = p as f64 * pw / f;
                out.push(theta.cos() as f32);
                out.push(theta.sin() as f32);
            }
        }
    }
}

/// Where a snapshot's sliding-window rows are.
enum SnapRows {
    /// In the device buffer, under the `swa_base` it was taken with.
    Attached,
    /// On the host: per sliding-window layer, K rows then V rows of
    /// positions `[lo, pos)`.
    Detached(Vec<u8>),
}

struct Snapshot {
    /// The tokens at positions `0..pos`.
    tokens: Vec<u32>,
    rows: SnapRows,
    /// `Some(reason)`: unusable.
    stale: Option<String>,
}

// -------------------------------------------------------------------- model

/// Gemma 4 on a [`Backend`], one sequence. Implements [`bonsai_api::Forward`].
pub struct Gemma4Gpu<B: Backend> {
    be: B,
    hp: Gemma4Hparams,
    opts: Gemma4GpuOptions,
    plan: Gemma4MemPlan,
    report: LoadReport,
    /// `token_embd`: the embedding gather
    embd: KqMat,
    /// the LM head (`token_embd` again unless the file has an `output.weight`)
    output: Mat,
    layers: Vec<Layer>,
    out_norm: View,
    rope_swa: Rope,
    rope_full: Rope,
    slots: Slots,
    // sliding-window cache geometry
    swa_kv: Buf,
    /// allocated rows per sliding-window layer
    swa_cap: usize,
    /// bytes of one K (or V) row of each sliding-window layer, in layer order
    swa_row_bytes: Vec<usize>,
    /// position held by row 0
    swa_base: usize,
    n_past: usize,
    /// Tokens at positions `0..n_past`.
    history: Vec<u32>,
    snapshots: HashMap<SnapshotId, Snapshot>,
    next_snapshot: SnapshotId,
    /// A device error interrupted a pass: the cache is undefined until
    /// `reset` or `restore`.
    poisoned: bool,
    prof: Option<Profile>,
    /// checkpoint names a trace reports (`None`: all)
    trace_names: Option<Vec<&'static str>>,
    chunk_capacity: usize,
    /// compactions of the sliding-window cache so far
    compactions: u64,
    scratch: Vec<f32>,
}

fn tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, ModelError> {
    g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))
}

/// Collects the small f32 tensors into one device buffer.
#[derive(Default)]
struct Params {
    data: Vec<f32>,
}

impl Params {
    fn tensor(&mut self, g: &GgufFile, name: &str, len: usize) -> Result<usize, ModelError> {
        let t = tensor(g, name)?;
        if t.n_elements() as usize != len {
            return unsupported(format!("{name}: {} elements, expected {len}", t.n_elements()));
        }
        let off = self.data.len();
        self.data.extend_from_slice(&g.dequantize_f32(t)?);
        Ok(off)
    }
}

struct Loader<'a, B: Backend> {
    be: &'a mut B,
    g: &'a GgufFile,
    weights: usize,
}

impl<B: Backend> Loader<'_, B> {
    /// `a ++ b` (both `n_in` wide, `n_out` rows) as one row-stacked K-quant
    /// matrix; `None` when they cannot be stacked (different or dense types).
    fn stacked(&mut self, a: &str, b: &str, n_in: usize, n_out: usize, want: bool) -> Result<Option<Mat>, ModelError> {
        let (ta, tb) = (tensor(self.g, a)?, tensor(self.g, b)?);
        let dims = [n_in as u64, n_out as u64];
        if !want || ta.ggml_type != tb.ggml_type || KqFormat::from_ggml(ta.ggml_type).is_none() || ta.dims != dims || tb.dims != dims || !n_in.is_multiple_of(kq::QK) {
            return Ok(None);
        }
        let bytes = [self.g.tensor_bytes(ta), self.g.tensor_bytes(tb)].concat();
        let w = self.be.load_kquant(&bytes, ta.ggml_type, 2 * n_out, n_in).map_err(dev)?;
        self.weights += kq::device_bytes(w.fmt, 2 * n_out, n_in);
        Ok(Some(Mat::Kq(w)))
    }

    /// Load the projection `name` (`n_in` wide, `n_out` rows).
    fn mat(&mut self, name: &str, n_in: usize, n_out: usize) -> Result<Mat, ModelError> {
        let t = tensor(self.g, name)?;
        if t.dims != [n_in as u64, n_out as u64] {
            return unsupported(format!("{name}: dims {:?}, expected [{n_in}, {n_out}]", t.dims));
        }
        let bytes = self.g.tensor_bytes(t);
        if KqFormat::from_ggml(t.ggml_type).is_some() {
            if !n_in.is_multiple_of(kq::QK) {
                return unsupported(format!("{name}: K-quant row length {n_in} is not a multiple of 256"));
            }
            let w = self.be.load_kquant(bytes, t.ggml_type, n_out, n_in).map_err(dev)?;
            self.weights += kq::device_bytes(w.fmt, n_out, n_in);
            return Ok(Mat::Kq(w));
        }
        let Some(dtype) = dense_type(t) else {
            return unsupported(format!("{name}: weight type {} (the device forward pass runs Q4_K, Q5_K, Q6_K, F32, F16, BF16)", bonsai_gguf::type_name(t.ggml_type)));
        };
        let buf = self.be.alloc(bytes.len().max(4)).map_err(dev)?;
        self.be.upload(buf.into(), bytes).map_err(dev)?;
        self.weights += bytes.len();
        Ok(Mat::Dense { w: buf.into(), dtype, rows: n_out, cols: n_in })
    }
}

impl<B: Backend> Gemma4Gpu<B> {
    /// Load `path` onto `backend` with a context of `n_ctx` tokens and the
    /// default [`Gemma4GpuOptions`].
    pub fn load(path: impl AsRef<Path>, backend: B, n_ctx: usize) -> Result<Self, ModelError> {
        Self::load_with(path, backend, Gemma4GpuOptions::new(n_ctx))
    }

    pub fn load_with(path: impl AsRef<Path>, mut be: B, opts: Gemma4GpuOptions) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let g = GgufFile::open(path.as_ref())?;
        let hp = Gemma4Hparams::from_gguf(&g)?;
        if opts.n_ctx == 0 || opts.chunk == 0 {
            return unsupported("n_ctx and chunk must be at least 1".into());
        }
        if let Some(block) = opts.act_q8 {
            let widths = (0..hp.n_layer).flat_map(|il| [hp.n_embd, hp.n_embd_q(il), hp.n_ff[il]]);
            if block == 0 || !block.is_multiple_of(32) || widths.clone().any(|w| !w.is_multiple_of(block)) {
                return unsupported(format!("act_q8 block {block}: must be a multiple of 32 dividing every mat-mul input width"));
            }
        }
        for t in g.tensors().iter().filter(|t| is_matrix(t)) {
            if matrix_bytes(t).is_none() {
                return unsupported(format!("{}: weight type {} / row length {} (the device forward pass runs Q4_K, Q5_K, Q6_K with rows of a multiple of 256, F32, F16, BF16)", t.name, bonsai_gguf::type_name(t.ggml_type), t.dims[0]));
            }
        }
        let plan = gemma4_mem_plan(&g, &hp, &opts);
        let (free_before, _) = be.mem_info().map_err(dev)?;
        let need = plan.total(opts.n_ctx);
        if free_before != usize::MAX && need.saturating_add(opts.reserve) > free_before {
            let mib = |b: usize| b / MIB;
            return Err(ModelError::Device(format!(
                "model does not fit: n_ctx {} needs {} MiB ({} weights + {} scratch + {} sliding-window cache of {} rows + {} full-attention cache at {} bytes per context token), \
                 the device has {} MiB free and {} MiB must stay free; the largest n_ctx that fits is {}",
                opts.n_ctx,
                mib(need),
                mib(plan.weights),
                mib(plan.arena),
                mib(plan.swa_cache(opts.n_ctx)),
                plan.swa_rows_for(opts.n_ctx),
                mib(opts.n_ctx * plan.per_ctx_token),
                plan.per_ctx_token,
                mib(free_before),
                mib(opts.reserve),
                plan.max_ctx(free_before, opts.reserve),
            )));
        }

        let e = hp.n_embd;
        let chunk = opts.chunk;

        // ---- caches and arena first: fail before the long upload
        let swa_cap = plan.swa_rows_for(opts.n_ctx);
        let swa_kv = be.alloc((swa_cap * plan.swa_row).max(4)).map_err(dev)?;
        let full_kv = be.alloc((opts.n_ctx * plan.per_ctx_token).max(4)).map_err(dev)?;
        let widths = SlotWidths::new(&hp);
        let arena = be.alloc(chunk * widths.per_token() * 4 + hp.n_vocab * 4).map_err(dev)?;
        let mut off = 0usize;
        let mut slot = |w: usize| {
            let v = arena.at_f32(off);
            off += w * chunk;
            v
        };
        let slots = Slots {
            x: slot(widths.e),
            h: slot(widths.e),
            t: slot(widths.e),
            q: slot(widths.q),
            ao: slot(widths.q),
            k: slot(widths.kv),
            v: slot(widths.kv),
            // adjacent: one stacked gate ++ up product of a single token lands here
            gate: slot(widths.ff),
            up: slot(widths.ff),
            act: slot(widths.ff),
            logits: slot(0),
        };

        // ---- RoPE: one table per layer kind, refilled every pass
        let rope_buf = be.alloc((chunk * (hp.n_rot_swa + hp.n_rot_full) * 4).max(4)).map_err(dev)?;
        let global_ff = g.tensor("rope_freqs.weight").map(|t| t.name.clone());
        let mut full_ff: Option<Vec<f32>> = None;
        let mut seen_full = false;
        for il in (0..hp.n_layer).filter(|il| !hp.is_swa(*il)) {
            let own = format!("blk.{il}.rope_freqs.weight");
            let name = if g.tensor(&own).is_some() { Some(own) } else { global_ff.clone() };
            let ff = match name {
                Some(name) => {
                    let t = tensor(&g, &name)?;
                    if t.n_elements() as usize != hp.n_rot_full / 2 {
                        return unsupported(format!("{name}: {} elements, expected {}", t.n_elements(), hp.n_rot_full / 2));
                    }
                    Some(g.dequantize_f32(t)?)
                }
                None => None,
            };
            if seen_full && ff != full_ff {
                return unsupported("full-attention layers with different rope_freqs".into());
            }
            full_ff = ff;
            seen_full = true;
        }
        let rope_swa = Rope::new(hp.n_rot_swa, hp.rope_freq_base_swa, None, rope_buf.at_f32(0));
        let rope_full = Rope::new(hp.n_rot_full, hp.rope_freq_base, full_ff, rope_buf.at_f32(chunk * hp.n_rot_swa));

        // ---- small f32 tensors: one buffer
        let mut p = Params::default();
        struct Small {
            attn_norm: usize,
            q_norm: usize,
            k_norm: usize,
            post_attn_norm: usize,
            ffn_norm: usize,
            post_ffw_norm: usize,
            out_scale: f32,
        }
        let mut small = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let hd = hp.head_dim(il);
            let out_scale = match g.tensor(&n("layer_output_scale")) {
                Some(t) if t.n_elements() == 1 => g.dequantize_f32(t)?[0],
                Some(_) => return unsupported(format!("{}: expected one element", n("layer_output_scale"))),
                None => 1.0,
            };
            small.push(Small {
                attn_norm: p.tensor(&g, &n("attn_norm"), e)?,
                q_norm: p.tensor(&g, &n("attn_q_norm"), hd)?,
                k_norm: p.tensor(&g, &n("attn_k_norm"), hd)?,
                post_attn_norm: p.tensor(&g, &n("post_attention_norm"), e)?,
                ffn_norm: p.tensor(&g, &n("ffn_norm"), e)?,
                post_ffw_norm: p.tensor(&g, &n("post_ffw_norm"), e)?,
                out_scale,
            });
        }
        let out_norm = p.tensor(&g, "output_norm.weight", e)?;
        let params = be.alloc_f32(&p.data).map_err(dev)?;
        let pv = |off: usize| params.at_f32(off);
        let mut ld = Loader { be: &mut be, g: &g, weights: p.data.len() * 4 };
        drop(p);

        // ---- the matrices, in file order of use. Announce the K-quant
        // total first so that they share one allocation.
        let pool: usize = g.tensors().iter().filter(|t| is_matrix(t)).filter_map(matrix_bytes).filter(|b| b.1).map(|b| b.0).sum();
        ld.be.reserve_weights(pool).ok(); // only a hint
        let te = tensor(&g, "token_embd.weight")?;
        let embd = match ld.mat("token_embd.weight", e, hp.n_vocab)? {
            Mat::Kq(w) => w,
            Mat::Dense { .. } => return unsupported(format!("token_embd.weight: type {} (the device embedding gather needs a K-quant table)", bonsai_gguf::type_name(te.ggml_type))),
        };
        let output = if g.tensor("output.weight").is_some() { ld.mat("output.weight", e, hp.n_vocab)? } else { Mat::Kq(embd) };

        let mut layers = Vec::with_capacity(hp.n_layer);
        let (mut swa_off, mut full_off) = (0usize, 0usize);
        let mut swa_row_bytes = Vec::new();
        for (il, sm) in small.iter().enumerate() {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let (n_q, n_kv, n_ff) = (hp.n_embd_q(il), hp.n_embd_kv(il), hp.n_ff[il]);
            let row = n_kv * 2;
            let (k_cache, v_cache) = if hp.is_swa(il) {
                let at = swa_off;
                swa_off += 2 * swa_cap * row;
                swa_row_bytes.push(row);
                (swa_kv.at(at), swa_kv.at(at + swa_cap * row))
            } else {
                let at = full_off;
                full_off += 2 * opts.n_ctx * row;
                (full_kv.at(at), full_kv.at(at + opts.n_ctx * row))
            };
            let wv = if g.tensor(&n("attn_v")).is_some() { Some(ld.mat(&n("attn_v"), e, n_kv)?) } else { None };
            layers.push(Layer {
                swa: hp.is_swa(il),
                hd: hp.head_dim(il),
                nh: hp.n_head[il],
                nkv: hp.n_head_kv[il],
                n_rot: hp.n_rot(il),
                attn_norm: pv(sm.attn_norm),
                wq: ld.mat(&n("attn_q"), e, n_q)?,
                wk: ld.mat(&n("attn_k"), e, n_kv)?,
                wv,
                wo: ld.mat(&n("attn_output"), n_q, e)?,
                q_norm: pv(sm.q_norm),
                k_norm: pv(sm.k_norm),
                post_attn_norm: pv(sm.post_attn_norm),
                ffn_norm: pv(sm.ffn_norm),
                ffn: match ld.stacked(&n("ffn_gate"), &n("ffn_up"), e, n_ff, opts.stack_ffn)? {
                    Some(gu) => Ffn::Stacked(gu),
                    None => Ffn::Split(ld.mat(&n("ffn_gate"), e, n_ff)?, ld.mat(&n("ffn_up"), e, n_ff)?),
                },
                down: ld.mat(&n("ffn_down"), n_ff, e)?,
                post_ffw_norm: pv(sm.post_ffw_norm),
                out_scale: sm.out_scale,
                k_cache,
                v_cache,
            });
        }
        let weights = ld.weights;

        be.sync().map_err(dev)?;
        let (free_after, _) = be.mem_info().map_err(dev)?;
        let report = LoadReport { seconds: t0.elapsed().as_secs_f64(), free_before, free_after, weights };
        Ok(Gemma4Gpu {
            be,
            hp,
            chunk_capacity: opts.chunk,
            opts,
            plan,
            report,
            embd,
            output,
            layers,
            out_norm: pv(out_norm),
            rope_swa,
            rope_full,
            slots,
            swa_kv,
            swa_cap,
            swa_row_bytes,
            swa_base: 0,
            n_past: 0,
            history: Vec::new(),
            snapshots: HashMap::new(),
            next_snapshot: 1,
            poisoned: false,
            prof: None,
            trace_names: None,
            compactions: 0,
            scratch: Vec::new(),
        })
    }

    pub fn hparams(&self) -> &Gemma4Hparams {
        &self.hp
    }
    pub fn options(&self) -> &Gemma4GpuOptions {
        &self.opts
    }
    /// The memory plan this model was sized with.
    pub fn mem_plan(&self) -> &Gemma4MemPlan {
        &self.plan
    }
    pub fn load_report(&self) -> &LoadReport {
        &self.report
    }
    /// The backend (for `mem_info`, backend-specific statistics, ...).
    pub fn backend(&self) -> &B {
        &self.be
    }
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.be
    }
    /// Change the number of tokens per pass (at most the `chunk` the model
    /// was loaded with, which sized the arena and the sliding-window cache).
    pub fn set_chunk(&mut self, chunk: usize) -> Result<(), String> {
        if chunk == 0 || chunk > self.chunk_capacity {
            return Err(format!("chunk must be in 1..={}", self.chunk_capacity));
        }
        self.opts.chunk = chunk;
        Ok(())
    }
    /// Switch the reference's 8-bit activation rounding on (block size) or
    /// off (`None`: the exact pass; see [`Gemma4GpuOptions::act_q8`], whose
    /// default is `Some(32)`). The block must divide every mat-mul input
    /// width and be a multiple of 32.
    pub fn set_act_q8(&mut self, block: Option<usize>) {
        self.opts.act_q8 = block;
    }
    /// Switch between the fused glue ops and their primitive sequences.
    pub fn set_fused(&mut self, on: bool) {
        self.opts.fused = on;
    }
    /// Number of live snapshots.
    pub fn n_snapshots(&self) -> usize {
        self.snapshots.len()
    }
    /// Host bytes held by detached snapshots.
    pub fn snapshot_host_bytes(&self) -> usize {
        self.snapshots
            .values()
            .map(|s| match &s.rows {
                SnapRows::Detached(d) => d.len(),
                SnapRows::Attached => 0,
            })
            .sum()
    }
    /// Rows allocated per sliding-window layer, and the position row 0 holds.
    pub fn swa_window(&self) -> (usize, usize) {
        (self.swa_cap, self.swa_base)
    }
    /// How often the sliding-window cache was compacted.
    pub fn compactions(&self) -> u64 {
        self.compactions
    }

    /// Start (`true`) or stop per-op timing. While on, every backend op is
    /// followed by a `sync`, so passes run slower; the times are per op in
    /// isolation. Starting clears earlier measurements.
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Profile::default);
    }
    /// Per-op times accumulated since [`set_profiling`](Self::set_profiling).
    pub fn profile(&self) -> Option<&Profile> {
        self.prof.as_ref()
    }

    /// [`Forward::eval`], reporting intermediate activations to `trace`
    /// with the names of [`super::Gemma4Model::eval_traced`] (see
    /// [`crate::gemma4`], "Trace points"), in the same order. The callback
    /// runs once per internal pass, so `n_tokens` is at most
    /// [`Gemma4GpuOptions::chunk`]; `result_norm` covers every token of the
    /// pass and `result_output` the last token of the call.
    pub fn eval_traced(&mut self, tokens: &[u32], trace: &mut dyn FnMut(Gemma4Trace<'_>)) -> Result<Vec<f32>, String> {
        match self.eval_impl(tokens, Some(trace), 0)? {
            Logits::Dense(l) => Ok(l),
            Logits::Sparse(_) => unreachable!("k = 0 asks for every logit"),
        }
    }

    /// [`eval_traced`](Self::eval_traced) reporting only the checkpoints
    /// named in `names` (each skipped checkpoint is a download saved; the
    /// primitive op sequence runs either way).
    pub fn eval_traced_only(&mut self, tokens: &[u32], names: &[&'static str], trace: &mut dyn FnMut(Gemma4Trace<'_>)) -> Result<Vec<f32>, String> {
        self.trace_names = Some(names.to_vec());
        let r = self.eval_traced(tokens, trace);
        self.trace_names = None;
        r
    }

    /// Bytes of `rows` rows of the sliding-window cache over all layers.
    fn swa_bytes(&self, rows: usize) -> usize {
        rows * self.plan.swa_row
    }

    /// First position a query at `p` needs from the sliding-window cache.
    fn swa_lo(&self, p: usize) -> usize {
        p.saturating_sub(self.hp.n_swa - 1)
    }

    /// Download the sliding-window rows of positions `[lo, hi)` (per layer K then V).
    fn download_swa(&mut self, lo: usize, hi: usize) -> DevResult<Vec<u8>> {
        let mut out = vec![0u8; self.swa_bytes(hi - lo)];
        let (mut at, mut layer_off) = (0usize, 0usize);
        for &row in &self.swa_row_bytes {
            for half in 0..2 {
                let src = self.swa_kv.at(layer_off + half * self.swa_cap * row + (lo - self.swa_base) * row);
                let n = (hi - lo) * row;
                self.be.download(src, &mut out[at..at + n])?;
                at += n;
            }
            layer_off += 2 * self.swa_cap * row;
        }
        Ok(out)
    }

    /// Detach every usable attached snapshot for which `keep(position)` is
    /// false: its rows are about to leave the device buffer.
    fn detach_snapshots(&mut self, keep: impl Fn(usize) -> bool) -> DevResult<()> {
        let ids: Vec<SnapshotId> = self.snapshots.iter().filter(|(_, s)| s.stale.is_none() && matches!(s.rows, SnapRows::Attached) && !keep(s.tokens.len())).map(|(id, _)| *id).collect();
        for id in ids {
            let pos = self.snapshots[&id].tokens.len();
            let lo = self.swa_lo(pos);
            let bytes = self.swa_bytes(pos - lo);
            if self.snapshot_host_bytes() + bytes > self.opts.snapshot_host_bytes {
                let why = format!("its {} MiB of sliding-window rows left the device and did not fit in the host budget of {} MiB", bytes / MIB, self.opts.snapshot_host_bytes / MIB);
                self.snapshots.get_mut(&id).unwrap().stale = Some(why);
                continue;
            }
            let data = self.download_swa(lo, pos)?;
            self.snapshots.get_mut(&id).unwrap().rows = SnapRows::Detached(data);
        }
        Ok(())
    }

    /// Make room in the sliding-window cache for `n` rows at position `p0`.
    fn prepare_rows(&mut self, p0: usize, n: usize) -> DevResult<()> {
        if self.swa_row_bytes.is_empty() {
            return Ok(());
        }
        if self.swa_base > self.swa_lo(p0) {
            // only after reset: the buffer starts beyond what this pass reads
            debug_assert_eq!(p0, 0);
            self.detach_snapshots(|_| false)?;
            self.swa_base = p0;
        }
        let used = p0 - self.swa_base;
        if used + n <= self.swa_cap {
            return Ok(());
        }
        // keep the rows the next queries can see, at the front
        let keep = used.min(self.hp.n_swa - 1);
        let gap = used - keep;
        debug_assert!(gap > 0 && keep + n <= self.swa_cap);
        self.detach_snapshots(|pos| pos == p0)?;
        let mut layer_off = 0usize;
        for &row in &self.swa_row_bytes {
            for half in 0..2 {
                let base = layer_off + half * self.swa_cap * row;
                // pieces of at most `gap` rows, front to back: never overlapping
                let mut done = 0;
                while done < keep {
                    let m = gap.min(keep - done);
                    self.be.copy(self.swa_kv.at(base + (gap + done) * row), self.swa_kv.at(base + done * row), m * row)?;
                    done += m;
                }
            }
            layer_off += 2 * self.swa_cap * row;
        }
        self.swa_base += gap;
        self.compactions += 1;
        if let Some(p) = self.prof.as_mut() {
            self.be.sync()?;
            p.add("compact swa cache");
        }
        Ok(())
    }

    /// Snapshots above `n_past` survive the coming rewrite of rows
    /// `n_past..` only if they were taken with these very tokens.
    fn check_snapshots(&mut self, tokens: &[u32]) {
        let p0 = self.n_past;
        for s in self.snapshots.values_mut().filter(|s| s.stale.is_none() && s.tokens.len() > p0) {
            let n = (s.tokens.len() - p0).min(tokens.len());
            if s.tokens[p0..p0 + n] != tokens[..n] {
                s.stale = Some(format!("other tokens were evaluated below its position {} since it was taken", s.tokens.len()));
            }
        }
    }

    /// `k`: the caller needs the `k` best logits only (0 = all).
    fn eval_impl(&mut self, tokens: &[u32], mut trace: Option<&mut (dyn FnMut(Gemma4Trace<'_>) + '_)>, k: usize) -> Result<Logits, String> {
        if tokens.is_empty() {
            return Err("eval needs at least one token".into());
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        if self.n_past + tokens.len() > self.opts.n_ctx {
            return Err(format!("context overflow: {} tokens at position {} exceed n_ctx {}", tokens.len(), self.n_past, self.opts.n_ctx));
        }
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= self.hp.n_vocab) {
            return Err(format!("token id {bad} out of range (n_vocab {})", self.hp.n_vocab));
        }
        self.check_snapshots(tokens);
        // equal passes: no short tail (which would run the slow exact path)
        let n_pass = tokens.len().div_ceil(self.opts.chunk);
        let size = tokens.len().div_ceil(n_pass);
        for (i, pass) in tokens.chunks(size).enumerate() {
            let last = i + 1 == n_pass;
            let r = self.prepare_rows(self.n_past, pass.len()).and_then(|_| self.forward(pass, last, trace.as_deref_mut()));
            if let Err(e) = r {
                self.poisoned = true;
                return Err(e.to_string());
            }
            self.n_past += pass.len();
            self.history.extend_from_slice(pass);
        }
        let n_vocab = self.hp.n_vocab;
        let cap = self.hp.final_logit_softcapping;
        // the oracle's arithmetic: scale by 1/c, tanh, scale by c
        let soft = |v: f32| match cap {
            Some(c) => (v * (1.0 / c)).tanh() * c,
            None => v,
        };
        let out = if k > 0 && trace.is_none() {
            self.be.top_candidates(self.slots.logits, n_vocab, k).map(|c| Logits::Sparse(c.into_iter().map(|(i, v)| (i, soft(v))).collect()))
        } else {
            self.be.download_f32(self.slots.logits, n_vocab).map(|mut l| {
                l.iter_mut().for_each(|v| *v = soft(*v));
                Logits::Dense(l)
            })
        };
        let out = match out {
            Ok(o) => o,
            Err(e) => {
                self.poisoned = true;
                return Err(e.to_string());
            }
        };
        if let Some(p) = self.prof.as_mut() {
            p.add(if k > 0 { "top-k logits" } else { "download logits" });
        }
        if let (Some(tr), Logits::Dense(l)) = (trace, &out) {
            tr(Gemma4Trace { layer: None, name: "result_output", n_tokens: 1, data: l });
        }
        Ok(out)
    }

    /// One pass of `tokens.len() <= chunk` tokens at positions `n_past..`.
    /// Queues everything; with `want_logits` the last token's (uncapped)
    /// logits end up in `slots.logits`.
    fn forward(&mut self, tokens: &[u32], want_logits: bool, trace: Option<&mut (dyn FnMut(Gemma4Trace<'_>) + '_)>) -> DevResult<()> {
        let Gemma4Gpu { be, hp, layers, slots: s, prof, embd, output, out_norm, n_past, rope_swa, rope_full, scratch, swa_base, opts, trace_names, .. } = self;
        let n = tokens.len();
        let p0 = *n_past;
        let e = hp.n_embd;
        let eps = hp.f_norm_rms_eps;
        let mut r = Run { be, prof: prof.as_mut(), trace, names: trace_names.as_deref(), n };
        if let Some(p) = r.prof.as_deref_mut() {
            r.be.sync()?;
            p.last = Some(Instant::now());
        }
        macro_rules! op {
            ($name:literal, $call:ident ( $($arg:expr),* $(,)? )) => {{
                r.be.$call($($arg),*)?;
                r.tick($name)?;
            }};
        }
        // a product; `$q8` is the block of the rounding folded into it
        macro_rules! lin {
            ($name:literal, $m:expr, $x:expr, $y:expr, $q8:expr) => {{
                $m.apply_q8(r.be, $x, $y, n, $q8)?;
                r.tick($name)?;
            }};
        }

        for rope in [&*rope_swa, &*rope_full] {
            rope.fill(p0, n, scratch);
            r.be.upload_f32(rope.table, scratch)?;
        }
        r.tick("rope tables")?;
        op!("embed", embed_kquant(embd, tokens, s.x));
        op!("scale", scale(s.x, s.x, n * e, hp.embd_scale()));
        r.emit(None, "inp_scaled", s.x, e)?;

        // A trace needs the values between the primitive ops.
        let fused = opts.fused && r.trace.is_none();
        let q8 = opts.act_q8;
        // The reference's 8-bit rounding of a mat-mul input (`act_q8`): the
        // block to fold into the products that read `$x`, after rounding
        // `$x` in place instead when one of the readers cannot fold it.
        // A trace runs the primitive sequence (a separate `round_q8`).
        macro_rules! q8 {
            ($x:expr, $width:expr, $mats:expr) => {{
                match q8 {
                    Some(block) if !fused || q8_in_place($mats) => {
                        op!("round_q8", round_q8($x, n * $width, block));
                        None
                    }
                    other => other,
                }
            }};
        }
        if fused {
            // every layer finds its normed input in `h`
            op!("norm", norm(NormKind::Rms, s.x, e, s.h, n, e, Some(layers[0].attn_norm), eps));
        }

        for (il, layer) in layers.iter().enumerate() {
            let l = Some(il);
            let (hd, nh, nkv) = (layer.hd, layer.nh, layer.nkv);
            let (n_q, n_kv, n_ff) = (nh * hd, nkv * hd, hp.n_ff[il]);
            let cs = if layer.swa { rope_swa.table } else { rope_full.table };
            // this pass's rows of the cache; row 0 of a sliding-window cache is `swa_base`
            let first = if layer.swa { *swa_base } else { 0 };
            let row = (p0 - first) * n_kv * 2;
            let k_dst = View { buf: layer.k_cache.buf, off: layer.k_cache.off + row };
            let v_dst = View { buf: layer.v_cache.buf, off: layer.v_cache.off + row };

            // ---- attention
            if !fused {
                op!("norm", norm(NormKind::Rms, s.x, e, s.h, n, e, Some(layer.attn_norm), eps));
            }
            r.emit(l, "attn_norm", s.h, e)?;
            let fold = match &layer.wv {
                Some(wv) => q8!(s.h, e, &[&layer.wq, &layer.wk, wv]),
                None => q8!(s.h, e, &[&layer.wq, &layer.wk]),
            };
            // q, k and v read the same input: one op (one launch per token
            // on the NVIDIA backend) when all three are K-quant matrices
            let qkv = match (fused, &layer.wq, &layer.wk, &layer.wv) {
                (true, Mat::Kq(q), Mat::Kq(k), Some(Mat::Kq(v))) => Some(([(q, s.q), (k, s.k), (v, s.v)], 3)),
                (true, Mat::Kq(q), Mat::Kq(k), None) => Some(([(q, s.q), (k, s.k), (k, s.k)], 2)),
                _ => None,
            };
            if let Some((mats, count)) = qkv {
                op!("linear attn_q+k+v", linear_kquant_multi(&mats[..count], s.h, n, fold));
            } else {
                lin!("linear attn_q", layer.wq, s.h, s.q, fold);
                r.emit(l, "Qcur", s.q, n_q)?;
                if !fused {
                    op!("norm heads", norm(NormKind::Rms, s.q, hd, s.q, n * nh, hd, Some(layer.q_norm), eps));
                    r.emit(l, "Qcur_normed", s.q, n_q)?;
                }
                lin!("linear attn_k", layer.wk, s.h, s.k, fold);
                r.emit(l, "Kcur", s.k, n_kv)?;
                if let Some(wv) = &layer.wv {
                    lin!("linear attn_v", wv, s.h, s.v, fold);
                }
            }
            if fused {
                let a = AttnPrepArgs { q: s.q, k: s.k, v: s.v, v_from_k: layer.wv.is_none(), q_norm: layer.q_norm, k_norm: layer.k_norm, cs, n_rot: layer.n_rot, k_dst, v_dst, n_tok: n, n_head: nh, n_head_kv: nkv, hd, eps };
                op!("attn_prep", attn_prep(&a));
            } else {
                if layer.wv.is_some() {
                    r.emit(l, "Vcur", s.v, n_kv)?;
                    op!("norm heads", norm(NormKind::Rms, s.v, hd, s.v, n * nkv, hd, None, eps));
                } else {
                    // V is the raw K projection, normed without a weight
                    r.emit(l, "Vcur", s.k, n_kv)?;
                    op!("norm heads", norm(NormKind::Rms, s.k, hd, s.v, n * nkv, hd, None, eps));
                }
                op!("norm heads", norm(NormKind::Rms, s.k, hd, s.k, n * nkv, hd, Some(layer.k_norm), eps));
                r.emit(l, "Kcur_normed", s.k, n_kv)?;
                r.emit(l, "Vcur_normed", s.v, n_kv)?;
                op!("rope", rope(s.q, cs, n, nh, hd, layer.n_rot));
                op!("rope", rope(s.k, cs, n, nkv, hd, layer.n_rot));
                r.emit(l, "Qcur_pos", s.q, n_q)?;
                r.emit(l, "Kcur_pos", s.k, n_kv)?;
                op!("store_f16", store_f16(s.k, k_dst, n * n_kv));
                op!("store_f16", store_f16(s.v, v_dst, n * n_kv));
            }
            let args = AttnArgs { q: s.q, k_cache: layer.k_cache, v_cache: layer.v_cache, out: s.ao, n_tok: n, n_kv: p0 - first + n, n_head: nh, n_head_kv: nkv, hd, scale: hp.f_attention_scale };
            if layer.swa {
                op!("attention (window)", attention_window(&args, hp.n_swa));
            } else {
                op!("attention (full)", attention(&args));
            }
            r.emit(l, "kqv_out", s.ao, n_q)?;
            let fold = q8!(s.ao, n_q, &[&layer.wo]);
            lin!("linear attn_output", layer.wo, s.ao, s.t, fold);
            r.emit(l, "attn_wo", s.t, e)?;
            if fused {
                // post-norm, residual add and the FFN's input norm
                op!("norm+add+norm", norm_add_norm(s.t, layer.post_attn_norm, s.x, 1.0, Some((layer.ffn_norm, s.h)), n, e, eps));
            } else {
                op!("norm", norm(NormKind::Rms, s.t, e, s.t, n, e, Some(layer.post_attn_norm), eps));
                r.emit(l, "attn_post_norm", s.t, e)?;
                op!("add", add(s.x, s.t, s.x, n * e));
                r.emit(l, "attn_out", s.x, e)?;
                op!("norm", norm(NormKind::Rms, s.x, e, s.h, n, e, Some(layer.ffn_norm), eps));
            }
            r.emit(l, "ffn_norm", s.h, e)?;

            // ---- feed-forward: down(gelu(gate(h)) * up(h))
            let act = match &layer.ffn {
                Ffn::Stacked(gu) => {
                    let fold = q8!(s.h, e, &[gu]);
                    // one product [n][gate | up] into the adjacent gate and up slots
                    match gu {
                        // ... and the GEGLU with it, as one op
                        Mat::Kq(w) if fused => op!("ffn_gate+up, geglu", ffn_geglu_kquant(w, s.h, s.gate, s.act, n, fold)),
                        _ => {
                            lin!("linear ffn_gate+up", gu, s.h, s.gate, fold);
                            op!("geglu", geglu_rows(s.gate, s.act, n, n_ff));
                        }
                    }
                    s.act
                }
                Ffn::Split(gate, up) => {
                    let fold = q8!(s.h, e, &[gate, up]);
                    lin!("linear ffn_gate", gate, s.h, s.gate, fold);
                    lin!("linear ffn_up", up, s.h, s.up, fold);
                    op!("gelu_mul", gelu_mul(s.gate, s.up, s.up, n * n_ff));
                    s.up
                }
            };
            r.emit(l, "ffn_geglu", act, n_ff)?;
            let fold = q8!(act, n_ff, &[&layer.down]);
            lin!("linear ffn_down", layer.down, act, s.t, fold);
            r.emit(l, "ffn_out", s.t, e)?;
            if fused {
                // post-norm, residual add, layer scale and the next layer's input norm
                let next = layers.get(il + 1).map(|nl| (nl.attn_norm, s.h));
                op!("norm+add+norm", norm_add_norm(s.t, layer.post_ffw_norm, s.x, layer.out_scale, next, n, e, eps));
            } else {
                op!("norm", norm(NormKind::Rms, s.t, e, s.t, n, e, Some(layer.post_ffw_norm), eps));
                r.emit(l, "ffn_post_norm", s.t, e)?;
                // residual, then the whole stream is scaled
                op!("add", add(s.x, s.t, s.x, n * e));
                op!("scale", scale(s.x, s.x, n * e, layer.out_scale));
            }
            r.emit(l, "l_out", s.x, e)?;
        }

        // ---- head: only the last token's logits are needed
        if r.trace.is_some() {
            op!("norm", norm(NormKind::Rms, s.x, e, s.h, n, e, Some(*out_norm), eps));
            r.emit(None, "result_norm", s.h, e)?;
        }
        if want_logits {
            let last = (n - 1) * e;
            if r.trace.is_none() {
                op!("norm", norm(NormKind::Rms, s.x.add_f32(last), e, s.h.add_f32(last), 1, e, Some(*out_norm), eps));
            }
            let fold = match q8 {
                Some(block) if !fused || q8_in_place(&[&*output]) => {
                    op!("round_q8", round_q8(s.h.add_f32(last), e, block));
                    None
                }
                other => other,
            };
            output.apply_q8(r.be, s.h.add_f32(last), s.logits, 1, fold)?;
            r.tick("linear lm_head")?;
        }
        Ok(())
    }
}

/// One pass: the backend plus the optional profiler and trace sink.
struct Run<'a, 't, B: Backend> {
    be: &'a mut B,
    prof: Option<&'a mut Profile>,
    trace: Option<&'a mut (dyn FnMut(Gemma4Trace<'_>) + 't)>,
    names: Option<&'a [&'static str]>,
    n: usize,
}

impl<B: Backend> Run<'_, '_, B> {
    #[inline]
    fn tick(&mut self, name: &'static str) -> DevResult<()> {
        if let Some(p) = self.prof.as_deref_mut() {
            self.be.sync()?;
            p.add(name);
        }
        Ok(())
    }

    /// Hand `[n][width]` at `v` to the trace sink, if any.
    fn emit(&mut self, layer: Option<usize>, name: &'static str, v: View, width: usize) -> DevResult<()> {
        if self.names.is_some_and(|ns| !ns.contains(&name)) {
            return Ok(());
        }
        if let Some(tr) = self.trace.as_deref_mut() {
            let data = self.be.download_f32(v, self.n * width)?;
            tr(Gemma4Trace { layer, name, n_tokens: self.n, data: &data });
            if let Some(p) = self.prof.as_deref_mut() {
                p.last = Some(Instant::now());
            }
        }
        Ok(())
    }
}

impl<B: Backend + Send> Forward for Gemma4Gpu<B> {
    fn n_ctx(&self) -> usize {
        self.opts.n_ctx
    }
    fn n_vocab(&self) -> usize {
        self.hp.n_vocab
    }
    fn n_past(&self) -> usize {
        self.n_past
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        match self.eval_impl(tokens, None, 0)? {
            Logits::Dense(l) => Ok(l),
            Logits::Sparse(_) => unreachable!("k = 0 asks for every logit"),
        }
    }

    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.eval_impl(tokens, None, k)
    }

    fn reset(&mut self) {
        // rows stay where they are: snapshots above still use them
        self.n_past = 0;
        self.history.clear();
        self.poisoned = self.be.sync().is_err();
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; nothing to snapshot".into());
        }
        let id = self.next_snapshot;
        self.next_snapshot += 1;
        self.snapshots.insert(id, Snapshot { tokens: self.history.clone(), rows: SnapRows::Attached, stale: None });
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        let s = self.snapshots.get(&id).ok_or_else(|| format!("unknown snapshot {id}"))?;
        if let Some(why) = &s.stale {
            return Err(format!("snapshot {id} is stale: {why}"));
        }
        let pos = s.tokens.len();
        if matches!(s.rows, SnapRows::Detached(_)) {
            // its rows go to the front of the buffer; everyone else's leave
            let lo = self.swa_lo(pos);
            let r = self.detach_snapshots(|_| false).and_then(|_| {
                let Some(Snapshot { rows: SnapRows::Detached(data), .. }) = self.snapshots.get(&id) else { unreachable!() };
                let (mut at, mut layer_off) = (0usize, 0usize);
                for &row in &self.swa_row_bytes {
                    for half in 0..2 {
                        let n = (pos - lo) * row;
                        self.be.upload(self.swa_kv.at(layer_off + half * self.swa_cap * row), &data[at..at + n])?;
                        at += n;
                    }
                    layer_off += 2 * self.swa_cap * row;
                }
                Ok(())
            });
            if let Err(e) = r {
                self.poisoned = true;
                return Err(format!("restore: {e}"));
            }
            self.swa_base = lo;
        }
        let s = &self.snapshots[&id];
        self.n_past = pos;
        self.history.clear();
        self.history.extend_from_slice(&s.tokens);
        self.poisoned = false;
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snapshots.remove(&id);
    }
}
