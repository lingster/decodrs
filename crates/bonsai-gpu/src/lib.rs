//! `bonsai-gpu`: the tensor ops qwen35 / PTQ1_0 inference needs, behind a thin
//! backend trait.
//!
//! * [`Backend`] is the only thing model code sees: opaque buffer handles,
//!   alloc / upload / download / copy, and a modest set of (partly fused)
//!   tensor ops. It is object safe (`Box<dyn Backend>`).
//! * [`cpu::CpuBackend`] is a plain scalar Rust implementation. It is the
//!   test oracle for the GPU kernels and proves the trait is not
//!   NVIDIA-shaped.
//! * [`nv::NvBackend`] drives an NVIDIA GPU through the *driver* library
//!   `libcuda.so.1` only (hand-declared FFI, `dlopen`), with kernels
//!   hand-written in PTX (`kernels/*.ptx`) and assembled to SASS at build
//!   time. Tuned for an RTX 3080 (sm_86).
//!
//! # Conventions shared by every op
//!
//! * Activations are `f32`, little endian, row-major `[n_tok, dim]`
//!   ("token-major"): element `(t, i)` lives at `t*dim + i`. This is the same
//!   memory order as ggml's `[dim, n_tok]` tensors.
//! * A [`View`] is `(buffer, byte offset)`. Offsets of f32 data must be
//!   multiples of 4 (f16 data: 2). Ops never bounds-check on the GPU; the
//!   backends check sizes on the host and return [`Error::Shape`].
//! * Unless an op says "in place OK", inputs and outputs must not overlap.
//! * Only one sequence (ggml `n_seqs == 1`) is supported.
//! * Ops are asynchronous on GPU backends; [`Backend::download`] and
//!   [`Backend::sync`] are the synchronisation points.

pub mod cpu;
pub mod host;
pub mod kq;
pub mod nv;
pub mod ptq;
pub mod q6;

use std::fmt;

/// Error type of every backend call.
#[derive(Debug, Clone)]
pub enum Error {
    /// The backend cannot run on this machine (no device / driver).
    Unavailable(String),
    /// A driver / device call failed.
    Device(String),
    /// Arguments are inconsistent (sizes, alignment, unknown handle).
    Shape(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Unavailable(s) => write!(f, "backend unavailable: {}", s),
            Error::Device(s) => write!(f, "device error: {}", s),
            Error::Shape(s) => write!(f, "bad arguments: {}", s),
        }
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Opaque handle to a backend-owned buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Buf(pub(crate) u32);

impl Buf {
    /// View starting `off` **bytes** into the buffer.
    pub fn at(self, off: usize) -> View {
        View { buf: self, off }
    }
    /// View starting `n` f32 elements into the buffer.
    pub fn at_f32(self, n: usize) -> View {
        View { buf: self, off: n * 4 }
    }
}

/// A position inside a buffer: `(buffer, byte offset)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub buf: Buf,
    pub off: usize,
}

impl From<Buf> for View {
    fn from(b: Buf) -> View {
        View { buf: b, off: 0 }
    }
}

impl View {
    /// Advance by `n` f32 elements.
    pub fn add_f32(self, n: usize) -> View {
        View { buf: self.buf, off: self.off + 4 * n }
    }
}

/// A PTQ1_0 weight matrix living on the backend, `rows x cols`
/// (`rows` = output features, `cols` = input features, `cols % 128 == 0`).
///
/// The device copy holds the on-disk 28-byte `block_ptq1_0` blocks
/// unmodified and at the same total size; a backend may only choose the
/// *order* of whole blocks (see [`nv::PtqLayout`]).
#[derive(Clone, Copy, Debug)]
pub struct PtqMat {
    pub buf: Buf,
    pub rows: usize,
    pub cols: usize,
}

/// Element type of a dense (non-ternary) weight matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    /// IEEE binary16.
    F16,
    /// bfloat16 (upper 16 bits of an f32), ggml type 30.
    BF16,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            _ => 2,
        }
    }
}

/// Which normalisation [`Backend::norm`] applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormKind {
    /// `y = x / sqrt(mean(x^2) + eps) * w` (ggml `rms_norm` + `mul`).
    Rms,
    /// `y = x / max(sqrt(sum(x^2)), eps) * w` (ggml `l2_norm`).
    L2,
}

/// Arguments of [`Backend::gdn_delta`] (gated-delta-net recurrence).
#[derive(Clone, Copy, Debug)]
pub struct GdnArgs {
    /// `[n_tok, 2*hk*s + hv*s]` f32: per token `q[hk][s] | k[hk][s] | v[hv][s]`
    /// (the SiLU'd conv output, *before* the q/k L2 norm).
    pub qkv: View,
    /// `[n_tok, hv]` f32 raw (pre-softplus) decay logits.
    pub alpha: View,
    /// `[n_tok, hv]` f32 raw (pre-sigmoid) write gates.
    pub beta: View,
    /// `[hv]` f32 `ssm_dt.bias`.
    pub dt_bias: View,
    /// `[hv]` f32 `ssm_a`.
    pub a: View,
    /// `[hv, s, s]` f32 recurrent state, updated in place. Element
    /// `(h, j, i)` at `(h*s + j)*s + i` is ggml's `s_out[j*S + i]`
    /// (i.e. `S[i][j]`, row `j` contiguous).
    pub state: View,
    /// `[n_tok, hv, s]` f32 output.
    pub out: View,
    pub n_tok: usize,
    /// number of q/k heads (16); v head `h` uses q/k head `h % hk`.
    pub hk: usize,
    /// number of v heads (48).
    pub hv: usize,
    /// head dim (128).
    pub s: usize,
    /// eps of the q/k L2 norm (`f_norm_rms_eps`).
    pub eps: f32,
}

/// Arguments of [`Backend::attention`].
#[derive(Clone, Copy, Debug)]
pub struct AttnArgs {
    /// `[n_tok, n_head, hd]` f32 queries (normed + RoPE'd).
    pub q: View,
    /// key cache, f16 `[n_kv.., n_head_kv, hd]`; row `p` = absolute position `p`.
    pub k_cache: View,
    /// value cache, same layout as `k_cache`.
    pub v_cache: View,
    /// `[n_tok, n_head, hd]` f32 output.
    pub out: View,
    /// number of query tokens; they are the *last* `n_tok` cache rows.
    pub n_tok: usize,
    /// total number of valid cache rows (past + the `n_tok` new ones).
    pub n_kv: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    /// score scale, `1/sqrt(hd)` for qwen35.
    pub scale: f32,
}

/// Arguments of [`Backend::gdn_delta_spec`].
#[derive(Clone, Copy, Debug)]
pub struct GdnSpecArgs {
    /// As for [`Backend::gdn_delta`], except that `n_tok` counts the
    /// pre-roll token (if any) and `alpha` / `beta` hold only the gates of
    /// the tokens *after* it, row `i` starting `i * gate_stride` floats in.
    /// `qkv` and `out` have `n_tok` rows (the pre-roll token's first).
    pub gdn: GdnArgs,
    /// Distance in f32 between consecutive tokens' gate rows (`>= hv`).
    pub gate_stride: usize,
    /// `(alpha, beta)`, `[hv]` each: the gates of a pre-roll token 0.
    pub pre: Option<(View, View)>,
    /// The last token is speculative: it produces its output but the state
    /// is left as it was before it.
    pub spec: bool,
}

/// A dense 6-bit matrix (GGUF `Q6_K` weights, exactly) on the backend,
/// `rows x cols`, `cols % 256 == 0`. The backend chooses the layout.
#[derive(Clone, Copy, Debug)]
pub struct Q6Mat {
    pub buf: Buf,
    pub rows: usize,
    pub cols: usize,
}

/// A K-quant matrix (GGUF `Q4_K`, `Q5_K` or `Q6_K` weights, exactly) on the
/// backend, `rows x cols` (`rows` = output features, `cols` = input
/// features, `cols % 256 == 0`), created by [`Backend::load_kquant`].
///
/// The backend chooses the layout and stays at (Q6_K: within 1 % of) the
/// on-disk size; see [`kq`]. The same handle serves
/// [`Backend::linear_kquant`] (any `n_tok`) and [`Backend::embed_kquant`],
/// so a tied embedding / output matrix is uploaded once.
#[derive(Clone, Copy, Debug)]
pub struct KqMat {
    pub buf: Buf,
    pub fmt: kq::KqFormat,
    pub rows: usize,
    pub cols: usize,
}

/// Arguments of [`Backend::attn_prep`] (gemma4: what sits between the
/// q / k / v projections and attention).
#[derive(Clone, Copy, Debug)]
pub struct AttnPrepArgs {
    /// `[n_tok, n_head, hd]` f32 raw Q projection; normed and rotated in place.
    pub q: View,
    /// `[n_tok, n_head_kv, hd]` f32 raw K projection. Scratch afterwards.
    pub k: View,
    /// `[n_tok, n_head_kv, hd]` f32: the raw V projection, or (with
    /// `v_from_k`) a scratch area of that size. Scratch afterwards.
    pub v: View,
    /// V is the raw K projection (gemma4 full-attention layers).
    pub v_from_k: bool,
    /// `[hd]` f32 weights of the per-head RMS norms of Q and K.
    pub q_norm: View,
    pub k_norm: View,
    /// `[n_tok, n_rot/2, 2]` f32 cos/sin, as for [`Backend::rope`].
    pub cs: View,
    pub n_rot: usize,
    /// f16 `[n_tok, n_head_kv, hd]` destinations: these tokens' rows of the
    /// K and V caches.
    pub k_dst: View,
    pub v_dst: View,
    pub n_tok: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub eps: f32,
}

/// The op-level GPU adapter. A different vendor implements this trait with
/// its own kernels; model code is written against it only.
pub trait Backend {
    /// Short backend name (`"cpu"`, `"nv"`).
    fn name(&self) -> &'static str;

    // ------------------------------------------------------------ memory

    /// Allocate `bytes` bytes, zero-initialised.
    fn alloc(&mut self, bytes: usize) -> Result<Buf>;
    /// Release a buffer (also for [`PtqMat::buf`]).
    fn free(&mut self, buf: Buf) -> Result<()>;
    /// Size in bytes of a buffer.
    fn size_of(&self, buf: Buf) -> Result<usize>;
    /// Copy host bytes into a buffer.
    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()>;
    /// Copy buffer bytes to the host. Waits for all pending ops.
    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()>;
    /// Device-to-device copy (state snapshot / restore, KV shifts).
    /// Regions must not overlap.
    fn copy(&mut self, src: View, dst: View, bytes: usize) -> Result<()>;
    /// Set `bytes` bytes at `dst` to zero (resetting recurrent state).
    fn zero(&mut self, dst: View, bytes: usize) -> Result<()> {
        let chunk = vec![0u8; bytes.min(1 << 20)];
        let mut done = 0;
        while done < bytes {
            let n = chunk.len().min(bytes - done);
            self.upload(View { buf: dst.buf, off: dst.off + done }, &chunk[..n])?;
            done += n;
        }
        Ok(())
    }
    /// Wait until every queued op has finished.
    fn sync(&mut self) -> Result<()>;
    /// `(free, total)` device memory in bytes (host RAM figures are not
    /// reported by the CPU backend: it returns `(usize::MAX, usize::MAX)`).
    fn mem_info(&self) -> Result<(usize, usize)>;

    // ----------------------------------------------------------- weights

    /// Hint that about `bytes` bytes of PTQ1_0 matrices are about to be
    /// loaded with [`Backend::load_ptq1_0`]. A backend whose allocator rounds
    /// every allocation up (a GPU driver: 2 MiB pages) can then carve them
    /// from one allocation; freeing the matrices releases it. Optional.
    fn reserve_weights(&mut self, bytes: usize) -> Result<()> {
        let _ = bytes;
        Ok(())
    }

    /// Take a PTQ1_0 matrix exactly as stored in the GGUF: `rows` rows of
    /// `cols/128` 28-byte blocks (`data.len() == rows*cols/128*28`).
    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat>;

    // ------------------------------------------------------------ linear

    /// `y[t, r] = sum_c W[r, c] * x[t, c]`, `x: [n_tok, cols]`,
    /// `y: [n_tok, rows]`. No bias. This is >90 % of the run time.
    ///
    /// Accuracy contract: for `n_tok` below the backend's batch threshold the
    /// result is the exact f32 dot product up to summation order; above it
    /// the NVIDIA backend rounds activations to 16-bit fixed point per
    /// 128-column block first (see `nv`).
    fn linear_ptq1_0(&mut self, w: &PtqMat, x: View, y: View, n_tok: usize) -> Result<()>;

    /// [`Backend::linear_ptq1_0`] for a *stacked* matrix: several projections
    /// of the same input whose on-disk bytes were concatenated row-wise and
    /// loaded as one matrix (e.g. `ffn_up ++ ffn_gate`, `attn_qkv ++
    /// attn_gate`, `attn_q ++ attn_k ++ attn_v`). `outs` lists 1..=3
    /// `(rows_i, y_i)` segments in row order, `sum rows_i == w.rows`; segment
    /// `i` is written as its own `[n_tok, rows_i]` array at `y_i`.
    ///
    /// One call replaces up to three and shares the per-input work between
    /// them; prefer it wherever projections share an input.
    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize) -> Result<()>;

    /// Dense `y[t, r] = sum_c W[r, c] * x[t, c]` for small F32/F16/BF16
    /// matrices stored row-major `[rows, cols]` at `w` (e.g. `ssm_alpha`,
    /// `ssm_beta`: 48 x 5120 BF16).
    fn linear_dense(&mut self, w: View, dtype: DType, rows: usize, cols: usize, x: View, y: View, n_tok: usize) -> Result<()>;

    /// Token-embedding gather: `y[t, :] = dequant(table[ids[t], :])`.
    /// `table` is an on-disk-order (row-major) PTQ1_0 matrix uploaded with
    /// [`Backend::upload`] (`cols/128*28` bytes per row); `y: [ids.len(), cols]`.
    fn embed_ptq1_0(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()>;

    // ------------------------------------------------------------- glue

    /// Blockwise normalised Walsh-Hadamard transform (Sylvester order) of
    /// every `block`-wide slice of every token row:
    /// `y = H (s ∘ x) / sqrt(block)` when `sign_after == false`, or
    /// `y = s ∘ (H x) / sqrt(block)` when `sign_after == true`
    /// (`signs: [width]` f32 of ±1, `None` = all ones).
    /// `width % block == 0`, `block` a power of two ≤ 1024. In place OK.
    #[allow(clippy::too_many_arguments)]
    fn hadamard(&mut self, x: View, y: View, n_tok: usize, width: usize, block: usize, signs: Option<View>, sign_after: bool) -> Result<()>;

    /// Group normalisation over `n_groups` groups of `dim` elements:
    /// group `g` reads `x[g*x_stride .. g*x_stride + dim]` (strides in f32
    /// elements) and writes `y[g*dim .. (g+1)*dim]`.
    /// `weight: [dim]` is applied elementwise (broadcast over groups),
    /// `None` = ones. In place OK when `x_stride == dim`.
    ///
    /// Used for layer norms (`n_groups = n_tok, dim = 5120`), per-head Q/K
    /// norms (`dim = 256`, Q read with `x_stride = 512` out of the joint
    /// Q|gate projection), the GDN output norm (`dim = 128`).
    #[allow(clippy::too_many_arguments)]
    fn norm(&mut self, kind: NormKind, x: View, x_stride: usize, y: View, n_groups: usize, dim: usize, weight: Option<View>, eps: f32) -> Result<()>;

    /// `y[i] = a[i] + b[i]`, `n` elements. In place OK (y may be a or b).
    fn add(&mut self, a: View, b: View, y: View, n: usize) -> Result<()>;

    /// `y[i] = silu(gate[i]) * x[i]`, `silu(g) = g / (1 + exp(-g))`.
    /// (SwiGLU FFN, GDN gated norm.) In place OK.
    fn silu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()>;

    /// `y[g*dim + i] = x[g*dim + i] * sigmoid(gate[g*gate_stride + i])`
    /// for `g < n_groups, i < dim` (attention output gate; the gate lives
    /// interleaved in the joint Q|gate projection). In place OK for x/y.
    #[allow(clippy::too_many_arguments)]
    fn sigmoid_mul(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_groups: usize, dim: usize) -> Result<()>;

    /// Rotary embedding, in place, NEOX pairing as used by ggml's MROPE:
    /// for each token `t`, head `h`, `i < n_rot/2`:
    /// `(x0, x1) = (x[i], x[i + n_rot/2])` ->
    /// `(x0*cos - x1*sin, x0*sin + x1*cos)` with
    /// `(cos, sin) = cs[t, i, 0..2]`. Elements `>= n_rot` are untouched.
    /// `x: [n_tok, n_head, hd]`, `cs: [n_tok, n_rot/2, 2]` f32
    /// (see [`host::mrope_table`]).
    fn rope(&mut self, x: View, cs: View, n_tok: usize, n_head: usize, hd: usize, n_rot: usize) -> Result<()>;

    /// Convert `n` f32 at `x` to IEEE f16 (round to nearest even) at `dst`.
    /// This is how K/V rows are appended to a KV cache.
    fn store_f16(&mut self, x: View, dst: View, n: usize) -> Result<()>;

    /// Tiled -> grouped head order (the `gdn_v_grouped` Hadamard fold):
    /// `y[t, k*rep + r, :] = x[t, r*nk + k, :]` for `k < nk, r < rep`,
    /// heads `hd` wide; `x, y: [n_tok, nk*rep, hd]`.
    fn regroup_heads(&mut self, x: View, y: View, n_tok: usize, hd: usize, nk: usize, rep: usize) -> Result<()>;

    // -------------------------------------------------------- attention

    /// Causal scaled-dot-product attention of `n_tok` new queries over a
    /// KV cache. Query `t` sits at absolute position `p = n_kv - n_tok + t`
    /// and attends cache rows `0..=p`. Head `h` uses KV head
    /// `h / (n_head / n_head_kv)`.
    ///
    /// `out[t, h, :] = sum_j softmax_j(scale * <q[t,h], K[j,kvh]>) * V[j,kvh]`
    fn attention(&mut self, a: &AttnArgs) -> Result<()>;

    // ---------------------------------------------------- gated delta net

    /// Causal depthwise conv1d with carried state, then SiLU.
    ///
    /// `x: [n_tok, ch]`, `state: [ch, ks-1]` (per channel the previous
    /// `ks-1` inputs, oldest first), `kernel: [ch, ks]`.
    /// With `in_c = state[c] ++ x[:, c]`:
    /// `y[t, c] = silu(sum_{i<ks} in_c[t + i] * kernel[c, i])`,
    /// then `state[c] = last ks-1 entries of in_c`. `y: [n_tok, ch]`.
    #[allow(clippy::too_many_arguments)]
    fn conv_silu(&mut self, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize) -> Result<()>;

    /// The gated-delta-rule recurrence (ggml `gated_delta_net` with raw
    /// gates), sequential over tokens, independent per v-head. Per token `t`
    /// and v-head `h` (q/k head `hq = h % hk`), with
    /// `q̂ = l2norm(q[t,hq])`, `k̂ = l2norm(k[t,hq])` (`x / max(|x|, eps)`),
    /// `β = sigmoid(beta[t,h])`,
    /// `g = a[h] * softplus(alpha[t,h] + dt_bias[h])` (softplus(x) = x for x > 20):
    ///
    /// ```text
    /// M        *= exp(g)                      (M = state[h], [s, s])
    /// d[j]      = (v[t,h,j] - <M[j,:], k̂>) * β
    /// M[j,:]   += d[j] * k̂
    /// out[t,h,j] = <M[j,:], q̂> / sqrt(s)
    /// ```
    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()>;

    // ------------------------------------------------------ fused ops
    //
    // Each of these is *defined* as the sequence of primitive ops in its
    // default body (which is what the CPU backend runs); a backend
    // overrides one only to do the same thing in fewer launches. A decode
    // step is ~1500 kernel launches with the primitives alone, and a tiny
    // kernel costs 2-5 us whatever it computes.

    /// [`Backend::linear_ptq1_0`] plus the residual update:
    /// `y[t, r] = res[t, r] + sum_c W[r, c] * x[t, c]`. `y` may be `res`.
    fn linear_ptq1_0_add(&mut self, w: &PtqMat, x: View, res: View, y: View, n_tok: usize) -> Result<()> {
        let tmp = self.alloc((n_tok * w.rows * 4).max(4))?;
        let r = self.linear_ptq1_0(w, x, tmp.into(), n_tok).and_then(|_| self.add(res, tmp.into(), y, n_tok * w.rows));
        self.free(tmp)?;
        r
    }

    /// RMS layer norm of every `[width]` row followed by the Hadamard fold
    /// of the result:
    /// `h = x / sqrt(mean(x^2) + eps) * weight`, `y = H (signs ∘ h) / sqrt(block)`.
    /// `h` itself is also written to `y_norm` when given (a consumer that is
    /// not folded). `x` must not overlap `y` or `y_norm`.
    #[allow(clippy::too_many_arguments)]
    fn norm_hadamard(&mut self, x: View, y_norm: Option<View>, y: View, n_tok: usize, width: usize, weight: Option<View>, eps: f32, block: usize, signs: Option<View>) -> Result<()> {
        let h = y_norm.unwrap_or(y);
        self.norm(NormKind::Rms, x, width, h, n_tok, width, weight, eps)?;
        self.hadamard(h, y, n_tok, width, block, signs, false)
    }

    /// What sits between a product and the folded linear that consumes it:
    /// optional per-head RMS norm (`head_norm = (weight [hd], hd, eps)`),
    /// optional SiLU gate, optional tiled -> grouped head regroup
    /// (`regroup = (hd, nk, rep)`, see [`Backend::regroup_heads`]), then the
    /// Hadamard fold:
    ///
    /// ```text
    /// v = x                                   [n_tok, width]
    /// v = rms_norm_hd(v; weight)              if head_norm
    /// v = silu(gate) * v                      if gate
    /// v = regroup_heads(v)                    if regroup
    /// y = H (signs ∘ v) / sqrt(block)
    /// ```
    ///
    /// `x` is scratch: its contents are unspecified afterwards. `y` may be
    /// `x` when `regroup` is `None`.
    #[allow(clippy::too_many_arguments)]
    fn gated_fold(
        &mut self,
        x: View,
        gate: Option<View>,
        y: View,
        n_tok: usize,
        width: usize,
        block: usize,
        signs: Option<View>,
        head_norm: Option<(View, usize, f32)>,
        regroup: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        if let Some((weight, hd, eps)) = head_norm {
            if hd == 0 || width % hd != 0 {
                return Err(Error::Shape("gated_fold: head dim must divide the width".into()));
            }
            self.norm(NormKind::Rms, x, hd, x, n_tok * (width / hd), hd, Some(weight), eps)?;
        }
        if let Some(g) = gate {
            self.silu_mul(g, x, x, n_tok * width)?;
        }
        let src = match regroup {
            Some((hd, nk, rep)) => {
                if hd * nk * rep != width {
                    return Err(Error::Shape("gated_fold: regroup geometry does not match the width".into()));
                }
                self.regroup_heads(x, y, n_tok, hd, nk, rep)?;
                y
            }
            None => x,
        };
        self.hadamard(src, y, n_tok, width, block, signs, false)
    }

    // -------------------------------------------------- provided helpers

    /// Upload f32 values.
    fn upload_f32(&mut self, dst: View, data: &[f32]) -> Result<()> {
        self.upload(dst, host::f32_bytes(data))
    }
    /// Download `n` f32 values.
    fn download_f32(&mut self, src: View, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0f32; n];
        self.download(src, host::f32_bytes_mut(&mut v))?;
        Ok(v)
    }
    /// Allocate a buffer holding `data`.
    fn alloc_f32(&mut self, data: &[f32]) -> Result<Buf> {
        let b = self.alloc(data.len().max(1) * 4)?;
        self.upload_f32(b.into(), data)?;
        Ok(b)
    }

    // ------------------------------------- draft-and-verify decode, MTP head
    //
    // Speculative decoding evaluates [token, drafted token] in one pass and
    // may throw the draft away. The recurrent ops below leave the carried
    // state *before* the speculative token; a later pass folds an accepted
    // draft in by replaying it as a pre-roll token (same arithmetic as if it
    // had been evaluated normally, so the state is bit-identical).

    /// [`Backend::conv_silu`] over the rows `[pre] ++ x[0..n_tok]`
    /// (`pre: [ch]`, optional), writing one output row per input row to `y`,
    /// and carrying the window as it is after the first `n_keep` of those
    /// rows (`n_keep <= rows`; `n_keep == rows` without `pre` is exactly
    /// `conv_silu`).
    #[allow(clippy::too_many_arguments)]
    fn conv_silu_spec(&mut self, pre: Option<View>, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize, n_keep: usize) -> Result<()> {
        let npre = pre.is_some() as usize;
        let rows = npre + n_tok;
        if n_keep > rows || ks < 2 {
            return Err(Error::Shape("conv_silu_spec: n_keep exceeds the number of rows".into()));
        }
        if rows == 0 {
            return Ok(());
        }
        let xs = self.alloc(rows * ch * 4)?;
        let st = self.alloc((ch * (ks - 1) * 4).max(4))?;
        let r = (|| {
            if let Some(p) = pre {
                self.copy(p, xs.into(), ch * 4)?;
            }
            if n_tok > 0 {
                self.copy(x, xs.at_f32(npre * ch), n_tok * ch * 4)?;
            }
            if n_keep > 0 {
                self.conv_silu(xs.into(), state, kernel, y, n_keep, ch, ks)?;
            }
            if n_keep < rows {
                self.copy(state, st.into(), ch * (ks - 1) * 4)?;
                self.conv_silu(xs.at_f32(n_keep * ch), st.into(), kernel, y.add_f32(n_keep * ch), rows - n_keep, ch, ks)?;
            }
            Ok(())
        })();
        self.free(xs)?;
        self.free(st)?;
        r
    }

    /// [`Backend::gdn_delta`] with an optional pre-roll token and an
    /// optional speculative last token, see [`GdnSpecArgs`].
    fn gdn_delta_spec(&mut self, a: &GdnSpecArgs) -> Result<()> {
        let g = a.gdn;
        let (l, hv, s) = (g.n_tok, g.hv, g.s);
        let npre = a.pre.is_some() as usize;
        if l < npre + a.spec as usize || a.gate_stride < hv {
            return Err(Error::Shape("gdn_delta_spec: n_tok must cover the pre-roll and speculative tokens".into()));
        }
        if l == 0 {
            return Ok(());
        }
        let al = self.alloc(l * hv * 4)?;
        let be = self.alloc(l * hv * 4)?;
        let st = self.alloc((hv * s * s * 4).max(4))?;
        let r = (|| {
            if let Some((pa, pb)) = a.pre {
                self.copy(pa, al.into(), hv * 4)?;
                self.copy(pb, be.into(), hv * 4)?;
            }
            for t in npre..l {
                self.copy(g.alpha.add_f32((t - npre) * a.gate_stride), al.at_f32(t * hv), hv * 4)?;
                self.copy(g.beta.add_f32((t - npre) * a.gate_stride), be.at_f32(t * hv), hv * 4)?;
            }
            let n_upd = l - a.spec as usize;
            if n_upd > 0 {
                self.gdn_delta(&GdnArgs { alpha: al.into(), beta: be.into(), n_tok: n_upd, ..g })?;
            }
            if a.spec {
                let w = 2 * g.hk * s + hv * s;
                self.copy(g.state, st.into(), hv * s * s * 4)?;
                self.gdn_delta(&GdnArgs {
                    qkv: g.qkv.add_f32(n_upd * w),
                    alpha: al.at_f32(n_upd * hv),
                    beta: be.at_f32(n_upd * hv),
                    state: st.into(),
                    out: g.out.add_f32(n_upd * hv * s),
                    n_tok: 1,
                    ..g
                })?;
            }
            Ok(())
        })();
        self.free(al)?;
        self.free(be)?;
        self.free(st)?;
        r
    }

    // ------------------------------------------- K-quant matrices (gemma4)

    /// Take a K-quant matrix exactly as stored in the GGUF: `ggml_type` 12
    /// (`Q4_K`), 13 (`Q5_K`) or 14 (`Q6_K`), `rows` rows of `cols/256` blocks
    /// (`data.len() == rows * cols/256 * block bytes`; GGUF dims are
    /// `[cols, rows]`). Honour [`Backend::reserve_weights`] like
    /// `load_ptq1_0`. Free with `free(mat.buf)`.
    fn load_kquant(&mut self, data: &[u8], ggml_type: u32, rows: usize, cols: usize) -> Result<KqMat> {
        let _ = (data, ggml_type, rows, cols);
        Err(Error::Unavailable(format!("{}: K-quant matrices are not implemented", self.name())))
    }

    /// `y[t, r] = sum_c W[r, c] * x[t, c]`, `x: [n_tok, cols]`,
    /// `y: [n_tok, rows]`, any `n_tok >= 1`. No bias. `x` and `y` must not
    /// overlap.
    ///
    /// Accuracy contract: the weights are the dequantised f32 values of the
    /// reference (`w = d*sc*q - dmin*m`, resp. `d*sc*(q - 32)`). Below the
    /// backend's batch threshold the result is their f32 dot product with
    /// `x` up to summation order and the distribution of the multiplication
    /// over a sub-block (an error of a few 1e-6 of `sum |w x|`); at and above
    /// it the NVIDIA backend rounds both the weights and the activations to
    /// f16 for the tensor cores (see `nv`): an error of about 3e-4 of
    /// `sqrt(sum (w x)^2)` per output (rms).
    fn linear_kquant(&mut self, w: &KqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        let _ = (w, x, y, n_tok);
        Err(Error::Unavailable(format!("{}: K-quant matrices are not implemented", self.name())))
    }

    /// Token-embedding gather from a K-quant matrix whose *rows* are the
    /// vocabulary: `y[t, :] = dequant(table[ids[t], :])`, `y: [ids.len(),
    /// table.cols]`, bit-identical to the reference dequantiser. Scaling by
    /// `sqrt(n_embd)` is a separate [`Backend::scale`].
    fn embed_kquant(&mut self, table: &KqMat, ids: &[u32], y: View) -> Result<()> {
        let _ = (table, ids, y);
        Err(Error::Unavailable(format!("{}: K-quant matrices are not implemented", self.name())))
    }

    // ------------------------------------------------- glue ops (gemma4)

    /// `y[i] = gelu(gate[i]) * x[i]` with ggml's tanh approximation
    /// `gelu(g) = 0.5 g (1 + tanh(sqrt(2/pi) g (1 + 0.044715 g^2)))`
    /// (`ggml_cuda_op_gelu_single`; the GEGLU of `LLM_FFN_GELU` +
    /// `LLM_FFN_PAR`: `gate` is the `ffn_gate` projection, `x` the `ffn_up`
    /// one). In place OK.
    fn gelu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()> {
        let _ = (gate, x, y, n);
        Err(Error::Unavailable(format!("{}: gelu_mul is not implemented", self.name())))
    }

    /// `y[i] = x[i] * s` for `n` elements (embedding scale, per-layer output
    /// scale). In place OK.
    fn scale(&mut self, x: View, y: View, n: usize, s: f32) -> Result<()> {
        let _ = (x, y, n, s);
        Err(Error::Unavailable(format!("{}: scale is not implemented", self.name())))
    }

    /// [`Backend::attention`] where a query only sees the last `window` keys
    /// up to and including its own position (sliding-window attention):
    /// query `t` at absolute position `p = n_kv - n_tok + t` attends cache
    /// rows `max(0, p + 1 - window) ..= p`. `window == 0` means no limit.
    ///
    /// Defined as the per-query loop below: one plain `attention` call on a
    /// cache view that starts at the query's first visible row.
    fn attention_window(&mut self, a: &AttnArgs, window: usize) -> Result<()> {
        if window == 0 || a.n_kv <= window {
            return self.attention(a);
        }
        if a.n_kv < a.n_tok {
            return Err(Error::Shape("attention_window: n_kv < n_tok".into()));
        }
        let w = a.n_head * a.hd;
        let row = a.n_head_kv * a.hd * 2;
        for t in 0..a.n_tok {
            let p = a.n_kv - a.n_tok + t;
            let start = (p + 1).saturating_sub(window);
            self.attention(&AttnArgs {
                q: a.q.add_f32(t * w),
                out: a.out.add_f32(t * w),
                k_cache: View { buf: a.k_cache.buf, off: a.k_cache.off + start * row },
                v_cache: View { buf: a.v_cache.buf, off: a.v_cache.off + start * row },
                n_tok: 1,
                n_kv: p + 1 - start,
                ..*a
            })?;
        }
        Ok(())
    }

    /// Take a `Q6_K` matrix exactly as stored in the GGUF: `rows` rows of
    /// `cols/256` 210-byte blocks (see [`q6`]).
    fn load_q6k(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<Q6Mat> {
        let _ = (data, rows, cols);
        Err(Error::Unavailable(format!("{}: Q6_K matrices are not implemented", self.name())))
    }

    /// `y[t, r] = [add[t, r] +] sum_c W[r, c] * x[t, c]` for a [`Q6Mat`],
    /// exact f32 up to summation order. `outs` splits the rows like
    /// [`Backend::linear_ptq1_0_split`] (1..=3 segments); `add` needs a
    /// single segment and may be the output itself.
    fn linear_q6k(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        let _ = (w, x, outs, n_tok, add);
        Err(Error::Unavailable(format!("{}: Q6_K matrices are not implemented", self.name())))
    }

    /// [`Backend::attention`] for the one or two new queries of a decode
    /// pass (`a.n_tok <= 2`), with the guarantee that each query's output
    /// is **bit-identical** to a one-query `attention` call at its position
    /// (`n_tok = 1`, `n_kv` = its position + 1), so that a draft-and-verify
    /// pass equals two one-token passes.
    fn attention_pair(&mut self, a: &AttnArgs) -> Result<()> {
        if !(1..=2).contains(&a.n_tok) || a.n_kv < a.n_tok {
            return Err(Error::Shape("attention_pair: one or two query tokens".into()));
        }
        let w = a.n_head * a.hd;
        for t in 0..a.n_tok {
            self.attention(&AttnArgs { q: a.q.add_f32(t * w), out: a.out.add_f32(t * w), n_tok: 1, n_kv: a.n_kv + 1 - a.n_tok + t, ..*a })?;
        }
        Ok(())
    }

    /// A superset of the `k` best of the `n` f32 at `x`, as unordered
    /// `(index, value)` pairs, where "better" means a larger value and, on
    /// equal values, the lower index (NaN counts as -inf). Everything a
    /// top-k sampler needs of a row of logits without reading the whole row
    /// back. A synchronisation point.
    fn top_candidates(&mut self, x: View, n: usize, k: usize) -> Result<Vec<(u32, f32)>> {
        host::top_candidates(&self.download_f32(x, n)?, k)
    }

    /// Index of the largest of `n` f32 at `x` (the lowest index on ties).
    /// A synchronisation point.
    fn argmax(&mut self, x: View, n: usize) -> Result<u32> {
        let v = self.download_f32(x, n)?;
        let mut best = 0usize;
        for (i, f) in v.iter().enumerate() {
            if *f > v[best] {
                best = i;
            }
        }
        Ok(best as u32)
    }

    // ------------------------------------------- fused glue ops (gemma4)
    //
    // As the fused ops above: each is *defined* by its default body.

    /// The end of a residual branch, per `[dim]` row of `n_tok` rows:
    ///
    /// ```text
    /// t = rms_norm(t; post)                 (t is scratch afterwards)
    /// x = (x + t) * s                       (in place)
    /// h = rms_norm(x; w)                    if next = Some((w, h))
    /// ```
    ///
    /// i.e. the post-norm of a branch output, the residual add, gemma4's
    /// layer output scale (`s = 1.0`: none) and the norm in front of the
    /// next branch. `h` must not overlap `x` or `t`.
    #[allow(clippy::too_many_arguments)]
    fn norm_add_norm(&mut self, t: View, post: View, x: View, s: f32, next: Option<(View, View)>, n_tok: usize, dim: usize, eps: f32) -> Result<()> {
        self.norm(NormKind::Rms, t, dim, t, n_tok, dim, Some(post), eps)?;
        self.add(x, t, x, n_tok * dim)?;
        if s != 1.0 {
            self.scale(x, x, n_tok * dim, s)?;
        }
        if let Some((w, h)) = next {
            self.norm(NormKind::Rms, x, dim, h, n_tok, dim, Some(w), eps)?;
        }
        Ok(())
    }

    /// gemma4's attention input preparation, see [`AttnPrepArgs`]:
    ///
    /// ```text
    /// q     = rope(rms_norm_hd(q; q_norm))                  f32, in place
    /// v_dst = f16(rms_norm_hd(v_from_k ? k : v))            no weight, no rope
    /// k_dst = f16(rope(rms_norm_hd(k; k_norm)))
    /// ```
    fn attn_prep(&mut self, a: &AttnPrepArgs) -> Result<()> {
        let (n, hd) = (a.n_tok, a.hd);
        self.norm(NormKind::Rms, a.q, hd, a.q, n * a.n_head, hd, Some(a.q_norm), a.eps)?;
        if a.v_from_k {
            self.norm(NormKind::Rms, a.k, hd, a.v, n * a.n_head_kv, hd, None, a.eps)?;
        } else {
            self.norm(NormKind::Rms, a.v, hd, a.v, n * a.n_head_kv, hd, None, a.eps)?;
        }
        self.norm(NormKind::Rms, a.k, hd, a.k, n * a.n_head_kv, hd, Some(a.k_norm), a.eps)?;
        self.rope(a.q, a.cs, n, a.n_head, hd, a.n_rot)?;
        self.rope(a.k, a.cs, n, a.n_head_kv, hd, a.n_rot)?;
        self.store_f16(a.k, a.k_dst, n * a.n_head_kv * hd)?;
        self.store_f16(a.v, a.v_dst, n * a.n_head_kv * hd)
    }

    /// GEGLU of a row-stacked `gate ++ up` projection (one stacked matrix,
    /// one product): `y[t, i] = gelu(gu[t, i]) * gu[t, dim + i]` with
    /// `gu: [n_tok, 2*dim]`, `y: [n_tok, dim]`, gelu as [`Backend::gelu_mul`].
    /// `y` must not overlap `gu`.
    fn geglu_rows(&mut self, gu: View, y: View, n_tok: usize, dim: usize) -> Result<()> {
        for t in 0..n_tok {
            self.gelu_mul(gu.add_f32(t * 2 * dim), gu.add_f32(t * 2 * dim + dim), y.add_f32(t * dim), dim)?;
        }
        Ok(())
    }

    /// Round `n` f32 at `x` in place to 8 bits per consecutive block of
    /// `block` values (`n % block == 0`): with `amax = max |x|` over the
    /// block, `x = rint(x * (127 / amax)) * (amax / 127)` (ties to even;
    /// a block of zeros is left alone). This is the rounding the reference
    /// llama.cpp backends apply to the activations in front of every
    /// mat-mul (ggml-CPU `Q8_K`: block 256; CUDA `q8_1`: block 32); values
    /// below `amax / 254` become zero. A diagnostic / compatibility step,
    /// not part of the exact forward pass.
    fn round_q8(&mut self, x: View, n: usize, block: usize) -> Result<()> {
        if block == 0 || n % block != 0 {
            return Err(Error::Shape("round_q8: n must be a multiple of the block".into()));
        }
        let mut v = self.download_f32(x, n)?;
        for b in v.chunks_mut(block) {
            let amax = b.iter().fold(0f32, |m, f| m.max(f.abs()));
            if amax > 0.0 {
                let (id, d) = (127.0 / amax, amax / 127.0);
                b.iter_mut().for_each(|f| *f = (*f * id).round_ties_even() * d);
            }
        }
        self.upload_f32(x, &v)
    }

    // ---- gemma4 decode: products with the activation rounding folded in

    /// [`Backend::linear_kquant`] of the rounded activations:
    /// `y = W * round_q8(x; block)` per token row, `x` itself unchanged
    /// (`cols % block == 0`). Defined as the sequence below (a copy,
    /// [`Backend::round_q8`], the product). A backend that folds the
    /// rounding into its product returns what its own `round_q8` followed
    /// by its own `linear_kquant` returns, bit for bit, or (the NVIDIA
    /// backend at one token with block 32) the product of the 8-bit
    /// integer activations with the integer weight codes,
    /// [`kq::matvec_q8_reference`] bit for bit: the same rounded
    /// activations `xi * dx`, without the f32 rounding of that product and
    /// of the 256 terms of a block (a few 1e-7 of `sum |w x|` from the
    /// sequence, inside `linear_kquant`'s own accuracy contract). Batches
    /// with block 32 on the NVIDIA backend (`n_tok >= kq_i8_min_tokens`)
    /// are the same thing on the integer tensor cores (`kq8_act` +
    /// `kq*_i8`): 8-bit activation codes times weight codes, summed
    /// exactly per 32-column sub-block, the scales applied in f32. No
    /// weight and no activation is rounded beyond `round_q8`: the result
    /// is within `2e-5 * sum_c |w x|` of the exact product per output (a
    /// few 1e-7 of it observed), plus, for Q4_K / Q5_K,
    /// `2^-39 |dmin| m_j max_j |sum of the sub-block's x|` per sub-block
    /// of a block (the minimum term goes through one f16 mma per block; it
    /// only shows where a sub-block's activations are 2^16 times smaller
    /// than its neighbours', see `kernels/kq_i8.ptx`).
    fn linear_kquant_q8(&mut self, w: &KqMat, x: View, y: View, n_tok: usize, block: usize) -> Result<()> {
        let n = n_tok * w.cols;
        if block == 0 || w.cols % block != 0 {
            return Err(Error::Shape("linear_kquant_q8: the block must divide the matrix's columns".into()));
        }
        if n == 0 {
            return Ok(());
        }
        let tmp = self.alloc(n * 4)?;
        let r = self.copy(x, tmp.into(), n * 4).and_then(|_| self.round_q8(tmp.into(), n, block)).and_then(|_| self.linear_kquant(w, tmp.into(), y, n_tok));
        // the product may still be queued on an asynchronous backend
        let s = self.sync();
        self.free(tmp)?;
        r.and(s)
    }

    /// Several K-quant products of the same activations (gemma4's `attn_q`,
    /// `attn_k`, `attn_v`): for every `(W_i, y_i)`,
    /// `y_i = W_i * x` ([`Backend::linear_kquant`]), or
    /// `W_i * round_q8(x; block)` ([`Backend::linear_kquant_q8`]) with
    /// `q8 = Some(block)`. All matrices have `x`'s width. Defined as the
    /// loop below; a backend may run them as one launch.
    fn linear_kquant_multi(&mut self, mats: &[(&KqMat, View)], x: View, n_tok: usize, q8: Option<usize>) -> Result<()> {
        for (w, y) in mats {
            match q8 {
                Some(block) => self.linear_kquant_q8(w, x, *y, n_tok, block)?,
                None => self.linear_kquant(w, x, *y, n_tok)?,
            }
        }
        Ok(())
    }

    /// gemma4's gated feed-forward projection in one op: with `gu` the
    /// row-stacked `ffn_gate ++ ffn_up` matrix (`2 * dim` rows),
    ///
    /// ```text
    /// tmp = gu * x                      (or gu * round_q8(x; block))
    /// act[t, i] = gelu(tmp[t, i]) * tmp[t, dim + i]
    /// ```
    ///
    /// i.e. [`Backend::linear_kquant`] / [`Backend::linear_kquant_q8`] then
    /// [`Backend::geglu_rows`]. `tmp: [n_tok, 2 * dim]` is scratch (its
    /// contents afterwards are unspecified), `act: [n_tok, dim]`.
    fn ffn_geglu_kquant(&mut self, gu: &KqMat, x: View, tmp: View, act: View, n_tok: usize, q8: Option<usize>) -> Result<()> {
        if gu.rows % 2 != 0 {
            return Err(Error::Shape("ffn_geglu_kquant: the stacked matrix needs an even number of rows".into()));
        }
        match q8 {
            Some(block) => self.linear_kquant_q8(gu, x, tmp, n_tok, block)?,
            None => self.linear_kquant(gu, x, tmp, n_tok)?,
        }
        self.geglu_rows(tmp, act, n_tok, gu.rows / 2)
    }
}
