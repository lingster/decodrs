//! Numeric kernels of the CPU reference: packed-ternary mat-vec, the
//! Walsh–Hadamard transform, norms, activations and RoPE.
//!
//! Conventions: a batch of `n_tok` vectors of width `n` is a flat `[f32]` of
//! length `n_tok * n`, token-major (`x[t * n + i]`). This is the same memory
//! layout as a ggml tensor of shape `[n, n_tok]`.

use bonsai_gguf::quant::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, ptq1_0_decode_block, PTQ1_0_BLOCK,
    PTQ1_0_BLOCK_BYTES, TRITS,
};
use rayon::prelude::*;

/// Elements per Q8_0 activation block.
pub const Q8_BLOCK: usize = 32;

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ggml's softplus: `x > 20 ? x : ln(1 + e^x)`.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// RMS norm over consecutive groups of `weight.len()` elements:
/// `y = x / sqrt(mean(x^2) + eps) * weight`. The sum of squares is
/// accumulated in f64, like ggml.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = weight.len();
    assert_eq!(x.len() % n, 0);
    let mut y = vec![0.0f32; x.len()];
    for (xs, ys) in x.chunks_exact(n).zip(y.chunks_exact_mut(n)) {
        let sum: f64 = xs.iter().map(|&v| (v * v) as f64).sum();
        let mean = (sum / n as f64) as f32;
        let scale = 1.0 / (mean + eps).sqrt();
        for ((y, &x), &w) in ys.iter_mut().zip(xs).zip(weight) {
            *y = x * scale * w;
        }
    }
    y
}

/// L2-normalise consecutive groups of `n` elements in place:
/// `x /= max(||x||_2, eps)`.
pub fn l2_norm_inplace(x: &mut [f32], n: usize, eps: f32) {
    assert_eq!(x.len() % n, 0);
    for xs in x.chunks_exact_mut(n) {
        let sum: f64 = xs.iter().map(|&v| (v * v) as f64).sum();
        let scale = 1.0 / (sum as f32).sqrt().max(eps);
        for v in xs {
            *v *= scale;
        }
    }
}

/// In-place normalised Walsh–Hadamard transform of every consecutive
/// `block`-sized chunk (Sylvester / natural ordering):
/// `y[r] = block^-1/2 * sum_c (-1)^popcount(r & c) x[c]`.
///
/// The matrix is symmetric and orthogonal, so the transform is its own inverse.
pub fn hadamard_inplace(x: &mut [f32], block: usize) {
    assert!(block.is_power_of_two());
    assert_eq!(x.len() % block, 0);
    let norm = 1.0 / (block as f32).sqrt();
    for chunk in x.chunks_exact_mut(block) {
        let mut h = 1;
        while h < block {
            for pair in chunk.chunks_exact_mut(2 * h) {
                let (lo, hi) = pair.split_at_mut(h);
                for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                    let (u, v) = (*a, *b);
                    *a = u + v;
                    *b = u - v;
                }
            }
            h *= 2;
        }
        for v in chunk {
            *v *= norm;
        }
    }
}

/// `(cos, sin)` of the rotation applied to pair `i` (`i < n_rot / 2`) at
/// position `pos`: angle `pos * freq_base^(-2 i / n_rot)`.
///
/// Computed like ggml: `theta_scale = powf(freq_base, -2 / n_rot)` and the
/// angle obtained by repeated f32 multiplication.
pub fn rope_table(pos: usize, n_rot: usize, freq_base: f32) -> Vec<(f32, f32)> {
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut theta = pos as f32;
    (0..n_rot / 2)
        .map(|_| {
            let cs = (theta.cos(), theta.sin());
            theta *= theta_scale;
            cs
        })
        .collect()
}

/// Rotate one head vector in place. Pair `i` is `(x[i], x[i + n_rot/2])`
/// ("NeoX" pairing); elements at and beyond `n_rot` are left untouched.
pub fn rope_inplace(x: &mut [f32], table: &[(f32, f32)]) {
    let half = table.len();
    let (a, rest) = x.split_at_mut(half);
    for ((x0, x1), &(c, s)) in a.iter_mut().zip(rest.iter_mut()).zip(table) {
        let (u, v) = (*x0, *x1);
        *x0 = u * c - v * s;
        *x1 = u * s + v * c;
    }
}

/// Round every element to the nearest IEEE half and back.
pub fn round_f16_inplace(x: &mut [f32]) {
    for v in x {
        *v = f16_to_f32(f32_to_f16(*v));
    }
}

/// Round every element to the nearest bfloat16 and back.
pub fn round_bf16(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect()
}

/// `TRITS` as f32, so a decoded block can feed a float dot product directly.
static TRITS_F32: [[f32; 5]; 256] = {
    let mut t = [[0.0f32; 5]; 256];
    let mut b = 0;
    while b < 256 {
        let mut n = 0;
        while n < 5 {
            t[b][n] = TRITS[b][n] as f32;
            n += 1;
        }
        b += 1;
    }
    t
};

/// Decode a PTQ1_0 block to 128 floats in {-1, 0, +1}; returns the scale.
#[inline(always)]
fn decode_block_f32(block: &[u8], out: &mut [f32; PTQ1_0_BLOCK]) -> f32 {
    for m in 0..16 {
        let t = &TRITS_F32[block[m] as usize];
        for n in 0..5 {
            out[n * 16 + m] = t[n];
        }
    }
    for m in 0..8 {
        let t = &TRITS_F32[block[16 + m] as usize];
        for n in 0..5 {
            out[80 + n * 8 + m] = t[n];
        }
    }
    for h in 0..2 {
        let t = &TRITS_F32[block[24 + h] as usize];
        for n in 0..4 {
            out[120 + n * 2 + h] = t[n];
        }
    }
    f16_to_f32(u16::from_le_bytes([block[26], block[27]]))
}

/// Dot product of one decoded block with one 128-wide activation slice.
/// 16 independent accumulators (two AVX2 FMA chains); measured faster than 32.
#[inline(always)]
fn dot128(a: &[f32; PTQ1_0_BLOCK], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let b: &[f32; PTQ1_0_BLOCK] = b.try_into().unwrap();
    let mut acc = [0.0f32; LANES];
    for i in 0..PTQ1_0_BLOCK / LANES {
        for j in 0..LANES {
            acc[j] += a[i * LANES + j] * b[i * LANES + j];
        }
    }
    acc.iter().sum()
}

/// Output rows handled together by one task. Iterating blocks in the outer
/// loop and rows in the inner one keeps one 128-wide slice of every token's
/// activation hot in cache while `ROW_GROUP` weight rows are applied to it.
const ROW_GROUP: usize = 32;

/// A group of output rows against every token.
///
/// * `wrows`: the rows' packed bytes, `row_bytes` each.
/// * `y`: `[rows][n_tok]`, `y[r][t] = sum_blocks d * <trits, x_t[block]>`.
#[inline(always)]
fn ternary_rows_impl(wrows: &[u8], row_bytes: usize, x: &[f32], n_in: usize, y: &mut [f32]) {
    let n_tok = x.len() / n_in;
    let mut wf = [0.0f32; PTQ1_0_BLOCK];
    y.fill(0.0);
    for b in 0..n_in / PTQ1_0_BLOCK {
        let off = b * PTQ1_0_BLOCK;
        for (wrow, y) in wrows.chunks_exact(row_bytes).zip(y.chunks_exact_mut(n_tok)) {
            let blk = &wrow[b * PTQ1_0_BLOCK_BYTES..(b + 1) * PTQ1_0_BLOCK_BYTES];
            let d = decode_block_f32(blk, &mut wf);
            for (t, y) in y.iter_mut().enumerate() {
                let xs = &x[t * n_in + off..t * n_in + off + PTQ1_0_BLOCK];
                *y += d * dot128(&wf, xs);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ternary_rows_avx2(wrows: &[u8], row_bytes: usize, x: &[f32], n_in: usize, y: &mut [f32]) {
    ternary_rows_impl(wrows, row_bytes, x, n_in, y)
}

fn have_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `[n_out][n_tok]` -> `[n_tok][n_out]`.
fn transpose(yt: Vec<f32>, n_out: usize, n_tok: usize) -> Vec<f32> {
    if n_tok == 1 {
        return yt;
    }
    let mut y = vec![0.0f32; yt.len()];
    y.par_chunks_mut(n_out).enumerate().for_each(|(t, row)| {
        for (r, v) in row.iter_mut().enumerate() {
            *v = yt[r * n_tok + t];
        }
    });
    y
}

/// Exact-float mat-vec with a packed PTQ1_0 weight.
///
/// * `w`: raw tensor bytes, `n_out` rows of `n_in / 128` blocks.
/// * `x`: `[n_tok][n_in]`.
/// * returns `[n_tok][n_out]`, `y[t][r] = sum_i W[r][i] x[t][i]`.
pub fn ternary_matmul(w: &[u8], n_in: usize, n_out: usize, x: &[f32], n_tok: usize) -> Vec<f32> {
    assert_eq!(n_in % PTQ1_0_BLOCK, 0);
    let row_bytes = n_in / PTQ1_0_BLOCK * PTQ1_0_BLOCK_BYTES;
    assert_eq!(w.len(), row_bytes * n_out);
    assert_eq!(x.len(), n_in * n_tok);
    let avx2 = have_avx2();
    let mut yt = vec![0.0f32; n_out * n_tok];
    yt.par_chunks_mut(n_tok * ROW_GROUP)
        .zip(w.par_chunks(row_bytes * ROW_GROUP))
        .for_each(|(y, wrows)| {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2 and fma were detected at runtime.
                unsafe { ternary_rows_avx2(wrows, row_bytes, x, n_in, y) };
                return;
            }
            let _ = avx2;
            ternary_rows_impl(wrows, row_bytes, x, n_in, y)
        });
    transpose(yt, n_out, n_tok)
}

/// Activations quantised to ggml Q8_0: blocks of 32 `i8` with one scale each.
pub struct Q8Act {
    /// `[n_tok][n]`
    pub q: Vec<i8>,
    /// `[n_tok][n / 32]`, already rounded through f16 like the on-disk format.
    pub d: Vec<f32>,
}

/// ggml's x86 `quantize_row_q8_0`: per block of 32, `d = max|x| / 127`
/// (stored as f16), `q = round_ties_even(x * (127 / max|x|))`.
pub fn quantize_q8_0(x: &[f32]) -> Q8Act {
    assert_eq!(x.len() % Q8_BLOCK, 0);
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0.0f32; x.len() / Q8_BLOCK];
    for ((xs, qs), d) in x
        .chunks_exact(Q8_BLOCK)
        .zip(q.chunks_exact_mut(Q8_BLOCK))
        .zip(d.iter_mut())
    {
        let amax = xs.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        *d = f16_to_f32(f32_to_f16(amax / 127.0));
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        for (q, &x) in qs.iter_mut().zip(xs) {
            *q = (x * id).round_ties_even() as i8;
        }
    }
    Q8Act { q, d }
}

/// Mat-vec the way ggml's CPU backend computes it for PTQ1_0 weights
/// (`ggml_vec_dot_ptq1_0_q8_0`): integer trit x i8 dot per 32 elements, scaled
/// by the activation block scale, summed over the 4 sub-blocks, scaled by the
/// weight block scale, summed over blocks — all float steps in f32, in that order.
pub fn ternary_matmul_q8(
    w: &[u8],
    n_in: usize,
    n_out: usize,
    act: &Q8Act,
    n_tok: usize,
) -> Vec<f32> {
    assert_eq!(n_in % PTQ1_0_BLOCK, 0);
    let row_bytes = n_in / PTQ1_0_BLOCK * PTQ1_0_BLOCK_BYTES;
    assert_eq!(w.len(), row_bytes * n_out);
    assert_eq!(act.q.len(), n_in * n_tok);
    let nd = n_in / Q8_BLOCK;
    let mut yt = vec![0.0f32; n_out * n_tok];
    yt.par_chunks_mut(n_tok * ROW_GROUP)
        .zip(w.par_chunks(row_bytes * ROW_GROUP))
        .for_each(|(y, wrows)| {
            let mut wq = [0i8; PTQ1_0_BLOCK];
            y.fill(0.0);
            // per output element the blocks are still visited in ascending
            // order, so the f32 summation order matches ggml's vec_dot
            for b in 0..n_in / PTQ1_0_BLOCK {
                for (wrow, y) in wrows.chunks_exact(row_bytes).zip(y.chunks_exact_mut(n_tok)) {
                    let blk = &wrow[b * PTQ1_0_BLOCK_BYTES..(b + 1) * PTQ1_0_BLOCK_BYTES];
                    let d0 = ptq1_0_decode_block(blk, &mut wq);
                    for (t, y) in y.iter_mut().enumerate() {
                        let xq = &act.q[t * n_in + b * PTQ1_0_BLOCK..][..PTQ1_0_BLOCK];
                        let xd = &act.d[t * nd + b * 4..][..4];
                        let mut sumi = 0.0f32;
                        for k in 0..4 {
                            let s: i32 = wq[k * Q8_BLOCK..(k + 1) * Q8_BLOCK]
                                .iter()
                                .zip(&xq[k * Q8_BLOCK..(k + 1) * Q8_BLOCK])
                                .map(|(&a, &b)| a as i32 * b as i32)
                                .sum();
                            sumi += xd[k] * s as f32;
                        }
                        *y += d0 * sumi;
                    }
                }
            }
        });
    transpose(yt, n_out, n_tok)
}

/// Dense f32 mat-vec: `w` is `[n_out][n_in]`, `x` is `[n_tok][n_in]`,
/// result `[n_tok][n_out]`.
pub fn dense_matmul(w: &[f32], n_in: usize, n_out: usize, x: &[f32], n_tok: usize) -> Vec<f32> {
    assert_eq!(w.len(), n_in * n_out);
    assert_eq!(x.len(), n_in * n_tok);
    let mut y = vec![0.0f32; n_out * n_tok];
    y.par_chunks_mut(n_out)
        .zip(x.par_chunks_exact(n_in))
        .for_each(|(y, x)| {
            for (y, wrow) in y.iter_mut().zip(w.chunks_exact(n_in)) {
                *y = dot(wrow, x);
            }
        });
    y
}

/// f32 dot product with 8 independent accumulators (auto-vectorises).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let (ac, bc) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ac
        .remainder()
        .iter()
        .zip(bc.remainder())
        .map(|(&x, &y)| x * y)
        .sum();
    for (x, y) in ac.zip(bc) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// GELU, tanh approximation (ggml's `ggml_gelu` / the CUDA `op_gelu`):
/// `0.5 x (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x^2)))`, in f32.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const GELU_COEF_A: f32 = 0.044715;
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// Weight rows decoded to f32 together by one task of [`dequant_matmul`].
const DQ_ROWS: usize = 16;

/// Dot products of a 4-row x 4-token tile: `y[i][j] = <w[i], x[j]>`.
/// 16 accumulators of 8 lanes, which LLVM keeps in vector registers.
#[inline(always)]
fn tile4x4(w: [&[f32]; 4], x: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let mut acc = [[[0.0f32; 8]; 4]; 4];
    let n = w[0].len();
    let mut k = 0;
    while k + 8 <= n {
        let wv: [&[f32; 8]; 4] = std::array::from_fn(|i| w[i][k..k + 8].try_into().unwrap());
        let xv: [&[f32; 8]; 4] = std::array::from_fn(|j| x[j][k..k + 8].try_into().unwrap());
        for i in 0..4 {
            for j in 0..4 {
                for l in 0..8 {
                    acc[i][j][l] += wv[i][l] * xv[j][l];
                }
            }
        }
        k += 8;
    }
    let mut y = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let tail: f32 = (k..n).map(|q| w[i][q] * x[j][q]).sum();
            y[i][j] = acc[i][j].iter().sum::<f32>() + tail;
        }
    }
    y
}

/// `y[r][t] = <wf[r], x[t]>` for a block of decoded rows; `y` is `[rows][n_tok]`.
#[inline(always)]
fn rows_times_tokens_impl(wf: &[f32], n_in: usize, x: &[f32], n_tok: usize, y: &mut [f32]) {
    let n_rows = wf.len() / n_in;
    let row = |r: usize| &wf[r * n_in..(r + 1) * n_in];
    let tok = |t: usize| &x[t * n_in..(t + 1) * n_in];
    let mut t = 0;
    while t + 4 <= n_tok {
        let xs = [tok(t), tok(t + 1), tok(t + 2), tok(t + 3)];
        let mut r = 0;
        while r + 4 <= n_rows {
            let out = tile4x4([row(r), row(r + 1), row(r + 2), row(r + 3)], xs);
            for (i, o) in out.iter().enumerate() {
                y[(r + i) * n_tok + t..(r + i) * n_tok + t + 4].copy_from_slice(o);
            }
            r += 4;
        }
        for r in r..n_rows {
            for j in 0..4 {
                y[r * n_tok + t + j] = dot(row(r), xs[j]);
            }
        }
        t += 4;
    }
    for t in t..n_tok {
        for r in 0..n_rows {
            y[r * n_tok + t] = dot(row(r), tok(t));
        }
    }
}

/// AVX2/FMA version of [`tile4x4`]: the same sums, 16 `__m256` accumulators.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile4x4_avx2(w: [&[f32]; 4], x: [&[f32]; 4]) -> [[f32; 4]; 4] {
    use std::arch::x86_64::*;
    let n = w[0].len();
    let mut acc = [[_mm256_setzero_ps(); 4]; 4];
    let mut k = 0;
    while k + 8 <= n {
        // SAFETY: k + 8 <= n and every slice has length n.
        let wv: [__m256; 4] =
            std::array::from_fn(|i| unsafe { _mm256_loadu_ps(w[i].as_ptr().add(k)) });
        let xv: [__m256; 4] =
            std::array::from_fn(|j| unsafe { _mm256_loadu_ps(x[j].as_ptr().add(k)) });
        for i in 0..4 {
            for j in 0..4 {
                acc[i][j] = _mm256_fmadd_ps(wv[i], xv[j], acc[i][j]);
            }
        }
        k += 8;
    }
    let mut y = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc[i][j]);
            let tail: f32 = (k..n).map(|q| w[i][q] * x[j][q]).sum();
            y[i][j] = lanes.iter().sum::<f32>() + tail;
        }
    }
    y
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_times_tokens_avx2(wf: &[f32], n_in: usize, x: &[f32], n_tok: usize, y: &mut [f32]) {
    let n_rows = wf.len() / n_in;
    let row = |r: usize| &wf[r * n_in..(r + 1) * n_in];
    let tok = |t: usize| &x[t * n_in..(t + 1) * n_in];
    let mut t = 0;
    while t + 4 <= n_tok {
        let xs = [tok(t), tok(t + 1), tok(t + 2), tok(t + 3)];
        let mut r = 0;
        while r + 4 <= n_rows {
            // SAFETY: the caller checked avx2 and fma.
            let out = unsafe { tile4x4_avx2([row(r), row(r + 1), row(r + 2), row(r + 3)], xs) };
            for (i, o) in out.iter().enumerate() {
                y[(r + i) * n_tok + t..(r + i) * n_tok + t + 4].copy_from_slice(o);
            }
            r += 4;
        }
        for r in r..n_rows {
            for j in 0..4 {
                y[r * n_tok + t + j] = dot(row(r), xs[j]);
            }
        }
        t += 4;
    }
    for t in t..n_tok {
        for r in 0..n_rows {
            y[r * n_tok + t] = dot(row(r), tok(t));
        }
    }
}

/// Mat-mul with a weight kept in its on-disk (quantised) format: every task
/// decodes up to 16 rows to f32 with `decode` and multiplies them with every
/// token, so each row is decoded once per call and no f32 copy of the whole
/// matrix is ever made.
///
/// * `w`: raw tensor bytes, `n_out` rows of `row_bytes` each.
/// * `decode(bytes, out)`: decodes whole rows (`bytes.len() / row_bytes`
///   rows into `out`, `n_in` floats each), e.g. `quant::dequantize_q4_k`.
/// * `x`: `[n_tok][n_in]`; returns `[n_tok][n_out]`.
pub fn dequant_matmul(
    w: &[u8],
    row_bytes: usize,
    n_in: usize,
    n_out: usize,
    x: &[f32],
    n_tok: usize,
    decode: &(dyn Fn(&[u8], &mut [f32]) + Sync),
) -> Vec<f32> {
    assert_eq!(w.len(), row_bytes * n_out);
    assert_eq!(x.len(), n_in * n_tok);
    let avx2 = have_avx2();
    let mut yt = vec![0.0f32; n_out * n_tok];
    yt.par_chunks_mut(n_tok * DQ_ROWS)
        .zip(w.par_chunks(row_bytes * DQ_ROWS))
        .for_each(|(y, wrows)| {
            let mut wf = vec![0.0f32; wrows.len() / row_bytes * n_in];
            decode(wrows, &mut wf);
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: avx2 and fma were detected at runtime.
                unsafe { rows_times_tokens_avx2(&wf, n_in, x, n_tok, y) };
                return;
            }
            let _ = avx2;
            rows_times_tokens_impl(&wf, n_in, x, n_tok, y)
        });
    transpose(yt, n_out, n_tok)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bonsai_gguf::quant::dequantize_ptq1_0;

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *state >> 8
    }

    fn rand_f32(state: &mut u32) -> f32 {
        (lcg(state) % 20001) as f32 / 10000.0 - 1.0
    }

    /// Random packed ternary matrix: every byte 0..=255 is a valid code except
    /// that only multiples reachable by ceil(q*256/243) round-trip; decoding is
    /// defined for all bytes, which is all the kernels need.
    fn rand_ternary(n_in: usize, n_out: usize, state: &mut u32) -> Vec<u8> {
        let n_blocks = n_in / 128 * n_out;
        let mut w = vec![0u8; n_blocks * 28];
        for blk in w.chunks_exact_mut(28) {
            for b in blk[..26].iter_mut() {
                *b = lcg(state) as u8;
            }
            let d = 0.01 + (lcg(state) % 100) as f32 / 1000.0;
            blk[26..].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        }
        w
    }

    #[test]
    fn hadamard_matches_definition_and_is_involution() {
        let n = 16;
        let mut st = 7u32;
        let x: Vec<f32> = (0..n).map(|_| rand_f32(&mut st)).collect();
        let mut y = x.clone();
        hadamard_inplace(&mut y, n);
        for (r, &got) in y.iter().enumerate() {
            let want: f32 = (0..n)
                .map(|c| {
                    if (r & c).count_ones() % 2 == 1 {
                        -x[c]
                    } else {
                        x[c]
                    }
                })
                .sum::<f32>()
                / (n as f32).sqrt();
            assert!((got - want).abs() < 1e-5, "row {r}: {got} vs {want}");
        }
        hadamard_inplace(&mut y, n);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn hadamard_is_blockwise() {
        let mut x = vec![0.0f32; 8];
        x[0] = 1.0;
        x[5] = 2.0;
        hadamard_inplace(&mut x, 4);
        assert_eq!(&x[..4], &[0.5, 0.5, 0.5, 0.5]);
        assert_eq!(&x[4..], &[1.0, -1.0, 1.0, -1.0]);
    }

    #[test]
    fn ternary_matmul_matches_dequantised_dense() {
        let (n_in, n_out, n_tok) = (256, 5, 3);
        let mut st = 99u32;
        let w = rand_ternary(n_in, n_out, &mut st);
        let x: Vec<f32> = (0..n_in * n_tok).map(|_| rand_f32(&mut st)).collect();
        let mut wd = vec![0.0f32; n_in * n_out];
        dequantize_ptq1_0(&w, &mut wd);
        let y = ternary_matmul(&w, n_in, n_out, &x, n_tok);
        for t in 0..n_tok {
            for r in 0..n_out {
                let want: f64 = (0..n_in)
                    .map(|i| wd[r * n_in + i] as f64 * x[t * n_in + i] as f64)
                    .sum();
                let got = y[t * n_out + r] as f64;
                assert!((got - want).abs() < 1e-4, "t={t} r={r}: {got} vs {want}");
            }
        }
        // the dense kernel agrees too
        let yd = dense_matmul(&wd, n_in, n_out, &x, n_tok);
        for (a, b) in y.iter().zip(&yd) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn q8_matmul_is_close_to_exact() {
        let (n_in, n_out, n_tok) = (384, 4, 2);
        let mut st = 5u32;
        let w = rand_ternary(n_in, n_out, &mut st);
        let x: Vec<f32> = (0..n_in * n_tok).map(|_| rand_f32(&mut st)).collect();
        let exact = ternary_matmul(&w, n_in, n_out, &x, n_tok);
        let act = quantize_q8_0(&x);
        // every quantised value reproduces x to within half a step, plus the
        // f16 rounding of the scale (relative 2^-11)
        for (i, &v) in x.iter().enumerate() {
            let back = act.q[i] as f32 * act.d[i / 32];
            assert!((back - v).abs() <= act.d[i / 32] * 0.5 + v.abs() / 1024.0 + 1e-6);
        }
        let q8 = ternary_matmul_q8(&w, n_in, n_out, &act, n_tok);
        for (a, b) in exact.iter().zip(&q8) {
            assert!((a - b).abs() < 0.02, "{a} vs {b}");
        }
    }

    #[test]
    fn q8_rounds_ties_to_even_and_handles_zero_blocks() {
        let mut x = vec![0.0f32; 64];
        x[0] = 127.0; // amax -> id = 1
        x[1] = 0.5; // tie -> 0
        x[2] = 1.5; // tie -> 2
        x[3] = -2.5; // tie -> -2
        let a = quantize_q8_0(&x);
        assert_eq!(&a.q[..4], &[127, 0, 2, -2]);
        assert_eq!(a.d[0], 1.0);
        assert_eq!(a.d[1], 0.0);
        assert!(a.q[32..].iter().all(|&q| q == 0));
    }

    #[test]
    fn dequant_matmul_matches_dense() {
        // f32 "rows" decoded by a trivial decoder; odd sizes exercise every tail
        for (n_in, n_out, n_tok) in [(24, 37, 1), (40, 5, 6), (16, 33, 9)] {
            let mut st = 17u32;
            let wd: Vec<f32> = (0..n_in * n_out).map(|_| rand_f32(&mut st)).collect();
            let x: Vec<f32> = (0..n_in * n_tok).map(|_| rand_f32(&mut st)).collect();
            let bytes: Vec<u8> = wd.iter().flat_map(|v| v.to_le_bytes()).collect();
            let decode = |b: &[u8], out: &mut [f32]| {
                for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            };
            let y = dequant_matmul(&bytes, n_in * 4, n_in, n_out, &x, n_tok, &decode);
            let want = dense_matmul(&wd, n_in, n_out, &x, n_tok);
            for (a, b) in y.iter().zip(&want) {
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn gelu_values() {
        assert_eq!(gelu_tanh(0.0), 0.0);
        // reference values of the tanh approximation
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-6);
        assert!((gelu_tanh(-2.0) + 0.045_402_3).abs() < 1e-6);
    }

    #[test]
    fn norms() {
        let x = [3.0f32, 4.0, 0.0, 0.0];
        let y = rms_norm(&x, &[1.0, 2.0], 0.0);
        // group 0: mean sq = 12.5
        let s = 1.0 / 12.5f32.sqrt();
        assert!((y[0] - 3.0 * s).abs() < 1e-6 && (y[1] - 8.0 * s).abs() < 1e-6);
        // an all-zero group stays finite only thanks to eps
        let y = rms_norm(&x, &[1.0, 2.0], 1e-6);
        assert_eq!(&y[2..], &[0.0, 0.0]);

        let mut v = [3.0f32, 4.0, 0.0, 0.0];
        l2_norm_inplace(&mut v, 2, 1e-6);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        assert_eq!(&v[2..], &[0.0, 0.0]);
    }

    #[test]
    fn activations() {
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(25.0), 25.0);
    }

    #[test]
    fn rope_rotates_leading_pairs_only() {
        let n_rot = 4;
        let table = rope_table(3, n_rot, 10000.0);
        assert_eq!(table.len(), 2);
        // pair 0 angle = 3, pair 1 angle = 3 * 10000^(-2/4) = 0.03
        assert!((table[0].0 - 3f32.cos()).abs() < 1e-6);
        assert!((table[1].1 - 0.03f32.sin()).abs() < 1e-6);
        let mut x = [1.0f32, 0.0, 0.0, 1.0, 7.0, 8.0];
        rope_inplace(&mut x, &table);
        // pair 0 = (x[0], x[2]) = (1, 0) -> (cos 3, sin 3)
        assert!((x[0] - 3f32.cos()).abs() < 1e-6 && (x[2] - 3f32.sin()).abs() < 1e-6);
        // pair 1 = (x[1], x[3]) = (0, 1) -> (-sin .03, cos .03)
        assert!((x[1] + 0.03f32.sin()).abs() < 1e-6 && (x[3] - 0.03f32.cos()).abs() < 1e-6);
        assert_eq!(&x[4..], &[7.0, 8.0]);
        // position 0 is the identity
        let mut y = [1.0f32, 2.0, 3.0, 4.0];
        rope_inplace(&mut y, &rope_table(0, 4, 10000.0));
        assert_eq!(y, [1.0, 2.0, 3.0, 4.0]);
    }
}
