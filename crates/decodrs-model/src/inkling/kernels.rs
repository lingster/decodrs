//! Small element-wise and per-group f32 operations of the Inkling-2 pass,
//! each written the way the ggml op it mirrors computes it.

use crate::ops::sigmoid;

/// RMS norm without a weight over consecutive groups of `n`:
/// `x / sqrt(mean(x^2) + eps)` (sum of squares in f64, like ggml).
pub fn rms_norm_plain(x: &[f32], n: usize, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    rms_norm_plain_inplace(&mut y, n, eps);
    y
}

pub fn rms_norm_plain_inplace(x: &mut [f32], n: usize, eps: f32) {
    assert_eq!(x.len() % n, 0);
    for xs in x.chunks_exact_mut(n) {
        let sum: f64 = xs.iter().map(|&v| (v * v) as f64).sum();
        let scale = 1.0 / ((sum / n as f64) as f32 + eps).sqrt();
        xs.iter_mut().for_each(|v| *v *= scale);
    }
}

/// Upstream's `clip`: per group of `n`, optionally multiply by a per-channel
/// `scale` (`scale.len()` = a multiple of `n`, repeated over the rows), then
/// shrink to an L2 norm of at most `thr`:
/// `y = x / max(||x||, thr) * thr` (`ggml_l2_norm(x, thr)` then `ggml_scale(thr)`).
pub fn clip_inplace(x: &mut [f32], n: usize, scale: Option<&[f32]>, thr: f32) {
    if let Some(s) = scale {
        assert_eq!(s.len() % n, 0);
        for xs in x.chunks_exact_mut(s.len()) {
            xs.iter_mut().zip(s).for_each(|(v, &w)| *v *= w);
        }
    }
    for xs in x.chunks_exact_mut(n) {
        let sum: f64 = xs.iter().map(|&v| (v * v) as f64).sum();
        let l2 = 1.0 / (sum as f32).sqrt().max(thr);
        xs.iter_mut().for_each(|v| *v = *v * l2 * thr);
    }
}

/// `beta * tanh(x / beta)`.
#[inline]
pub fn softcap(x: f32, beta: f32) -> f32 {
    (x * (1.0 / beta)).tanh() * beta
}

/// The MoE activation `situ(g, u) = beta tanh(g / beta) sigmoid(g) * lb tanh(u / lb)`
/// (no `tanh` on `u` when `lb == 0`).
#[inline]
pub fn situ(g: f32, u: f32, beta: f32, lb: f32) -> f32 {
    let act = softcap(g, beta) * sigmoid(g);
    let up = if lb > 0.0 { softcap(u, lb) } else { u };
    act * up
}

/// Softmax of `x * scale` in place (max-subtracted; the sum in f64, like ggml).
pub fn softmax_scaled_inplace(x: &mut [f32], scale: f32) {
    let max = x.iter().map(|&v| v * scale).fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for v in x.iter_mut() {
        *v = (*v * scale - max).exp();
        sum += *v as f64;
    }
    let inv = (1.0 / sum) as f32;
    x.iter_mut().for_each(|v| *v *= inv);
}

/// `a[i] += b[i]`.
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    a.iter_mut().zip(b).for_each(|(x, &y)| *x += y);
}
