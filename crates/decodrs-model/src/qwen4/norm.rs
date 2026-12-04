//! The normalisations of `qwen4exp` that the `qwen35` ops do not cover.

use crate::ops;

/// RMS norm over groups of `group` elements, scaled by `weight`, which may
/// span several groups and is applied cyclically: element `i` of a row of
/// `weight.len()` uses `weight[i]`. With `weight.len() == hc * n_embd` and
/// `group == n_embd` this is upstream's grouped norm of the hyper-connection
/// streams (`ggml_rms_norm` on `[n_embd, hc, T]` times a `[n_embd, hc]` gamma).
pub fn grouped_rms_norm(x: &[f32], weight: &[f32], group: usize, eps: f32) -> Vec<f32> {
    let w = weight.len();
    assert!(w % group == 0 && x.len() % w == 0, "grouped_rms_norm: {} / {w} / {group}", x.len());
    let mut y = vec![0.0f32; x.len()];
    for (xr, yr) in x.chunks_exact(w).zip(y.chunks_exact_mut(w)) {
        for ((xs, ys), ws) in xr.chunks_exact(group).zip(yr.chunks_exact_mut(group)).zip(weight.chunks_exact(group)) {
            ys.copy_from_slice(&ops::rms_norm(xs, ws, eps));
        }
    }
    y
}

/// L2 normalisation of every group of `n` as upstream's `build_gdn_l2_norm`
/// computes it (`rms_norm(x, eps/n) / sqrt(n)`): `x / sqrt(sum x^2 + eps)`.
pub fn l2_norm_inplace(x: &mut [f32], n: usize, eps: f32) {
    let ones = vec![1.0f32; n];
    for xs in x.chunks_exact_mut(n) {
        let y = ops::rms_norm(xs, &ones, eps / n as f32);
        let s = 1.0 / (n as f32).sqrt();
        xs.iter_mut().zip(&y).for_each(|(x, &y)| *x = y * s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_norm_uses_each_streams_gamma() {
        let x = [3.0, 4.0, 1.0, 1.0];
        let y = grouped_rms_norm(&x, &[1.0, 1.0, 2.0, 2.0], 2, 0.0);
        let r = (12.5f32).sqrt();
        assert!((y[0] - 3.0 / r).abs() < 1e-6 && (y[2] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn l2_norm_eps_inside_the_root() {
        let mut x = [3.0f32, 4.0];
        l2_norm_inplace(&mut x, 2, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
        let mut z = [0.0f32, 0.0];
        l2_norm_inplace(&mut z, 2, 1e-6);
        assert_eq!(z, [0.0, 0.0]);
    }
}
