//! Causal short convolution with a residual (upstream `graph::convolve`).
//!
//! For channel `c` with taps `w[c][0..n_conv]` (tap `n_conv - 1` is the
//! current token) and inputs `x[t]` preceded by the `n_conv - 1` saved inputs:
//!
//! ```text
//! s[t][c]  = sum_k w[c][k] x[t - (n_conv - 1) + k][c]
//!          + sum_lag dyn[t][head(c)][lag] x[t - lag][c]      (dynamic taps, full-attention K/V only)
//! y[t][c]  = (x[t][c] + s[t][c]) / sqrt(n_conv + 1)           (static)
//!          = (x[t][c] + s[t][c]) / sqrt(2 n_conv + 1)         (with dynamic taps)
//! ```
//!
//! `head(c) = c / (channels / n_heads)`. The history holds raw (pre-conv)
//! inputs, `hist[c * (n_conv - 1) + i]`, oldest first: the layout of
//! llama.cpp's recurrent-state row.

/// Input-dependent taps: `[T][n_heads][n_conv]`, index `lag` (0 = current token).
pub struct Dynamic<'a> {
    pub taps: &'a [f32],
    pub n_heads: usize,
}

/// Convolve `x` (`[T][channels]`) with `w` (`[channels][n_conv]`), reading and
/// then advancing `hist` (`[channels][n_conv - 1]`).
pub fn convolve(x: &[f32], channels: usize, w: &[f32], n_conv: usize, dynamic: Option<Dynamic<'_>>, hist: &mut [f32]) -> Vec<f32> {
    let n_hist = n_conv - 1;
    assert_eq!(x.len() % channels, 0);
    assert_eq!(w.len(), channels * n_conv);
    assert_eq!(hist.len(), channels * n_hist);
    let n_tok = x.len() / channels;
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let mut y = vec![0.0f32; x.len()];
    let mut win = vec![0.0f32; n_hist + n_tok];
    for c in 0..channels {
        // window: saved inputs, then this call's inputs
        win[..n_hist].copy_from_slice(&hist[c * n_hist..(c + 1) * n_hist]);
        for t in 0..n_tok {
            win[n_hist + t] = x[t * channels + c];
        }
        let wc = &w[c * n_conv..(c + 1) * n_conv];
        for t in 0..n_tok {
            let mut s = 0.0f32;
            for k in 0..n_conv {
                s += win[t + k] * wc[k];
            }
            if let Some(d) = &dynamic {
                let head = c / (channels / d.n_heads);
                let taps = &d.taps[(t * d.n_heads + head) * n_conv..][..n_conv];
                for (lag, &tap) in taps.iter().enumerate() {
                    s += win[t + n_hist - lag] * tap;
                }
            }
            y[t * channels + c] = (x[t * channels + c] + s) * scale;
        }
        hist[c * n_hist..(c + 1) * n_hist].copy_from_slice(&win[n_tok..n_tok + n_hist]);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_taps_and_history() {
        // one channel, taps [1, 2, 3, 4] (4 = current), history [10, 20, 30]
        let w = [1.0, 2.0, 3.0, 4.0];
        let mut hist = [10.0, 20.0, 30.0];
        let y = convolve(&[1.0, 2.0], 1, &w, 4, None, &mut hist);
        let s = 5f32.sqrt();
        assert!((y[0] - (1.0 + (10.0 + 40.0 + 90.0 + 4.0)) / s).abs() < 1e-5);
        assert!((y[1] - (2.0 + (20.0 + 60.0 + 3.0 + 8.0)) / s).abs() < 1e-5);
        assert_eq!(hist, [30.0, 1.0, 2.0]);
    }

    #[test]
    fn chunked_equals_whole() {
        let w: Vec<f32> = (0..8).map(|i| 0.1 * i as f32 - 0.3).collect();
        let x: Vec<f32> = (0..10).map(|i| (i as f32 * 0.7).sin()).collect();
        let taps: Vec<f32> = (0..5 * 4).map(|i| (i as f32 * 0.3).cos()).collect();
        let mut h1 = vec![0.0; 6];
        let whole = convolve(&x, 2, &w, 4, Some(Dynamic { taps: &taps, n_heads: 1 }), &mut h1);
        let mut h2 = vec![0.0; 6];
        let a = convolve(&x[..4], 2, &w, 4, Some(Dynamic { taps: &taps[..8], n_heads: 1 }), &mut h2);
        let b = convolve(&x[4..], 2, &w, 4, Some(Dynamic { taps: &taps[8..], n_heads: 1 }), &mut h2);
        assert_eq!([a, b].concat(), whole);
        assert_eq!(h1, h2);
    }
}
