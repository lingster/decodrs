//! Scalar formulas of the Inkling-2 ops, written the way the CPU reference
//! (`decodrs_model::inkling::kernels`) and ggml compute them.

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `beta * tanh(x / beta)`.
pub fn softcap(x: f32, beta: f32) -> f32 {
    (x * (1.0 / beta)).tanh() * beta
}

/// `x / sqrt(mean(x^2) + eps) [* w]` in place (sum of squares in f64).
pub fn rms_inplace(x: &mut [f32], eps: f32, w: Option<&[f32]>) {
    let sum: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let scale = 1.0 / ((sum / x.len() as f64) as f32 + eps).sqrt();
    match w {
        Some(w) => x.iter_mut().zip(w).for_each(|(v, &w)| *v = *v * scale * w),
        None => x.iter_mut().for_each(|v| *v *= scale),
    }
}

/// `x / max(|x|_2, thr) * thr` in place, after `x *= scale` if given.
pub fn clip_inplace(x: &mut [f32], scale: Option<&[f32]>, thr: f32) {
    if let Some(s) = scale {
        x.iter_mut().zip(s).for_each(|(v, &w)| *v *= w);
    }
    let sum: f64 = x.iter().map(|&v| (v * v) as f64).sum();
    let inv = 1.0 / (sum as f32).sqrt().max(thr);
    x.iter_mut().for_each(|v| *v = *v * inv * thr);
}

/// `1 + alpha * ln(max(1, (pos + 1) / floor))`.
pub fn tau(pos: usize, floor: usize, alpha: f32) -> f32 {
    let x = ((pos as f32 + 1.0) * (1.0 / floor as f32)).max(1.0);
    alpha * x.ln() + 1.0
}

/// Dot product accumulated in f64.
pub fn dot64(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32
}

/// `W x` for `W: [rows][cols]`, f64 accumulation.
pub fn matvec(w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
    let cols = x.len();
    (0..rows).map(|r| dot64(&w[r * cols..(r + 1) * cols], x)).collect()
}

/// Dynamic taps of a conv: `[n_tok][n_heads][n_conv]`, `head(c) = c / head_ch`.
pub struct Dyn<'a> {
    pub taps: &'a [f32],
    pub n_heads: usize,
    pub head_ch: usize,
}

/// Causal short conv of one sequence's `n_tok` consecutive rows
/// (`x: [n_tok][ch]`) with residual and scale, reading and advancing
/// `hist` (`[n_conv - 1][ch]`, oldest first). Returns `[n_tok][ch]`.
pub fn conv_rows(x: &[f32], ch: usize, taps: &[f32], n_conv: usize, dynamic: Option<Dyn<'_>>, hist: &mut [f32]) -> Vec<f32> {
    let nh = n_conv - 1;
    let n_tok = x.len() / ch;
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let mut y = vec![0.0f32; x.len()];
    let mut win = vec![0.0f32; nh + n_tok];
    for c in 0..ch {
        for i in 0..nh {
            win[i] = hist[i * ch + c];
        }
        for t in 0..n_tok {
            win[nh + t] = x[t * ch + c];
        }
        let wc = &taps[c * n_conv..(c + 1) * n_conv];
        for t in 0..n_tok {
            let mut s = 0.0f32;
            for (k, &w) in wc.iter().enumerate() {
                s += win[t + k] * w;
            }
            if let Some(d) = &dynamic {
                let dt = &d.taps[(t * d.n_heads + c / d.head_ch) * n_conv..][..n_conv];
                for (lag, &tap) in dt.iter().enumerate() {
                    s += win[t + nh - lag] * tap;
                }
            }
            y[t * ch + c] = (x[t * ch + c] + s) * scale;
        }
        for i in 0..nh {
            hist[i * ch + c] = win[n_tok + i];
        }
    }
    y
}
