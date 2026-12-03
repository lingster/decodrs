//! The arithmetic of the NVIDIA int8-activation kernels (every [`QFmt`]), as a host
//! definition: every device kernel (one row, a few rows, a grouped prefill
//! tile) produces exactly these bits, so a row's result does not depend on
//! which kernel served it or what else was in the launch.
//!
//! 1. Activations are rounded per row and 32-column block to int8:
//!    `d = amax / 127`, `q = rni(x / d)` (`q = 0` when `amax == 0`); the
//!    class of the reference's `q8_1` activations.
//! 2. Per scale unit u ([`QFmt::unit`]: 32 columns, or 16 for NVFP4,
//!    Q3_K, Q6_K) the integer dot `I_u = sum code * q` is exact, and for
//!    the formats with mins so is `S_u = sum q`.
//! 3. Inside each 128-column group, from `+0`, in unit order:
//!    `acc = fma(float(I_u), w_scale_u * d_block, acc)`, then for the
//!    formats with mins `acc = fma(float(S_u), w_off_u * d_block, acc)`
//!    (`w_off_u = -(dmin * m)`, see [`super::decode_row`]).
//! 4. The groups' `acc` are added in group order from `+0`, and the total
//!    is multiplied by the matrix's (expert's) scale when it has one.
//!
//! The CPU backend instead computes the exact product of the dequantised
//! weights with the unrounded activations; the two differ by the
//! activation rounding, at most `sum_c |w_c| * d_c / 2` plus f32 rounding.

use super::{decode_row, sub, QFmt, GROUP};

/// The activation rounding's scale divisor: `d = amax / ACT_QMAX` per row
/// and 32 columns (the 32 is structural: one scale per Q8_0 block, two
/// NVFP4 sub-blocks). The kernels' copy is `ACT_QMAX_F32` in
/// `kernels/qmat.inc`; a unit test keeps the two equal.
pub const ACT_QMAX: f32 = 127.0;

/// int8 activations of `n` rows of `cols` (a multiple of 32).
pub struct QAct {
    pub cols: usize,
    /// `[n][cols]`
    pub q: Vec<i8>,
    /// `[n][cols / 32]`
    pub d: Vec<f32>,
}

/// Step 1 for `x: [n][cols]`.
pub fn quantize_act(x: &[f32], cols: usize) -> QAct {
    assert_eq!(cols % 32, 0);
    assert_eq!(x.len() % cols, 0);
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; x.len() / 32];
    for (b, xb) in x.chunks_exact(32).enumerate() {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let db = amax / ACT_QMAX;
        d[b] = db;
        if amax > 0.0 {
            for (i, v) in xb.iter().enumerate() {
                q[b * 32 + i] = (v / db).round_ties_even() as i8;
            }
        }
    }
    QAct { cols, q, d }
}

/// Steps 2-4 for one on-disk weight row and activation row `t`, without
/// the matrix scale.
pub fn dot_row(fmt: QFmt, row: &[u8], act: &QAct, t: usize) -> f32 {
    let cols = act.cols;
    let s = sub(fmt);
    let mut codes = vec![0i8; cols];
    let mut scales = vec![0f32; cols / s];
    let mut offs = vec![0f32; cols / s];
    decode_row(fmt, row, &mut codes, &mut scales, &mut offs);
    let q = &act.q[t * cols..(t + 1) * cols];
    let d = &act.d[t * cols / 32..(t + 1) * cols / 32];
    let mut tot = 0f32;
    for g in 0..cols / GROUP {
        let mut acc = 0f32;
        for u in g * GROUP / s..(g + 1) * GROUP / s {
            let i: i32 = (u * s..(u + 1) * s).map(|c| codes[c] as i32 * q[c] as i32).sum();
            let p = scales[u] * d[u * s / 32];
            acc = (i as f32).mul_add(p, acc);
            if fmt.has_min() {
                let sq: i32 = (u * s..(u + 1) * s).map(|c| q[c] as i32).sum();
                acc = (sq as f32).mul_add(offs[u] * d[u * s / 32], acc);
            }
        }
        tot += acc;
    }
    tot
}

/// The device result for a list of (activation row, matrix) pairs:
/// `y[j][r] = scale[m_j] * W[m_j][r] . x[t_j]`, `[pairs][rows]`.
/// `w` is the on-disk stack, `x: [n][cols]`.
pub fn reference(fmt: QFmt, w: &[u8], rows: usize, cols: usize, scale: Option<&[f32]>, x: &[f32], pairs: &[(usize, usize)]) -> Vec<f32> {
    let act = quantize_act(x, cols);
    let rb = fmt.row_bytes(cols);
    let mut y = vec![0f32; pairs.len() * rows];
    for (j, &(t, m)) in pairs.iter().enumerate() {
        for r in 0..rows {
            let row = &w[(m * rows + r) * rb..][..rb];
            let v = dot_row(fmt, row, &act, t);
            y[j * rows + r] = match scale {
                Some(s) => v * s[m],
                None => v,
            };
        }
    }
    y
}

/// The largest difference the activation rounding can make between the
/// device result and the exact product, for one weight row and activation
/// row `t` (without the matrix scale): `sum_c |w_c| * d_c / 2`, plus a
/// margin for the f32 accumulation.
pub fn rounding_bound(fmt: QFmt, row: &[u8], x: &[f32], act: &QAct, t: usize) -> f32 {
    let cols = act.cols;
    let mut w = vec![0f32; cols];
    super::dequantize_row(fmt, row, &mut w);
    let xr = &x[t * cols..(t + 1) * cols];
    let mut b = 0f64;
    let mut mag = 0f64;
    for c in 0..cols {
        b += w[c].abs() as f64 * act.d[t * cols / 32 + c / 32] as f64 * 0.5;
        mag += (w[c] as f64 * xr[c] as f64).abs();
    }
    (b * 1.001 + mag * 2e-5 + 1e-30) as f32
}
