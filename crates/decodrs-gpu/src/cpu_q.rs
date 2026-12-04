//! [`CpuBackend`] for `Q8_0` / `NVFP4` matrices: the weights are kept as on
//! disk and dequantised row by row; products are exact f32 weights times
//! unrounded f32 activations, accumulated in f64. This is the definition
//! of correct the device kernels are measured against (they round the
//! activations to int8: [`crate::qmat::arith`]).

use super::CpuBackend;
use crate::host::f32_bytes;
use crate::qmat::{dequantize_row, QFmt};
use crate::{Backend, Error, QMat, Result, View};

impl CpuBackend {
    pub(crate) fn load_qmat_impl(&mut self, fmt: QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat> {
        check_load(fmt, data, rows, cols, n_mat, scale)?;
        let buf = self.alloc(data.len())?;
        self.upload(buf.into(), data)?;
        let scale = match scale {
            Some(s) => {
                let b = self.alloc(s.len() * 4)?;
                self.upload(b.into(), f32_bytes(s))?;
                Some(b)
            }
            None => None,
        };
        Ok(QMat { fmt, buf, rows, cols, n_mat, scale })
    }

    /// `y[j] = scale[m_j] * W[m_j] x[t_j]` for (activation row, matrix) pairs.
    fn q_pairs(&mut self, w: &QMat, x: &[f32], pairs: &[(usize, usize)], y: View) -> Result<()> {
        let rb = w.fmt.row_bytes(w.cols);
        let scales = match w.scale {
            Some(b) => Some(self.rd(b.into(), w.n_mat)?),
            None => None,
        };
        let wb = self.buf(w.buf)?;
        let mut out = vec![0f32; pairs.len() * w.rows];
        let mut wrow = vec![0f32; w.cols];
        for (j, &(t, m)) in pairs.iter().enumerate() {
            if m >= w.n_mat {
                return Err(Error::Shape(format!("expert id {} of {}", m, w.n_mat)));
            }
            let xr = &x[t * w.cols..(t + 1) * w.cols];
            for r in 0..w.rows {
                dequantize_row(w.fmt, &wb[(m * w.rows + r) * rb..][..rb], &mut wrow);
                let acc: f64 = wrow.iter().zip(xr).map(|(a, b)| *a as f64 * *b as f64).sum();
                let s = scales.as_ref().map_or(1.0, |s| s[m] as f64);
                out[j * w.rows + r] = (acc * s) as f32;
            }
        }
        self.wr(y, &out)
    }

    pub(crate) fn linear_q_impl(&mut self, w: &QMat, x: View, y: View, n_rows: usize) -> Result<()> {
        if w.n_mat != 1 {
            return Err(Error::Shape("linear_q: an expert stack needs linear_q_experts".into()));
        }
        let xs = self.rd(x, n_rows * w.cols)?;
        let pairs: Vec<(usize, usize)> = (0..n_rows).map(|t| (t, 0)).collect();
        self.q_pairs(w, &xs, &pairs, y)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_q_experts_impl(&mut self, w: &QMat, x: View, x_per_slot: bool, ids: View, k: usize, y: View, n_rows: usize) -> Result<()> {
        let n_x = if x_per_slot { n_rows * k } else { n_rows };
        let xs = self.rd(x, n_x * w.cols)?;
        let idb = self.bytes(ids, n_rows * k * 4)?;
        let pairs: Vec<(usize, usize)> = idb
            .chunks_exact(4)
            .enumerate()
            .map(|(p, c)| (if x_per_slot { p } else { p / k }, u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize))
            .collect();
        self.q_pairs(w, &xs, &pairs, y)
    }

    pub(crate) fn embed_q_impl(&mut self, w: &QMat, ids: &[u32], y: View) -> Result<()> {
        if w.n_mat != 1 {
            return Err(Error::Shape("embed_q: a single table".into()));
        }
        let rb = w.fmt.row_bytes(w.cols);
        let s = match w.scale {
            Some(b) => self.rd(b.into(), 1)?[0],
            None => 1.0,
        };
        let mut out = vec![0f32; ids.len() * w.cols];
        let wb = self.buf(w.buf)?;
        for (t, &id) in ids.iter().enumerate() {
            if id as usize >= w.rows {
                return Err(Error::Shape(format!("embed_q: id {} of {} rows", id, w.rows)));
            }
            let o = &mut out[t * w.cols..(t + 1) * w.cols];
            dequantize_row(w.fmt, &wb[id as usize * rb..][..rb], o);
            if w.scale.is_some() {
                o.iter_mut().for_each(|v| *v *= s);
            }
        }
        self.wr(y, &out)
    }
}

/// Shape checks shared by the backends' `load_qmat`.
pub(crate) fn check_load(fmt: QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<()> {
    if cols % fmt.col_multiple() != 0 || rows == 0 || n_mat == 0 || data.len() != fmt.mat_bytes(rows, cols, n_mat) || scale.is_some_and(|s| s.len() != n_mat) {
        return Err(Error::Shape(format!("{:?} {} x {} x {}: {} bytes, {:?} scales", fmt, rows, cols, n_mat, data.len(), scale.map(|s| s.len()))));
    }
    Ok(())
}
