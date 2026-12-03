//! Helpers of the Q8_0 / NVFP4 tests: run a product on any backend, the
//! host definition of the device bits, and the CPU-vs-device bound.
#![allow(dead_code)]

use decodrs_gpu::qmat::{arith, QFmt};
use decodrs_gpu::Backend;

/// One product to run: a stack of `n_mat` matrices `rows x cols` on disk,
/// activations `x`, and either no ids (`linear_q`) or `ids: [n_rows][k]`.
pub struct Case<'a> {
    pub fmt: QFmt,
    pub w: &'a [u8],
    pub rows: usize,
    pub cols: usize,
    pub n_mat: usize,
    pub scale: Option<&'a [f32]>,
    pub x: &'a [f32],
    pub n_rows: usize,
    /// `None`: `linear_q`; `Some((ids, k, x_per_slot))`: `linear_q_experts`
    pub experts: Option<(&'a [u32], usize, bool)>,
}

impl Case<'_> {
    /// (activation row, matrix) of every output row-vector, in output order.
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        match self.experts {
            None => (0..self.n_rows).map(|t| (t, 0)).collect(),
            Some((ids, k, per_slot)) => ids.iter().enumerate().map(|(p, &e)| (if per_slot { p } else { p / k }, e as usize)).collect(),
        }
    }

    /// Run on a backend; `[pairs][rows]`.
    pub fn run(&self, be: &mut dyn Backend) -> Vec<f32> {
        let m = be.load_qmat(self.fmt, self.w, self.rows, self.cols, self.n_mat, self.scale).unwrap();
        let bx = be.alloc_f32(self.x).unwrap();
        let n_out = self.pairs().len() * self.rows;
        let by = be.alloc(n_out * 4).unwrap();
        let mut extra = None;
        match self.experts {
            None => be.linear_q(&m, bx.into(), by.into(), self.n_rows).unwrap(),
            Some((ids, k, per_slot)) => {
                let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
                let bi = be.alloc(bytes.len()).unwrap();
                be.upload(bi.into(), &bytes).unwrap();
                be.linear_q_experts(&m, bx.into(), per_slot, bi.into(), k, by.into(), self.n_rows).unwrap();
                extra = Some(bi);
            }
        }
        let y = be.download_f32(by.into(), n_out).unwrap();
        for b in [Some(m.buf), m.scale, Some(bx), Some(by), extra].into_iter().flatten() {
            be.free(b).unwrap();
        }
        y
    }

    /// The device bits, from the host definition.
    pub fn reference(&self) -> Vec<f32> {
        arith::reference(self.fmt, self.w, self.rows, self.cols, self.scale, self.x, &self.pairs())
    }

    /// `got == reference()` bit for bit. Debug builds check a stride of the
    /// matrix rows (every 37th, the first and the last) when the product is
    /// large; release builds check every output.
    pub fn check_bits(&self, what: &str, got: &[f32]) {
        let n_pairs = self.pairs().len();
        if !cfg!(debug_assertions) || n_pairs * self.rows * self.cols < 4_000_000 {
            return same_bits(what, got, &self.reference());
        }
        let mut sel: Vec<usize> = (0..self.rows).step_by(37).collect();
        sel.push(self.rows - 1);
        let rb = self.fmt.row_bytes(self.cols);
        let mut sub = Vec::new();
        for m in 0..self.n_mat {
            for &r in &sel {
                sub.extend_from_slice(&self.w[(m * self.rows + r) * rb..][..rb]);
            }
        }
        let want = arith::reference(self.fmt, &sub, sel.len(), self.cols, self.scale, self.x, &self.pairs());
        let got_sel: Vec<f32> = (0..n_pairs).flat_map(|j| sel.iter().map(move |&r| (j, r))).map(|(j, r)| got[j * self.rows + r]).collect();
        same_bits(&format!("{what} (sampled rows)"), &got_sel, &want);
    }

    /// Per output: how far the device may be from the exact (CPU) product.
    pub fn bounds(&self) -> Vec<f32> {
        let act = arith::quantize_act(self.x, self.cols);
        let rb = self.fmt.row_bytes(self.cols);
        let mut out = Vec::new();
        for (t, m) in self.pairs() {
            let s = self.scale.map_or(1.0, |s| s[m].abs());
            for r in 0..self.rows {
                let row = &self.w[(m * self.rows + r) * rb..][..rb];
                out.push(arith::rounding_bound(self.fmt, row, self.x, &act, t) * s * 1.0001 + 1e-30);
            }
        }
        out
    }
}

/// Bit-for-bit equality, with the first difference in the message.
pub fn same_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()) {
        panic!("{what}: element {i} of {}: got {} want {}", got.len(), got[i], want[i]);
    }
}

/// |got - want| <= bound, elementwise.
pub fn within(what: &str, got: &[f32], want: &[f32], bound: &[f32]) {
    for i in 0..got.len() {
        let d = (got[i] - want[i]).abs();
        assert!(d <= bound[i], "{what}: element {i}: got {} want {} (|d| {:.3e} > bound {:.3e})", got[i], want[i], d, bound[i]);
    }
}
