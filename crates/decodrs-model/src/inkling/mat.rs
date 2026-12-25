//! Weight matrices kept packed in the mmap and decoded one row at a time
//! (any type with a host dequantiser; shared by the `qwen4exp` reference).
//!
//! A matrix with GGUF dims `[n_in, n_out]` (or one expert of
//! `[n_in, n_out, n_expert]`) is `n_out` rows of `n_in`; `W(x)[r] = sum_i
//! W[r][i] x[i]`, times the matrix's scalar `scale` (1 except for NVFP4
//! experts, whose per-expert `.scale` tensor multiplies the output). Nothing
//! is dequantised up front: 128 NVFP4 experts per layer would not fit in RAM
//! as f32, and decoding a row is cheap next to the dot products it feeds.

use std::sync::Arc;

use decodrs_gguf::quant::{bf16_to_f32, dequantize_q8_0, f16_to_f32};
use decodrs_gguf::{ggml_type, nvfp4::dequantize_nvfp4, type_block, GgufFile, TensorInfo};
use rayon::prelude::*;

use crate::hparams::ModelError;
use crate::ops::{dot, quantize_q8_0, round_bf16, Q8_BLOCK};

/// Rows decoded per rayon task.
const ROWS_PER_TASK: usize = 16;

#[derive(Clone)]
pub struct Mat {
    gguf: Arc<GgufFile>,
    info: Arc<TensorInfo>,
    pub n_in: usize,
    pub n_out: usize,
    row_bytes: usize,
    /// First row of this matrix inside the tensor (expert `e` starts at `e * n_out`).
    row0: usize,
    pub scale: f32,
    /// Round the activations the way ggml's CPU backend does before this
    /// weight's dot products ([`super::Numerics::GgmlCpu`]).
    emulate: bool,
}

fn tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, ModelError> {
    g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))
}

impl Mat {
    /// A 2-D weight with GGUF dims `[n_in, n_out]`.
    pub fn load(g: &Arc<GgufFile>, name: &str, n_in: usize, n_out: usize) -> Result<Self, ModelError> {
        Self::load_dims(g, name, &[n_in, n_out], n_in, n_out)
    }

    /// The 3-D expert tensor `[n_in, n_out, n_expert]`, as expert 0; see [`Mat::expert`].
    pub fn load_experts(g: &Arc<GgufFile>, name: &str, n_in: usize, n_out: usize, n_expert: usize) -> Result<Self, ModelError> {
        Self::load_dims(g, name, &[n_in, n_out, n_expert], n_in, n_out)
    }

    fn load_dims(g: &Arc<GgufFile>, name: &str, dims: &[usize], n_in: usize, n_out: usize) -> Result<Self, ModelError> {
        let t = tensor(g, name)?;
        let mut got: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
        while got.len() > dims.len() && got.last() == Some(&1) {
            got.pop();
        }
        if got != dims {
            return Err(ModelError::Unsupported(format!("{name}: dims {:?}, expected {dims:?}", t.dims)));
        }
        // every type with a host dequantiser (decodrs_gguf::dequant)
        let Some((blk, blk_bytes)) = type_block(t.ggml_type).filter(|_| dequant_supported(t.ggml_type)) else {
            return Err(ModelError::Unsupported(format!("{name}: type {} not supported", t.ggml_type)));
        };
        if !(n_in as u64).is_multiple_of(blk) {
            return Err(ModelError::Unsupported(format!("{name}: row length {n_in} not a multiple of {blk}")));
        }
        Ok(Mat {
            gguf: g.clone(),
            info: Arc::new(t.clone()),
            n_in,
            n_out,
            row_bytes: n_in / blk as usize * blk_bytes as usize,
            row0: 0,
            scale: 1.0,
            emulate: false,
        })
    }

    /// With [`super::Numerics::GgmlCpu`] activation rounding when `on`.
    pub fn emulating(self, on: bool) -> Mat {
        Mat { emulate: on, ..self }
    }

    /// The activations as ggml's CPU backend feeds them to this weight's
    /// dot products: Q8_0 round trip (32-blocks, f16 scale) for Q8_0 and
    /// NVFP4 weights, bf16 for BF16 weights, unchanged otherwise.
    fn round_act<'x>(&self, x: &'x [f32]) -> std::borrow::Cow<'x, [f32]> {
        use ggml_type::*;
        if !self.emulate {
            return x.into();
        }
        match self.info.ggml_type {
            Q8_0 | NVFP4 => {
                let q = quantize_q8_0(x);
                let d = &q.d;
                q.q.iter().enumerate().map(|(i, &v)| v as f32 * d[i / Q8_BLOCK]).collect::<Vec<f32>>().into()
            }
            BF16 => round_bf16(x).into(),
            _ => x.into(),
        }
    }

    /// Expert `e` of a 3-D tensor, with its output scale.
    pub fn expert(&self, e: usize, scale: f32) -> Mat {
        Mat { row0: e * self.n_out, scale, ..self.clone() }
    }

    /// Rows `start .. start + n` of this matrix (a fused projection's part).
    pub fn rows(&self, start: usize, n: usize) -> Mat {
        assert!(start + n <= self.n_out, "{}: rows {start}+{n} of {}", self.name(), self.n_out);
        Mat { row0: self.row0 + start, n_out: n, ..self.clone() }
    }

    /// Raw bytes of this matrix's rows (all of a 2-D tensor, or a [`Mat::rows`] part).
    pub fn rows_bytes(&self) -> &[u8] {
        let all = self.gguf.tensor_bytes(&self.info);
        &all[self.row0 * self.row_bytes..(self.row0 + self.n_out) * self.row_bytes]
    }

    pub fn ggml_type(&self) -> u32 {
        self.info.ggml_type
    }

    /// Raw bytes of the whole tensor (every expert of a 3-D one), as on disk.
    /// The GGUF tensor's name.
    pub fn name(&self) -> &str {
        &self.info.name
    }

    /// Page-cache hint for the whole tensor ([`GgufFile::advise`]).
    pub fn advise(&self, random: bool) {
        self.gguf.advise(&self.info, random);
    }

    /// Read the whole tensor into the page cache ([`GgufFile::prefetch`]);
    /// blocks until done, returns the bytes read.
    pub fn prefetch(&self) -> usize {
        self.gguf.prefetch(&self.info)
    }

    pub fn tensor_bytes(&self) -> &[u8] {
        self.gguf.tensor_bytes(&self.info)
    }

    /// Verify `slice` (borrowed from this matrix's shard mmap) against `<shard>.sums` when
    /// `DECODRS_VERIFY_HOST=1` is enabled and a sidecar is present.
    #[inline]
    pub fn verify_host_bytes(&self, slice: &[u8]) -> Result<(), String> {
        self.gguf.verify_slice(slice, &self.info.name)
    }

    /// Raw bytes of row `r`.
    pub fn row_bytes_of(&self, r: usize) -> &[u8] {
        let all = self.gguf.tensor_bytes(&self.info);
        let start = (self.row0 + r) * self.row_bytes;
        let slice = &all[start..start + self.row_bytes];
        if self.gguf.has_sidecar() {
            if let Err(e) = self.gguf.verify_slice(slice, &self.info.name) {
                panic!("{e}");
            }
        }
        slice
    }

    /// Decode row `r` to f32 (without `scale`).
    pub fn decode_row(&self, r: usize, out: &mut [f32]) {
        decode(self.info.ggml_type, self.row_bytes_of(r), out);
    }

    /// The whole matrix as f32, `[n_out][n_in]` (without `scale`). For small tensors.
    pub fn to_f32(&self) -> Vec<f32> {
        let mut w = vec![0.0f32; self.n_in * self.n_out];
        for (r, row) in w.chunks_exact_mut(self.n_in).enumerate() {
            self.decode_row(r, row);
        }
        w
    }

    /// `y[t] = scale * W x[t]` for `n_tok` inputs `x` (`[n_tok][n_in]`), result `[n_tok][n_out]`.
    pub fn matmul(&self, x: &[f32], n_tok: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.n_in * n_tok);
        let x = &*self.round_act(x);
        let n_in = self.n_in;
        // [n_out][n_tok], then transposed
        let mut yt = vec![0.0f32; self.n_out * n_tok];
        yt.par_chunks_mut(ROWS_PER_TASK * n_tok).enumerate().for_each(|(task, out)| {
            // decode the task's rows once, then stream the inputs once for all of
            // them (each output is the same `dot` as row by row: bit-identical)
            let n_rows = out.len() / n_tok;
            let mut rows = vec![0.0f32; n_rows * n_in];
            for (i, row) in rows.chunks_exact_mut(n_in).enumerate() {
                self.decode_row(task * ROWS_PER_TASK + i, row);
            }
            for (t, xt) in x.chunks_exact(n_in).enumerate() {
                for (i, row) in rows.chunks_exact(n_in).enumerate() {
                    out[i * n_tok + t] = dot(row, xt) * self.scale;
                }
            }
        });
        if n_tok == 1 {
            return yt;
        }
        let mut y = vec![0.0f32; yt.len()];
        for (r, ys) in yt.chunks_exact(n_tok).enumerate() {
            for (t, &v) in ys.iter().enumerate() {
                y[t * self.n_out + r] = v;
            }
        }
        y
    }
}

/// Decode one row of a supported type.
pub fn decode(ty: u32, bytes: &[u8], out: &mut [f32]) {
    use ggml_type::*;
    match ty {
        F32 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        F16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        BF16 => {
            for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Q8_0 => dequantize_q8_0(bytes, out),
        NVFP4 => dequantize_nvfp4(bytes, out),
        other => assert!(decodrs_gguf::dequant::dequantize(other, bytes, out), "decode: unsupported type {other}"),
    }
}

/// A host dequantiser exists for `ty`.
fn dequant_supported(ty: u32) -> bool {
    let Some((blk, bytes)) = type_block(ty) else { return false };
    let mut out = vec![0f32; blk as usize];
    decodrs_gguf::dequant::dequantize(ty, &vec![0u8; bytes as usize], &mut out)
}

/// A small F32 tensor read whole, with an element-count check.
pub fn load_vec(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
    let t = tensor(g, name)?;
    if t.n_elements() as usize != len {
        return Err(ModelError::Unsupported(format!("{name}: {} elements, expected {len}", t.n_elements())));
    }
    Ok(g.dequantize_f32(t)?)
}

/// Like [`load_vec`], for a tensor that may be absent.
pub fn load_vec_opt(g: &GgufFile, name: &str, len: usize) -> Result<Option<Vec<f32>>, ModelError> {
    match g.tensor(name) {
        None => Ok(None),
        Some(_) => load_vec(g, name, len).map(Some),
    }
}
