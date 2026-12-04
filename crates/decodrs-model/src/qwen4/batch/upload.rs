//! Uploading one tensor: the pieces [`super::weights::DevWeights::upload`]
//! is made of. Every buffer goes through [`Qwen4Ops::q4_load_dense`] or
//! `load_qmat*`, so it lands on the part announced last.

use decodrs_gguf::ggml_type;
use decodrs_gpu::host::{bf16_to_f32, f32_bytes, f32_to_bf16};
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::{Buf, DType, QMat};

use super::super::weights::HcWeights;
use super::memory::dev;
use super::weights::{qfmt, Dense, DevHc, Glu, Proj};
use crate::inkling::mat::Mat;

pub struct Up<'a, B: Qwen4Ops> {
    pub be: &'a mut B,
    pub bytes: usize,
    pub verify: bool,
}

impl<B: Qwen4Ops> Up<'_, B> {
    pub fn raw(&mut self, data: &[u8]) -> Result<Buf, String> {
        self.bytes += data.len();
        self.be.q4_load_dense(data).map_err(dev)
    }

    pub fn vec(&mut self, v: &[f32]) -> Result<Buf, String> {
        self.raw(f32_bytes(v))
    }

    pub fn qmat(&mut self, m: &Mat, n_mat: usize) -> Result<QMat, String> {
        let fmt = qfmt(m.ggml_type(), m.name())?;
        // an expert stack is the whole tensor; a 2-D matrix may be a fused projection's rows
        let bytes = if n_mat > 1 { m.tensor_bytes() } else { m.rows_bytes() };
        self.bytes += bytes.len();
        self.be.set_upload_label(m.name());
        self.be.load_qmat(fmt, bytes, m.n_out, m.n_in, n_mat, None).map_err(|e| format!("{}: {}", m.name(), dev(e)))
    }

    /// A quantized matrix as a [`Proj::Q`], F32 / BF16 as a [`Proj::D`].
    pub fn proj(&mut self, m: &Mat) -> Result<Proj, String> {
        match m.ggml_type() {
            ggml_type::F32 | ggml_type::BF16 | ggml_type::F16 => Ok(Proj::D(self.dense(m)?)),
            _ => Ok(Proj::Q(self.qmat(m, 1)?)),
        }
    }

    /// F32 / BF16 as stored, anything else as F32.
    pub fn dense(&mut self, m: &Mat) -> Result<Dense, String> {
        let (buf, dtype) = match m.ggml_type() {
            ggml_type::F32 => (self.raw(m.rows_bytes())?, DType::F32),
            ggml_type::BF16 => (self.raw(m.rows_bytes())?, DType::BF16),
            _ => (self.vec(&m.to_f32())?, DType::F32),
        };
        Ok(Dense { buf, dtype, rows: m.n_out, cols: m.n_in })
    }

    /// A gate/up pair of `nff` rows each (`n_mat` experts).
    pub fn glu(&mut self, gate: &Mat, up: &Mat, nff: usize, n_mat: usize) -> Result<Glu, String> {
        if gate.ggml_type() != up.ggml_type() {
            return Ok(Glu::Split { gate: self.qmat(gate, n_mat)?, up: self.qmat(up, n_mat)? });
        }
        let fmt = qfmt(gate.ggml_type(), gate.name())?;
        self.bytes += gate.tensor_bytes().len() + up.tensor_bytes().len();
        self.be.set_upload_label(gate.name());
        let m = self.be.load_qmat_glu(fmt, gate.tensor_bytes(), up.tensor_bytes(), nff, gate.n_in, n_mat).map_err(|e| format!("{}: {}", gate.name(), dev(e)))?;
        Ok(Glu::Fused(m))
    }

    /// The router and the shared-expert gate in one dtype: BF16 when the
    /// router is BF16 and the gate (read as f32) is exactly BF16, else F32.
    pub fn router(&mut self, router: &Mat, shared: &[f32]) -> Result<(Buf, Buf, DType), String> {
        let exact = shared.iter().all(|&x| bf16_to_f32(f32_to_bf16(x)).to_bits() == x.to_bits());
        if router.ggml_type() == ggml_type::BF16 && exact {
            let sb: Vec<u8> = shared.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
            return Ok((self.raw(router.rows_bytes())?, self.raw(&sb)?, DType::BF16));
        }
        Ok((self.vec(&router.to_f32())?, self.vec(shared)?, DType::F32))
    }

    pub fn hc(&mut self, w: &HcWeights) -> Result<DevHc, String> {
        let mats: Vec<&Mat> = [&w.down, &w.up].into_iter().chain(w.inject.as_ref()).collect();
        let t = mats[0].ggml_type();
        let bf16 = t == ggml_type::BF16 && mats.iter().all(|m| m.ggml_type() == t);
        let put = |up: &mut Self, m: &Mat| if bf16 { up.raw(m.rows_bytes()) } else { up.vec(&m.to_f32()) };
        Ok(DevHc {
            norm: self.vec(&w.norm)?,
            down: put(self, &w.down)?,
            up: put(self, &w.up)?,
            inject: w.inject.as_ref().map(|m| put(self, m)).transpose()?,
            dtype: if bf16 { DType::BF16 } else { DType::F32 },
        })
    }
}
