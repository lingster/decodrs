//! Uploading one tensor: the pieces [`super::weights::DevWeights::upload`]
//! is made of. Every buffer goes through [`Qwen4Ops::q4_load_dense`] or
//! `load_qmat*`, so it lands on the part announced last.

use decodrs_gguf::ggml_type;
use decodrs_gpu::host::{bf16_to_f32, f32_bytes, f32_to_bf16};
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::{Buf, DType, QMat};

use super::super::weights::HcWeights;
use super::memory::dev;
use super::weights::{qfmt, Dense, DevHc, Glu, HcProj, Proj};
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
        self.qmat_scaled(m, n_mat, None)
    }

    pub fn qmat_scaled(&mut self, m: &Mat, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat, String> {
        let fmt = qfmt(m.ggml_type(), m.name())?;
        // an expert stack is the whole tensor; a 2-D matrix may be a fused projection's rows
        let bytes = if n_mat > 1 { m.tensor_bytes() } else { m.rows_bytes() };
        m.verify_host_bytes(bytes)?;
        self.bytes += bytes.len() + scale.map_or(0, |s| s.len() * 4);
        self.be.set_upload_label(m.name());
        self.be.load_qmat(fmt, bytes, m.n_out, m.n_in, n_mat, scale).map_err(|e| format!("{}: {}", m.name(), dev(e)))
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
            ggml_type::F32 => {
                let b = m.rows_bytes();
                m.verify_host_bytes(b)?;
                (self.raw(b)?, DType::F32)
            }
            ggml_type::BF16 => {
                let b = m.rows_bytes();
                m.verify_host_bytes(b)?;
                (self.raw(b)?, DType::BF16)
            }
            _ => (self.vec(&m.to_f32())?, DType::F32),
        };
        Ok(Dense { buf, dtype, rows: m.n_out, cols: m.n_in })
    }

    /// A gate/up pair of `nff` rows each (`n_mat` experts), with optional per-expert scales.
    pub fn glu(&mut self, gate: &Mat, up: &Mat, nff: usize, n_mat: usize, gate_scale: Option<&[f32]>, up_scale: Option<&[f32]>) -> Result<Glu, String> {
        let same_scale = match (gate_scale, up_scale) {
            (None, None) => true,
            (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            _ => false,
        };
        if gate.ggml_type() != up.ggml_type() || !same_scale {
            return Ok(Glu::Split { gate: self.qmat_scaled(gate, n_mat, gate_scale)?, up: self.qmat_scaled(up, n_mat, up_scale)? });
        }
        let fmt = qfmt(gate.ggml_type(), gate.name())?;
        let gb = gate.tensor_bytes();
        let ub = up.tensor_bytes();
        gate.verify_host_bytes(gb)?;
        up.verify_host_bytes(ub)?;
        self.bytes += gb.len() + ub.len() + gate_scale.map_or(0, |s| s.len() * 4);
        self.be.set_upload_label(gate.name());
        let m = self
            .be
            .load_qmat_glu_scaled(fmt, gb, ub, nff, gate.n_in, n_mat, gate_scale)
            .map_err(|e| format!("{}: {}", gate.name(), dev(e)))?;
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
        let same = mats.iter().all(|m| m.ggml_type() == t);
        let norm = self.vec(&w.norm)?;
        let proj = if same && matches!(t, ggml_type::BF16 | ggml_type::F32) {
            let dtype = if t == ggml_type::BF16 { DType::BF16 } else { DType::F32 };
            HcProj::Dense { down: self.raw(w.down.rows_bytes())?, up: self.raw(w.up.rows_bytes())?, inject: w.inject.as_ref().map(|m| self.raw(m.rows_bytes())).transpose()?, dtype }
        } else if mats.iter().all(|m| qfmt(m.ggml_type(), m.name()).is_ok()) {
            HcProj::Quant { down: self.qmat(&w.down, 1)?, up: self.qmat(&w.up, 1)?, inject: w.inject.as_ref().map(|m| self.qmat(m, 1)).transpose()? }
        } else {
            // mixed dense types: everything as F32
            HcProj::Dense { down: self.vec(&w.down.to_f32())?, up: self.vec(&w.up.to_f32())?, inject: w.inject.as_ref().map(|m| self.vec(&m.to_f32())).transpose()?, dtype: DType::F32 }
        };
        Ok(DevHc { norm, proj })
    }
}
