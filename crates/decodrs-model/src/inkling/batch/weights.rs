//! The model's tensors on a backend: Q8_0 / NVFP4 matrices through
//! `load_qmat`, small dense matrices as stored (F32 / F16 / BF16), vectors
//! as f32. Read through the CPU reference's [`Weights`], which checks every
//! shape against upstream's.

use decodrs_gguf::ggml_type;
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{Backend, Buf, DType, QMat};

use super::super::mat::Mat;
use super::super::weights::{AttnNorm, LayerWeights, LoopWeights, Weights};
use super::memory::dev;

/// A small dense matrix kept in its file type.
#[derive(Clone, Copy, Debug)]
pub struct Dense {
    pub buf: Buf,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
}

pub struct DevCtrl {
    /// f32 `[rank][2 n_embd]`, `[n_embd][rank]`, `[n_embd][rank]`.
    pub down: Buf,
    pub gain: Buf,
    pub forget: Buf,
}

pub struct DevLoop {
    pub msg_query: Buf,
    pub ctrl: Vec<DevCtrl>,
}

pub struct DevLayer {
    pub swa: bool,
    /// One weight on sliding layers, q / k / v on full ones.
    pub attn_norm: Vec<Buf>,
    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wo: QMat,
    pub wgate: QMat,
    pub wrel: QMat,
    pub sink: Dense,
    pub k_dyn: Option<Dense>,
    pub v_dyn: Option<Dense>,
    pub q_clip: Buf,
    pub rel_clip: Buf,
    pub rel_bias: Buf,
    pub extent: usize,
    pub k_conv: Buf,
    pub v_conv: Buf,
    pub attn_post_conv: Buf,
    pub ffn_post_conv: Buf,
    /// `(queries, n_q)`; absent on layer 0.
    pub attn_res_query: Option<(Buf, usize)>,
    pub ffn_res_query: Buf,
    pub ffn_norm: Buf,
    /// f32 `[n_expert][n_embd]`.
    pub router: Buf,
    pub probs_b: Option<Buf>,
    pub gate_up: QMat,
    pub down: QMat,
}

pub struct DevWeights {
    pub tok_embd: QMat,
    pub tok_norm: Buf,
    pub output: QMat,
    pub output_norm: Buf,
    pub output_res_query: Buf,
    pub layers: Vec<DevLayer>,
    /// Indexed by `il - loop_start`.
    pub loops: Vec<DevLoop>,
    /// Bytes uploaded (as stored in the file).
    pub bytes: usize,
}

struct Up<'a, B: Backend> {
    be: &'a mut B,
    bytes: usize,
    /// what is being uploaded (`layer N`, `top`), for the mismatch log
    ctx: String,
    verify: bool,
}

impl<B: Backend> Up<'_, B> {
    fn put(&mut self, buf: Buf, bytes: &[u8], what: &str) -> Result<(), String> {
        if self.verify {
            self.be.upload_verified(buf.into(), bytes, what).map_err(dev)
        } else {
            self.be.upload(buf.into(), bytes).map_err(dev)
        }
    }

    fn vec(&mut self, v: &[f32]) -> Result<Buf, String> {
        self.bytes += v.len() * 4;
        let buf = self.be.alloc(v.len() * 4).map_err(dev)?;
        let what = format!("{} f32 vector of {}", self.ctx, v.len());
        self.put(buf, decodrs_gpu::host::f32_bytes(v), &what)?;
        Ok(buf)
    }

    fn f32_mat(&mut self, m: &Mat) -> Result<Buf, String> {
        self.vec(&m.to_f32())
    }

    fn qmat(&mut self, m: &Mat, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat, String> {
        let fmt = match m.ggml_type() {
            ggml_type::Q8_0 => QFmt::Q8_0,
            ggml_type::NVFP4 => QFmt::Nvfp4,
            t => return Err(format!("inkling batch: matrix of ggml type {t}; Q8_0 or NVFP4 expected")),
        };
        let scale = scale.filter(|s| s.iter().any(|&x| x != 1.0));
        self.bytes += m.tensor_bytes().len();
        self.be.set_upload_label(m.name());
        self.be.load_qmat(fmt, m.tensor_bytes(), m.n_out, m.n_in, n_mat, scale).map_err(|e| format!("{}: {}", m.name(), dev(e)))
    }

    fn dense(&mut self, m: &Mat) -> Result<Dense, String> {
        let dtype = match m.ggml_type() {
            ggml_type::F32 => DType::F32,
            ggml_type::F16 => DType::F16,
            ggml_type::BF16 => DType::BF16,
            _ => return Ok(Dense { buf: self.f32_mat(m)?, dtype: DType::F32, rows: m.n_out, cols: m.n_in }),
        };
        let bytes = m.tensor_bytes();
        self.bytes += bytes.len();
        let buf = self.be.alloc(bytes.len()).map_err(dev)?;
        self.put(buf, bytes, m.name())?;
        Ok(Dense { buf, dtype, rows: m.n_out, cols: m.n_in })
    }

    fn layer(&mut self, l: &LayerWeights, n_embd: usize, n_rel: usize, n_expert: usize) -> Result<DevLayer, String> {
        self.ctx = format!("layer {}", l.wq.name().split('.').nth(1).unwrap_or("?"));
        let attn_norm = match &l.attn_norm {
            AttnNorm::Shared(w) => vec![self.vec(w)?],
            AttnNorm::Separate(ws) => ws.iter().map(|w| self.vec(w)).collect::<Result<_, _>>()?,
        };
        Ok(DevLayer {
            swa: l.swa,
            attn_norm,
            wq: self.qmat(&l.wq, 1, None)?,
            wk: self.qmat(&l.wk, 1, None)?,
            wv: self.qmat(&l.wv, 1, None)?,
            wo: self.qmat(&l.wo, 1, None)?,
            wgate: self.qmat(&l.wgate, 1, None)?,
            wrel: self.qmat(&l.wrel, 1, None)?,
            sink: self.dense(&l.sink_proj)?,
            k_dyn: l.k_conv_proj.as_ref().map(|m| self.dense(m)).transpose()?,
            v_dyn: l.v_conv_proj.as_ref().map(|m| self.dense(m)).transpose()?,
            q_clip: self.vec(&l.q_clip)?,
            rel_clip: self.vec(&l.rel_clip)?,
            rel_bias: self.vec(&l.rel_bias)?,
            extent: l.rel_bias.len() / n_rel,
            k_conv: self.vec(&l.k_conv)?,
            v_conv: self.vec(&l.v_conv)?,
            attn_post_conv: self.vec(&l.attn_post_conv)?,
            ffn_post_conv: self.vec(&l.ffn_post_conv)?,
            attn_res_query: l.attn_res_query.as_ref().map(|q| self.vec(q).map(|b| (b, q.len() / n_embd))).transpose()?,
            ffn_res_query: self.vec(&l.ffn_res_query)?,
            ffn_norm: self.vec(&l.ffn_norm)?,
            router: self.f32_mat(&l.gate_inp)?,
            probs_b: l.exp_probs_b.as_ref().map(|b| self.vec(b)).transpose()?,
            gate_up: self.qmat(&l.gate_up, n_expert, Some(&l.gate_up_scale))?,
            down: self.qmat(&l.down, n_expert, Some(&l.down_scale))?,
        })
    }

    fn looped(&mut self, l: &LoopWeights) -> Result<DevLoop, String> {
        self.ctx = "loop controller".into();
        let ctrl = l
            .ctrl
            .iter()
            .map(|c| Ok(DevCtrl { down: self.f32_mat(&c.down)?, gain: self.f32_mat(&c.gain)?, forget: self.f32_mat(&c.forget)? }))
            .collect::<Result<_, String>>()?;
        Ok(DevLoop { msg_query: self.vec(&l.msg_query)?, ctrl })
    }
}

impl DevWeights {
    /// Upload every weight. Uploads are verified (read back, compared,
    /// repaired: [`decodrs_gpu::verify`]) unless `DECODRS_VERIFY_UPLOAD=0`.
    pub fn upload<B: Backend>(be: &mut B, w: &Weights, n_embd: usize, n_rel: usize, n_expert: usize) -> Result<DevWeights, String> {
        let verify = std::env::var("DECODRS_VERIFY_UPLOAD").map_or(true, |v| v != "0");
        be.set_verify_uploads(verify);
        let before = decodrs_gpu::verify::mismatches();
        let t = std::time::Instant::now();
        let r = Self::upload_all(be, w, n_embd, n_rel, n_expert, verify);
        be.set_verify_uploads(false);
        let found = decodrs_gpu::verify::mismatches() - before;
        if let Ok(dw) = &r {
            eprintln!(
                "inkling: weights uploaded, {:.2} GiB in {:.1} s ({}; {found} chunk(s) arrived wrong and were re-uploaded)",
                dw.bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f64(),
                if verify { "verified" } else { "not verified: DECODRS_VERIFY_UPLOAD=0" }
            );
        }
        r
    }

    fn upload_all<B: Backend>(be: &mut B, w: &Weights, n_embd: usize, n_rel: usize, n_expert: usize, verify: bool) -> Result<DevWeights, String> {
        let mut up = Up { be, bytes: 0, ctx: "top".into(), verify };
        let mut dw = DevWeights {
            tok_embd: up.qmat(&w.tok_embd, 1, None)?,
            tok_norm: up.vec(&w.tok_norm)?,
            output: up.qmat(&w.output, 1, None)?,
            output_norm: up.vec(&w.output_norm)?,
            output_res_query: up.vec(&w.output_res_query)?,
            layers: w.layers.iter().map(|l| up.layer(l, n_embd, n_rel, n_expert)).collect::<Result<_, _>>()?,
            loops: w.loops.iter().map(|l| up.looped(l)).collect::<Result<_, _>>()?,
            bytes: 0,
        };
        dw.bytes = up.bytes;
        Ok(dw)
    }
}
