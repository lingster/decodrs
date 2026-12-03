//! [`InklingOps`] on [`CpuBackend`]: plain loops, the definition of correct
//! for the device kernels. Sub-modules: [`math`] (scalar formulas shared by
//! the ops), [`dense`] (router, situ, small linears, mix, control, soft-cap),
//! [`seq`] (the sequence-dependent ops: conv, attention prep, attention).

mod dense;
pub(crate) mod math;
mod seq;

use super::CpuBackend;
use crate::host::f32_to_f16;
use crate::ink::{ConvState, InkAttn, InkAttnPrep, InkControl, InkConv, InkDense, InkMix, InkRouter, InkRows, InklingOps, KvPages};
use crate::{DType, Error, Result, View};

/// The rows of a pass, read back and checked.
pub(crate) struct RowsHost {
    pub pos: Vec<usize>,
    /// `(first row, rows)` per sequence.
    pub span: Vec<(usize, usize)>,
}

impl CpuBackend {
    pub(crate) fn rd_u32(&self, v: View, n: usize) -> Result<Vec<u32>> {
        Ok(self.bytes(v, n * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub(crate) fn wr_u32(&mut self, v: View, data: &[u32]) -> Result<()> {
        let b: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        crate::Backend::upload(self, v, &b)
    }

    pub(crate) fn wr_f16(&mut self, v: View, data: &[f32]) -> Result<()> {
        let b: Vec<u8> = data.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect();
        crate::Backend::upload(self, v, &b)
    }

    /// A dense weight as f32.
    pub(crate) fn rd_dense(&self, w: View, dtype: DType, n: usize) -> Result<Vec<f32>> {
        Ok(match dtype {
            DType::F32 => self.rd(w, n)?,
            DType::F16 => self.rd_f16(w, n)?,
            DType::BF16 => self.bytes(w, n * 2)?.chunks_exact(2).map(|c| crate::host::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        })
    }

    pub(crate) fn rows_host(&self, r: &InkRows) -> Result<RowsHost> {
        let pos = self.rd_u32(r.pos, r.n_rows)?;
        let seq = self.rd_u32(r.seq, r.n_rows)?;
        let sp = self.rd_u32(r.span, 2 * r.n_seqs)?;
        let span: Vec<(usize, usize)> = sp.chunks_exact(2).map(|c| (c[0] as usize, c[1] as usize)).collect();
        for (s, &(f, n)) in span.iter().enumerate() {
            if f + n > r.n_rows {
                return Err(Error::Shape(format!("ink rows: span {s} ({f}, {n}) past {} rows", r.n_rows)));
            }
            for i in f..f + n {
                if seq[i] as usize != s || (i > f && pos[i] != pos[i - 1] + 1) {
                    return Err(Error::Shape(format!("ink rows: row {i} is not position {} of sequence {s}", i - f)));
                }
            }
        }
        if seq.iter().any(|&s| s as usize >= r.n_seqs) || span.iter().map(|s| s.1).sum::<usize>() != r.n_rows {
            return Err(Error::Shape("ink rows: every row must belong to exactly one span".into()));
        }
        Ok(RowsHost { pos: pos.into_iter().map(|p| p as usize).collect(), span })
    }

    /// The view of sequence `s`'s history of a conv.
    pub(crate) fn conv_view(&self, st: &ConvState, blocks: &[u32], s: usize) -> View {
        View { buf: st.pool.buf, off: st.pool.off + blocks[s] as usize * st.block_bytes + st.off }
    }

    /// The key and value rows of position `p` of sequence `s`.
    pub(crate) fn kv_rows(kv: &KvPages, table: &[u32], s: usize, p: usize, row_bytes: usize) -> (View, View) {
        let e = p / kv.page_rows;
        let e = if kv.wrap > 0 { e % kv.wrap } else { e };
        let b = table[s * kv.table_stride + e] as usize;
        let base = kv.pool.off + b * kv.block_bytes + (p % kv.page_rows) * row_bytes;
        (View { buf: kv.pool.buf, off: base + kv.k_off }, View { buf: kv.pool.buf, off: base + kv.v_off })
    }
}

impl InklingOps for CpuBackend {
    fn ink_router(&mut self, a: &InkRouter) -> Result<()> {
        self.router_impl(a)
    }
    fn ink_situ(&mut self, gu: View, y: View, n: usize, nff: usize, beta: f32, lbeta: f32) -> Result<()> {
        self.situ_impl(gu, y, n, nff, beta, lbeta)
    }
    fn ink_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        ops.iter().try_for_each(|o| self.small_impl(o, n_rows))
    }
    fn ink_mix(&mut self, a: &InkMix) -> Result<()> {
        self.mix_impl(a)
    }
    fn ink_control(&mut self, a: &[InkControl]) -> Result<()> {
        a.iter().try_for_each(|c| self.control_impl(c))
    }
    fn ink_conv(&mut self, a: &InkConv) -> Result<()> {
        self.conv_impl(a)
    }
    fn ink_attn_prep(&mut self, a: &InkAttnPrep) -> Result<()> {
        self.attn_prep_impl(a)
    }
    fn ink_attention(&mut self, a: &InkAttn) -> Result<()> {
        self.attention_impl(a)
    }
    fn ink_softcap(&mut self, x: View, x_stride: usize, y: View, n_rows: usize, n: usize, cap: f32) -> Result<()> {
        self.softcap_impl(x, x_stride, y, n_rows, n, cap)
    }
}
