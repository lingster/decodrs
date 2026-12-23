//! Scalar CPU implementation of [`Backend`].
//!
//! Deliberately naive: every op copies its inputs out, computes with plain
//! f32 loops in the most obvious order, and writes the result back. It is the
//! oracle the GPU kernels are tested against and the executable definition of
//! each op's semantics; it is not meant to be fast.

use crate::host::{bf16_to_f32, f16_to_f32, f32_bytes, f32_to_f16, fwht};
use crate::ptq::{self, BLOCK_BYTES, QK};
use crate::{AttnArgs, Backend, Buf, DType, Error, GdnArgs, NormKind, PtqMat, Q6Mat, QMat, Result, View};

#[path = "cpu_q.rs"]
mod q;
#[path = "cpu_ink/mod.rs"]
mod ink;
#[path = "cpu_q3/mod.rs"]
mod q3;
#[path = "cpu_q4/mod.rs"]
mod qwen4;
pub(crate) use q::check_load as check_qmat_load;
pub(crate) use qwen4::mix_p1;

/// Plain-Rust backend. Buffers are host `Vec<u8>`s.
#[derive(Default)]
pub struct CpuBackend {
    bufs: Vec<Option<Vec<u8>>>,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl CpuBackend {
    pub fn new() -> CpuBackend {
        CpuBackend { bufs: Vec::new() }
    }

    fn buf(&self, b: Buf) -> Result<&Vec<u8>> {
        self.bufs.get(b.0 as usize).and_then(|o| o.as_ref()).ok_or_else(|| Error::Shape(format!("unknown buffer {:?}", b)))
    }
    fn buf_mut(&mut self, b: Buf) -> Result<&mut Vec<u8>> {
        self.bufs.get_mut(b.0 as usize).and_then(|o| o.as_mut()).ok_or_else(|| Error::Shape(format!("unknown buffer {:?}", b)))
    }
    fn bytes(&self, v: View, n: usize) -> Result<&[u8]> {
        let b = self.buf(v.buf)?;
        if v.off + n > b.len() {
            return Err(Error::Shape(format!("read of {} bytes at {} exceeds buffer of {}", n, v.off, b.len())));
        }
        Ok(&b[v.off..v.off + n])
    }
    fn rd(&self, v: View, n: usize) -> Result<Vec<f32>> {
        let b = self.bytes(v, n * 4)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn wr(&mut self, v: View, data: &[f32]) -> Result<()> {
        let b = self.buf_mut(v.buf)?;
        if v.off + data.len() * 4 > b.len() {
            return Err(Error::Shape(format!("write of {} f32 at {} exceeds buffer of {}", data.len(), v.off, b.len())));
        }
        b[v.off..v.off + data.len() * 4].copy_from_slice(f32_bytes(data));
        Ok(())
    }
    pub(crate) fn rd_bytes(&self, v: View, n: usize) -> Result<Vec<u8>> {
        self.bytes(v, n).map(|s| s.to_vec())
    }
    pub(crate) fn wr_bytes(&mut self, v: View, data: &[u8]) -> Result<()> {
        let b = self.buf_mut(v.buf)?;
        if v.off + data.len() > b.len() {
            return Err(Error::Shape(format!("write of {} bytes at {} exceeds buffer of {}", data.len(), v.off, b.len())));
        }
        b[v.off..v.off + data.len()].copy_from_slice(data);
        Ok(())
    }
    fn rd_f16(&self, v: View, n: usize) -> Result<Vec<f32>> {
        let b = self.bytes(v, n * 2)?;
        Ok(b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn alloc(&mut self, bytes: usize) -> Result<Buf> {
        self.bufs.push(Some(vec![0u8; bytes]));
        Ok(Buf(self.bufs.len() as u32 - 1))
    }
    fn free(&mut self, buf: Buf) -> Result<()> {
        self.buf(buf)?;
        self.bufs[buf.0 as usize] = None;
        Ok(())
    }
    fn size_of(&self, buf: Buf) -> Result<usize> {
        Ok(self.buf(buf)?.len())
    }
    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()> {
        let b = self.buf_mut(dst.buf)?;
        if dst.off + data.len() > b.len() {
            return Err(Error::Shape("upload exceeds buffer".into()));
        }
        b[dst.off..dst.off + data.len()].copy_from_slice(data);
        Ok(())
    }
    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(self.bytes(src, out.len())?);
        Ok(())
    }
    fn copy(&mut self, src: View, dst: View, bytes: usize) -> Result<()> {
        let tmp = self.bytes(src, bytes)?.to_vec();
        self.upload(dst, &tmp)
    }
    fn sync(&mut self) -> Result<()> {
        Ok(())
    }
    fn mem_info(&self) -> Result<(usize, usize)> {
        Ok((usize::MAX, usize::MAX))
    }

    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        if cols % QK != 0 || data.len() != ptq::mat_bytes(rows, cols) {
            return Err(Error::Shape(format!("ptq1_0 {}x{}: {} bytes", rows, cols, data.len())));
        }
        let buf = self.alloc(data.len())?;
        self.upload(buf.into(), data)?;
        Ok(PtqMat { buf, rows, cols })
    }

    fn linear_ptq1_0(&mut self, w: &PtqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        let xs = self.rd(x, n_tok * w.cols)?;
        let wb = self.buf(w.buf)?;
        let row_bytes = w.cols / QK * BLOCK_BYTES;
        let mut out = vec![0f32; n_tok * w.rows];
        let mut wrow = vec![0f32; w.cols];
        for r in 0..w.rows {
            ptq::dequantize_row(&wb[r * row_bytes..(r + 1) * row_bytes], &mut wrow);
            for t in 0..n_tok {
                let xr = &xs[t * w.cols..(t + 1) * w.cols];
                // f64 accumulation: the oracle should be closer to the exact
                // value than any f32 summation order
                let mut acc = 0f64;
                for c in 0..w.cols {
                    acc += wrow[c] as f64 * xr[c] as f64;
                }
                out[t * w.rows + r] = acc as f32;
            }
        }
        self.wr(y, &out)
    }

    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize) -> Result<()> {
        if outs.is_empty() || outs.len() > 3 || outs.iter().map(|o| o.0).sum::<usize>() != w.rows {
            return Err(Error::Shape("linear_ptq1_0_split: segments must cover the matrix rows".into()));
        }
        // full product into a temporary, then scatter the row segments
        let tmp = self.alloc(n_tok * w.rows * 4)?;
        self.linear_ptq1_0(w, x, tmp.into(), n_tok)?;
        let full = self.rd(tmp.into(), n_tok * w.rows)?;
        self.free(tmp)?;
        let mut r0 = 0;
        for (rows, y) in outs {
            let mut seg = Vec::with_capacity(n_tok * rows);
            for t in 0..n_tok {
                seg.extend_from_slice(&full[t * w.rows + r0..t * w.rows + r0 + rows]);
            }
            self.wr(*y, &seg)?;
            r0 += rows;
        }
        Ok(())
    }

    fn linear_dense(&mut self, w: View, dtype: DType, rows: usize, cols: usize, x: View, y: View, n_tok: usize) -> Result<()> {
        let wf: Vec<f32> = match dtype {
            DType::F32 => self.rd(w, rows * cols)?,
            DType::F16 => self.rd_f16(w, rows * cols)?,
            DType::BF16 => self.bytes(w, rows * cols * 2)?.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        };
        let xs = self.rd(x, n_tok * cols)?;
        let mut out = vec![0f32; n_tok * rows];
        for t in 0..n_tok {
            for r in 0..rows {
                let mut acc = 0f64;
                for c in 0..cols {
                    acc += wf[r * cols + c] as f64 * xs[t * cols + c] as f64;
                }
                out[t * rows + r] = acc as f32;
            }
        }
        self.wr(y, &out)
    }

    fn embed_ptq1_0(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()> {
        let row_bytes = cols / QK * BLOCK_BYTES;
        let mut out = vec![0f32; ids.len() * cols];
        for (t, id) in ids.iter().enumerate() {
            let v = View { buf: table.buf, off: table.off + *id as usize * row_bytes };
            let b = self.bytes(v, row_bytes)?.to_vec();
            ptq::dequantize_row(&b, &mut out[t * cols..(t + 1) * cols]);
        }
        self.wr(y, &out)
    }

    fn hadamard(&mut self, x: View, y: View, n_tok: usize, width: usize, block: usize, signs: Option<View>, sign_after: bool) -> Result<()> {
        if !block.is_power_of_two() || width % block != 0 {
            return Err(Error::Shape("hadamard: bad block".into()));
        }
        let mut v = self.rd(x, n_tok * width)?;
        let s = match signs {
            Some(s) => self.rd(s, width)?,
            None => vec![1.0; width],
        };
        let norm = 1.0 / (block as f32).sqrt();
        for row in v.chunks_exact_mut(width) {
            if !sign_after {
                for (a, b) in row.iter_mut().zip(&s) {
                    *a *= *b;
                }
            }
            for blk in row.chunks_exact_mut(block) {
                fwht(blk);
                for a in blk.iter_mut() {
                    *a *= norm;
                }
            }
            if sign_after {
                for (a, b) in row.iter_mut().zip(&s) {
                    *a *= *b;
                }
            }
        }
        self.wr(y, &v)
    }

    fn norm(&mut self, kind: NormKind, x: View, x_stride: usize, y: View, n_groups: usize, dim: usize, weight: Option<View>, eps: f32) -> Result<()> {
        if n_groups == 0 {
            return Ok(());
        }
        let xs = self.rd(x, (n_groups - 1) * x_stride + dim)?;
        let w = match weight {
            Some(w) => self.rd(w, dim)?,
            None => vec![1.0; dim],
        };
        let mut out = vec![0f32; n_groups * dim];
        for g in 0..n_groups {
            let xr = &xs[g * x_stride..g * x_stride + dim];
            let ss: f64 = xr.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            let scale = match kind {
                NormKind::Rms => 1.0 / ((ss / dim as f64) as f32 + eps).sqrt(),
                NormKind::L2 => 1.0 / ((ss as f32).sqrt()).max(eps),
            };
            for i in 0..dim {
                out[g * dim + i] = xr[i] * scale * w[i];
            }
        }
        self.wr(y, &out)
    }

    fn add(&mut self, a: View, b: View, y: View, n: usize) -> Result<()> {
        let av = self.rd(a, n)?;
        let bv = self.rd(b, n)?;
        let out: Vec<f32> = av.iter().zip(&bv).map(|(p, q)| p + q).collect();
        self.wr(y, &out)
    }

    fn silu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()> {
        let g = self.rd(gate, n)?;
        let xv = self.rd(x, n)?;
        let out: Vec<f32> = g.iter().zip(&xv).map(|(g, x)| silu(*g) * x).collect();
        self.wr(y, &out)
    }

    fn sigmoid_mul(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_groups: usize, dim: usize) -> Result<()> {
        if n_groups == 0 {
            return Ok(());
        }
        let g = self.rd(gate, (n_groups - 1) * gate_stride + dim)?;
        let xv = self.rd(x, n_groups * dim)?;
        let mut out = vec![0f32; n_groups * dim];
        for gi in 0..n_groups {
            for i in 0..dim {
                out[gi * dim + i] = xv[gi * dim + i] * sigmoid(g[gi * gate_stride + i]);
            }
        }
        self.wr(y, &out)
    }

    fn rope(&mut self, x: View, cs: View, n_tok: usize, n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        let half = n_rot / 2;
        let mut v = self.rd(x, n_tok * n_head * hd)?;
        let c = self.rd(cs, n_tok * half * 2)?;
        for t in 0..n_tok {
            for h in 0..n_head {
                let base = (t * n_head + h) * hd;
                for i in 0..half {
                    let (co, si) = (c[(t * half + i) * 2], c[(t * half + i) * 2 + 1]);
                    let x0 = v[base + i];
                    let x1 = v[base + i + half];
                    v[base + i] = x0 * co - x1 * si;
                    v[base + i + half] = x0 * si + x1 * co;
                }
            }
        }
        self.wr(x, &v)
    }

    fn rope_norm(&mut self, x: View, cs: View, n_tok: usize, n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        let half = n_rot / 2;
        let mut v = self.rd(x, n_tok * n_head * hd)?;
        let c = self.rd(cs, n_tok * half * 2)?;
        for t in 0..n_tok {
            for h in 0..n_head {
                let base = (t * n_head + h) * hd;
                for i in 0..half {
                    let (co, si) = (c[(t * half + i) * 2], c[(t * half + i) * 2 + 1]);
                    let x0 = v[base + 2 * i];
                    let x1 = v[base + 2 * i + 1];
                    v[base + 2 * i] = x0 * co - x1 * si;
                    v[base + 2 * i + 1] = x0 * si + x1 * co;
                }
            }
        }
        self.wr(x, &v)
    }

    fn logit_softcap(&mut self, x: View, n: usize, scale: f32, softcap: f32) -> Result<()> {
        let mut v = self.rd(x, n)?;
        if softcap > 0.0 {
            let inv = 1.0 / softcap;
            for f in &mut v {
                *f = softcap * (*f * scale * inv).tanh();
            }
        } else {
            for f in &mut v {
                *f *= scale;
            }
        }
        self.wr(x, &v)
    }

    fn store_f16(&mut self, x: View, dst: View, n: usize) -> Result<()> {
        let v = self.rd(x, n)?;
        let mut b = Vec::with_capacity(n * 2);
        for f in v {
            b.extend_from_slice(&f32_to_f16(f).to_le_bytes());
        }
        self.upload(dst, &b)
    }

    fn regroup_heads(&mut self, x: View, y: View, n_tok: usize, hd: usize, nk: usize, rep: usize) -> Result<()> {
        let w = hd * nk * rep;
        let v = self.rd(x, n_tok * w)?;
        let mut out = vec![0f32; n_tok * w];
        for t in 0..n_tok {
            for k in 0..nk {
                for r in 0..rep {
                    let src = t * w + (r * nk + k) * hd;
                    let dst = t * w + (k * rep + r) * hd;
                    out[dst..dst + hd].copy_from_slice(&v[src..src + hd]);
                }
            }
        }
        self.wr(y, &out)
    }

    fn attention(&mut self, a: &AttnArgs) -> Result<()> {
        self.attention_swa(a, 0)
    }

    fn attention_swa(&mut self, a: &AttnArgs, swa: usize) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if nkv == 0 || nh % nkv != 0 || a.n_kv < nt {
            return Err(Error::Shape("attention: bad head counts / n_kv".into()));
        }
        let q = self.rd(a.q, nt * nh * hd)?;
        let kc = self.rd_f16(a.k_cache, a.n_kv * nkv * hd)?;
        let vc = self.rd_f16(a.v_cache, a.n_kv * nkv * hd)?;
        let group = nh / nkv;
        let mut out = vec![0f32; nt * nh * hd];
        let mut scores = vec![0f32; a.n_kv];
        for t in 0..nt {
            let last = a.n_kv - nt + t; // inclusive
            let j0 = if swa > 0 { (last + 1).saturating_sub(swa) } else { 0 };
            for h in 0..nh {
                let kvh = h / group;
                let qv = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for j in j0..=last {
                    let kv = &kc[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                    let mut s = 0f64;
                    for i in 0..hd {
                        s += qv[i] as f64 * kv[i] as f64;
                    }
                    scores[j] = s as f32 * a.scale;
                    mx = mx.max(scores[j]);
                }
                let mut den = 0f64;
                let mut acc = vec![0f64; hd];
                for j in j0..=last {
                    let p = ((scores[j] - mx) as f64).exp();
                    den += p;
                    let vv = &vc[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                    for i in 0..hd {
                        acc[i] += p * vv[i] as f64;
                    }
                }
                let o = &mut out[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                for i in 0..hd {
                    o[i] = (acc[i] / den) as f32;
                }
            }
        }
        self.wr(a.out, &out)
    }

    fn conv_silu(&mut self, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize) -> Result<()> {
        let xv = self.rd(x, n_tok * ch)?;
        let mut st = self.rd(state, ch * (ks - 1))?;
        let kv = self.rd(kernel, ch * ks)?;
        let mut out = vec![0f32; n_tok * ch];
        let mut inp = vec![0f32; ks - 1 + n_tok];
        for c in 0..ch {
            inp[..ks - 1].copy_from_slice(&st[c * (ks - 1)..(c + 1) * (ks - 1)]);
            for t in 0..n_tok {
                inp[ks - 1 + t] = xv[t * ch + c];
            }
            for t in 0..n_tok {
                let mut s = 0f32;
                for i in 0..ks {
                    s += inp[t + i] * kv[c * ks + i];
                }
                out[t * ch + c] = silu(s);
            }
            st[c * (ks - 1)..(c + 1) * (ks - 1)].copy_from_slice(&inp[n_tok..n_tok + ks - 1]);
        }
        self.wr(y, &out)?;
        self.wr(state, &st)
    }

    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()> {
        let (nt, hk, hv, s) = (a.n_tok, a.hk, a.hv, a.s);
        let w = 2 * hk * s + hv * s;
        let qkv = self.rd(a.qkv, nt * w)?;
        let alpha = self.rd(a.alpha, nt * hv)?;
        let beta = self.rd(a.beta, nt * hv)?;
        let dt = self.rd(a.dt_bias, hv)?;
        let av = self.rd(a.a, hv)?;
        let mut st = self.rd(a.state, hv * s * s)?;
        let mut out = vec![0f32; nt * hv * s];
        let scale = 1.0 / (s as f32).sqrt();
        let l2 = |v: &[f32]| -> Vec<f32> {
            let ss: f64 = v.iter().map(|x| (*x as f64) * (*x as f64)).sum();
            let sc = 1.0 / ((ss as f32).sqrt()).max(a.eps);
            v.iter().map(|x| x * sc).collect()
        };
        for t in 0..nt {
            let row = &qkv[t * w..(t + 1) * w];
            for h in 0..hv {
                let hq = h % hk;
                let q = l2(&row[hq * s..(hq + 1) * s]);
                let k = l2(&row[hk * s + hq * s..hk * s + (hq + 1) * s]);
                let v = &row[2 * hk * s + h * s..2 * hk * s + (h + 1) * s];
                let b = sigmoid(beta[t * hv + h]);
                let xx = alpha[t * hv + h] + dt[h];
                let g = av[h] * if xx > 20.0 { xx } else { (1.0 + xx.exp()).ln() };
                let eg = g.exp();
                let m = &mut st[h * s * s..(h + 1) * s * s];
                for e in m.iter_mut() {
                    *e *= eg;
                }
                for j in 0..s {
                    let mr = &mut m[j * s..(j + 1) * s];
                    let mut dot = 0f64;
                    for i in 0..s {
                        dot += mr[i] as f64 * k[i] as f64;
                    }
                    let d = (v[j] - dot as f32) * b;
                    for i in 0..s {
                        mr[i] += d * k[i];
                    }
                    let mut o = 0f64;
                    for i in 0..s {
                        o += mr[i] as f64 * q[i] as f64;
                    }
                    out[(t * hv + h) * s + j] = o as f32 * scale;
                }
            }
        }
        self.wr(a.out, &out)?;
        self.wr(a.state, &st)
    }

    // The scalar oracle keeps a Q6_K matrix dequantised: `[rows][cols]` f32.
    fn load_q6k(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<Q6Mat> {
        if cols % crate::q6::QK != 0 || rows == 0 || data.len() != crate::q6::mat_bytes(rows, cols) {
            return Err(Error::Shape(format!("q6_k {}x{}: {} bytes", rows, cols, data.len())));
        }
        let mut w = vec![0f32; rows * cols];
        crate::q6::dequantize(data, &mut w);
        let buf = self.alloc(rows * cols * 4)?;
        self.upload(buf.into(), f32_bytes(&w))?;
        Ok(Q6Mat { buf, rows, cols })
    }

    fn linear_q6k(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        if outs.is_empty() || outs.len() > 3 || outs.iter().map(|o| o.0).sum::<usize>() != w.rows || (add.is_some() && outs.len() != 1) {
            return Err(Error::Shape("linear_q6k: 1..=3 output segments must cover the rows (one with an addend)".into()));
        }
        let wv = self.rd(w.buf.into(), w.rows * w.cols)?;
        let xv = self.rd(x, n_tok * w.cols)?;
        let av = match add {
            Some(a) => Some(self.rd(a, n_tok * w.rows)?),
            None => None,
        };
        let mut r0 = 0;
        for (rows, y) in outs {
            let mut out = vec![0f32; n_tok * rows];
            for t in 0..n_tok {
                let xt = &xv[t * w.cols..(t + 1) * w.cols];
                for r in 0..*rows {
                    let wr = &wv[(r0 + r) * w.cols..(r0 + r + 1) * w.cols];
                    let mut acc = 0f64;
                    for (a, b) in wr.iter().zip(xt) {
                        acc += (*a as f64) * (*b as f64);
                    }
                    let base = av.as_ref().map(|a| a[t * w.rows + r0 + r]).unwrap_or(0.0);
                    out[t * rows + r] = base + acc as f32;
                }
            }
            self.wr(*y, &out)?;
            r0 += rows;
        }
        Ok(())
    }

    fn load_qmat(&mut self, fmt: crate::qmat::QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat> {
        self.load_qmat_impl(fmt, data, rows, cols, n_mat, scale)
    }
    fn linear_q(&mut self, w: &QMat, x: View, y: View, n_rows: usize) -> Result<()> {
        self.linear_q_impl(w, x, y, n_rows)
    }
    fn linear_q_experts(&mut self, w: &QMat, x: View, x_per_slot: bool, ids: View, k: usize, y: View, n_rows: usize) -> Result<()> {
        self.linear_q_experts_impl(w, x, x_per_slot, ids, k, y, n_rows)
    }
    fn embed_q(&mut self, w: &QMat, ids: &[u32], y: View) -> Result<()> {
        self.embed_q_impl(w, ids, y)
    }
}
