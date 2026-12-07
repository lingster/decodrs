//! The attention ops of `qwen4exp` on the CPU backend: prep (norms, RoPE,
//! K/V and indexer-key appends, pool completion), pool selection and
//! attention over a position list, through page tables.

use super::super::ink::math::{dot64, rms_inplace, sigmoid};
use crate::cpu::CpuBackend;
use crate::host::{f16_to_f32, f32_to_f16};
use crate::q4::{InkRows, Q4Attn, Q4AttnPrep, Q4Pages, Q4Select, Q4_KV_HEAD_BYTES};
use crate::{Error, Result, View};

/// Quantize a 256-dim head into planar Q4_0 (128 nibble bytes + 16 f16 scale bytes).
/// Matches `kernels/q4_prep_q4.ptx` bit-for-bit.
fn quant_q4_head(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), 256);
    debug_assert_eq!(dst.len(), Q4_KV_HEAD_BYTES);
    for g in 0..8 {
        let slice = &src[g * 32..(g + 1) * 32];
        let max_abs = slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d_bits = f32_to_f16(max_abs / 7.0);
        let d = f16_to_f32(d_bits);
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        dst[128 + 2 * g..128 + 2 * g + 2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..16 {
            let q0 = ((slice[2 * j] * inv).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8;
            let q1 = ((slice[2 * j + 1] * inv).round_ties_even().clamp(-7.0, 7.0) as i32 + 8) as u8;
            dst[g * 16 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
}

/// Dequantize a planar Q4_0 256-dim head into `dst`.
fn dequant_q4_head(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), Q4_KV_HEAD_BYTES);
    debug_assert_eq!(dst.len(), 256);
    for g in 0..8 {
        let d_bits = u16::from_le_bytes([src[128 + 2 * g], src[128 + 2 * g + 1]]);
        let d = f16_to_f32(d_bits);
        for j in 0..16 {
            let b = src[g * 16 + j];
            let q0 = (b & 0x0F) as i32 - 8;
            let q1 = (b >> 4) as i32 - 8;
            dst[g * 32 + 2 * j] = (q0 as f32) * d;
            dst[g * 32 + 2 * j + 1] = (q1 as f32) * d;
        }
    }
}

/// NeoX rotation of the first `cs.len()` dims (`cs`: `[n_rot / 2][2]`).
fn rope(x: &mut [f32], cs: &[f32]) {
    let half = cs.len() / 2;
    for i in 0..half {
        let (c, s) = (cs[2 * i], cs[2 * i + 1]);
        let (u, v) = (x[i], x[i + half]);
        x[i] = u * c - v * s;
        x[i + half] = u * s + v * c;
    }
}

impl CpuBackend {
    fn q4_table(&self, c: &Q4Pages, rows: &InkRows, ratio: usize) -> Result<Vec<u32>> {
        let kv = &c.kv;
        if kv.page_rows == 0 || kv.table_stride == 0 || kv.wrap != 0 || (ratio > 0 && kv.page_rows % ratio != 0) {
            return Err(Error::Shape("q4 pages: page_rows (a multiple of the pool ratio), table_stride, no ring".into()));
        }
        self.rd_u32(kv.table, rows.n_seqs * kv.table_stride)
    }

    /// The block holding position `p` of sequence `s` and `p`'s row in it.
    fn q4_at(c: &Q4Pages, table: &[u32], s: usize, p: usize) -> (usize, usize) {
        let b = table[s * c.kv.table_stride + p / c.kv.page_rows] as usize;
        (c.kv.pool.off + b * c.kv.block_bytes, p % c.kv.page_rows)
    }

    fn q4_raw_view(c: &Q4Pages, table: &[u32], s: usize, p: usize, idx_hd: usize) -> View {
        let (base, r) = Self::q4_at(c, table, s, p);
        View { buf: c.kv.pool.buf, off: base + c.raw_off + r * idx_hd * 2 }
    }

    fn q4_pooled_view(c: &Q4Pages, table: &[u32], s: usize, pool: usize, ratio: usize, idx_hd: usize) -> View {
        let (base, r) = Self::q4_at(c, table, s, pool * ratio);
        View { buf: c.kv.pool.buf, off: base + c.pooled_off + (r / ratio) * idx_hd * 2 }
    }

    fn rope_row(&self, table: View, p: usize, n_rot: usize) -> Result<Vec<f32>> {
        self.rd(table.add_f32(p * n_rot), n_rot)
    }

    pub(crate) fn q4_attn_prep_impl(&mut self, a: &Q4AttnPrep) -> Result<()> {
        let (nr, nh, hd, nkv, nrot) = (a.rows.n_rows, a.n_head, a.hd, a.n_head_kv, a.n_rot);
        let kvw = nkv * hd;
        let rows = self.rows_host(a.rows)?;
        let ratio = a.idx.map_or(0, |i| i.ratio);
        let table = self.q4_table(&a.cache, a.rows, ratio)?;
        let qg = self.rd(a.qg, nr * nh * 2 * hd)?;
        let (mut k, v) = (self.rd(a.k, nr * kvw)?, self.rd(a.v, nr * kvw)?);
        let (qn, kn) = (self.rd(a.q_norm, hd)?, self.rd(a.k_norm, hd)?);
        let mut q = vec![0.0f32; nr * nh * hd];
        for t in 0..nr {
            let cs = self.rope_row(a.rope, rows.pos[t], nrot)?;
            for h in 0..nh {
                let qh = &mut q[(t * nh + h) * hd..][..hd];
                qh.copy_from_slice(&qg[(t * nh + h) * 2 * hd..][..hd]);
                rms_inplace(qh, a.eps, Some(&qn));
                rope(qh, &cs);
            }
            for kh in k[t * kvw..(t + 1) * kvw].chunks_exact_mut(hd) {
                rms_inplace(kh, a.eps, Some(&kn));
                rope(kh, &cs);
            }
        }
        self.wr(a.q, &q)?;
        let seq = self.rd_u32(a.rows.seq, nr)?;
        for t in 0..nr {
            if a.cache.kv_q4 {
                if hd != 256 {
                    return Err(Error::Shape(format!("q4_attn_prep kv_q4 requires head_dim 256, got {hd}")));
                }
                let row_bytes = nkv * Q4_KV_HEAD_BYTES;
                let (kr, vr) = Self::kv_rows(&a.cache.kv, &table, seq[t] as usize, rows.pos[t], row_bytes);
                let mut kb = vec![0u8; row_bytes];
                let mut vb = vec![0u8; row_bytes];
                for h in 0..nkv {
                    quant_q4_head(&k[t * kvw + h * hd..][..hd], &mut kb[h * Q4_KV_HEAD_BYTES..][..Q4_KV_HEAD_BYTES]);
                    quant_q4_head(&v[t * kvw + h * hd..][..hd], &mut vb[h * Q4_KV_HEAD_BYTES..][..Q4_KV_HEAD_BYTES]);
                }
                self.wr_bytes(kr, &kb)?;
                self.wr_bytes(vr, &vb)?;
            } else {
                let (kr, vr) = Self::kv_rows(&a.cache.kv, &table, seq[t] as usize, rows.pos[t], kvw * 2);
                self.wr_f16(kr, &k[t * kvw..(t + 1) * kvw])?;
                self.wr_f16(vr, &v[t * kvw..(t + 1) * kvw])?;
            }
        }
        let Some(ix) = a.idx else { return Ok(()) };
        let (id, ih) = (ix.idx_hd, ix.idx_heads);
        let raw = self.rd(ix.raw, nr * id)?;
        for t in 0..nr {
            let rv = Self::q4_raw_view(&a.cache, &table, seq[t] as usize, rows.pos[t], id);
            self.wr_f16(rv, &raw[t * id..(t + 1) * id])?;
        }
        let kn = self.rd(ix.k_norm, id)?;
        for t in 0..nr {
            let (s, p) = (seq[t] as usize, rows.pos[t]);
            if (p + 1) % ratio != 0 {
                continue;
            }
            let j = p / ratio;
            let mut mean = vec![0.0f32; id];
            for pp in j * ratio..=p {
                let r = self.rd_f16(Self::q4_raw_view(&a.cache, &table, s, pp, id), id)?;
                mean.iter_mut().zip(&r).for_each(|(m, &x)| *m += x);
            }
            mean.iter_mut().for_each(|m| *m /= ratio as f32);
            rms_inplace(&mut mean, a.eps, Some(&kn));
            rope(&mut mean, &self.rope_row(a.rope, j * ratio, nrot)?);
            self.wr_f16(Self::q4_pooled_view(&a.cache, &table, s, j, ratio, id), &mean)?;
        }
        let mut iq = self.rd(ix.q_raw, nr * ih * id)?;
        let qn = self.rd(ix.q_norm, id)?;
        for t in 0..nr {
            let cs = self.rope_row(a.rope, rows.pos[t], nrot)?;
            for h in iq[t * ih * id..(t + 1) * ih * id].chunks_exact_mut(id) {
                rms_inplace(h, a.eps, Some(&qn));
                rope(h, &cs);
            }
        }
        self.wr(ix.q, &iq)
    }

    pub(crate) fn q4_select_impl(&mut self, a: &Q4Select) -> Result<()> {
        let (nr, id, ih, ratio, nt) = (a.rows.n_rows, a.idx_hd, a.idx_heads, a.ratio, a.n_top);
        let rows = self.rows_host(a.rows)?;
        let table = self.q4_table(&a.cache, a.rows, ratio)?;
        let seq = self.rd_u32(a.rows.seq, nr)?;
        let q = self.rd(a.q, nr * ih * id)?;
        let inv = 1.0 / (id as f32).sqrt();
        for t in 0..nr {
            let n_vis = (rows.pos[t] + 1) / ratio;
            if n_vis <= nt {
                continue;
            }
            let qt = &q[t * ih * id..(t + 1) * ih * id];
            let mut sc = Vec::with_capacity(n_vis);
            for j in 0..n_vis {
                let k = self.rd_f16(Self::q4_pooled_view(&a.cache, &table, seq[t] as usize, j, ratio, id), id)?;
                sc.push(qt.chunks_exact(id).map(|qh| dot64(qh, &k).max(0.0)).sum::<f32>() * inv);
            }
            let mut idx: Vec<u32> = (0..n_vis as u32).collect();
            idx.sort_by(|&x, &y| sc[y as usize].total_cmp(&sc[x as usize]).then(x.cmp(&y)));
            idx.truncate(nt);
            idx.sort_unstable();
            self.wr_u32(a.sel.add_f32(t * nt), &idx)?;
        }
        Ok(())
    }

    pub(crate) fn q4_attention_impl(&mut self, a: &Q4Attn) -> Result<()> {
        let (nr, nh, hd, ratio, nt) = (a.rows.n_rows, a.n_head, a.hd, a.ratio, a.n_top);
        let (kvw, group) = (a.n_head_kv * hd, nh / a.n_head_kv);
        let rows = self.rows_host(a.rows)?;
        let table = self.q4_table(&a.cache, a.rows, ratio)?;
        let q = self.rd(a.q, nr * nh * hd)?;
        let mut out = vec![0.0f32; nr * nh * hd];
        for (s, &(f, cnt)) in rows.span.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let last = rows.pos[f + cnt - 1];
            let (mut ks, mut vs) = (Vec::with_capacity((last + 1) * kvw), Vec::with_capacity((last + 1) * kvw));
            for p in 0..=last {
                if a.cache.kv_q4 {
                    if hd != 256 {
                        return Err(Error::Shape(format!("q4_attention kv_q4 requires head_dim 256, got {hd}")));
                    }
                    let row_bytes = a.n_head_kv * Q4_KV_HEAD_BYTES;
                    let (kr, vr) = Self::kv_rows(&a.cache.kv, &table, s, p, row_bytes);
                    let kb = self.rd_bytes(kr, row_bytes)?;
                    let vb = self.rd_bytes(vr, row_bytes)?;
                    let mut tmp = vec![0.0f32; hd];
                    for h in 0..a.n_head_kv {
                        dequant_q4_head(&kb[h * Q4_KV_HEAD_BYTES..][..Q4_KV_HEAD_BYTES], &mut tmp);
                        ks.extend_from_slice(&tmp);
                        dequant_q4_head(&vb[h * Q4_KV_HEAD_BYTES..][..Q4_KV_HEAD_BYTES], &mut tmp);
                        vs.extend_from_slice(&tmp);
                    }
                } else {
                    let (kr, vr) = Self::kv_rows(&a.cache.kv, &table, s, p, kvw * 2);
                    ks.extend(self.rd_f16(kr, kvw)?);
                    vs.extend(self.rd_f16(vr, kvw)?);
                }
            }
            for t in f..f + cnt {
                let p = rows.pos[t];
                let n_vis = if ratio > 0 { (p + 1) / ratio } else { 0 };
                let pos: Vec<usize> = match a.sel {
                    Some(sel) if n_vis > nt => {
                        let pools = self.rd_u32(sel.add_f32(t * nt), nt)?;
                        pools.iter().flat_map(|&j| j as usize * ratio..(j as usize + 1) * ratio).chain(n_vis * ratio..=p).collect()
                    }
                    _ => (0..=p).collect(),
                };
                for h in 0..nh {
                    let (qh, g) = (&q[(t * nh + h) * hd..][..hd], (h / group) * hd);
                    let sc: Vec<f32> = pos.iter().map(|&j| dot64(qh, &ks[j * kvw + g..][..hd]) * a.scale).collect();
                    let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = sc.iter().map(|&x| (x - m).exp()).collect();
                    let inv = 1.0 / e.iter().sum::<f32>();
                    let o = &mut out[(t * nh + h) * hd..][..hd];
                    for (&j, &e) in pos.iter().zip(&e) {
                        let pj = e * inv;
                        o.iter_mut().zip(&vs[j * kvw + g..][..hd]).for_each(|(o, &v)| *o += pj * v);
                    }
                    let gate = self.rd(a.gate.add_f32((t * nh + h) * a.gate_stride), hd)?;
                    o.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= sigmoid(g));
                }
            }
        }
        self.wr(a.out, &out)
    }
}
