//! CPU reference implementations of the DFlash2 drafter ops (`kernels/dflash.ptx`).

use crate::cpu::CpuBackend;
use crate::host::{f16_to_f32, f32_to_f16};
use crate::q4::{DFlashAttn, DFlashCapFeat, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16};
use crate::Result;

fn head_norm_rope(v: &mut [f32], wn: &[f32], invf: &[f32], pos: usize, eps: f32) {
    let hd = v.len();
    let half = hd / 2;
    let ss: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let inv = 1.0 / ((ss / hd as f64) as f32 + eps).sqrt();
    for i in 0..hd {
        v[i] = v[i] * inv * wn[i];
    }
    for j in 0..half {
        let ang = (pos as f32) * invf[j];
        let (s, c) = ang.sin_cos();
        let (x0, x1) = (v[j], v[j + half]);
        v[j] = x0 * c - x1 * s;
        v[j + half] = x1 * c + x0 * s;
    }
}

impl CpuBackend {
    pub(crate) fn dflash_rms_norm_impl(&mut self, a: &DFlashRmsNorm) -> Result<()> {
        let x = self.rd(a.x, a.rows * a.h)?;
        let w = self.rd(a.w, a.h)?;
        let mut res = match a.res {
            Some(r) => Some(self.rd(r, a.rows * a.h)?),
            None => None,
        };
        let mut out = vec![0.0f32; a.rows * a.h];
        for row in 0..a.rows {
            let off = row * a.h;
            let src: Vec<f32> = if let Some(ref mut r) = res {
                for i in 0..a.h {
                    r[off + i] += x[off + i];
                }
                r[off..off + a.h].to_vec()
            } else {
                x[off..off + a.h].to_vec()
            };
            let ss: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = 1.0 / ((ss / a.h as f64) as f32 + a.eps).sqrt();
            for i in 0..a.h {
                out[off + i] = src[i] * inv * w[i];
            }
        }
        if let (Some(rv), Some(r)) = (a.res, res) {
            self.wr(rv, &r)?;
        }
        self.wr(a.out, &out)
    }

    pub(crate) fn dflash_grouped_conv_impl(&mut self, a: &DFlashConv) -> Result<()> {
        let ng = a.h / a.group_size;
        let x = self.rd(a.x, a.rows * a.h)?;
        let delta = self.rd(a.delta, a.rows * 4 * ng)?;
        let base = self.rd(a.base, 4 * a.h)?;
        let mut out = vec![0.0f32; a.rows * a.h];
        for row in 0..a.rows {
            let pos = row % a.block_size;
            for c in 0..a.h {
                let g = c / a.group_size;
                let b0 = base[(a.side * 2) * a.h + c];
                let b1 = base[(a.side * 2 + 1) * a.h + c];
                let d0 = delta[((row * 2 + a.side) * 2) * ng + g];
                let d1 = delta[((row * 2 + a.side) * 2 + 1) * ng + g];
                let mut y = (b0 + d0) * x[row * a.h + c];
                if pos >= 1 {
                    y += (b1 + d1) * x[(row - 1) * a.h + c];
                }
                out[row * a.h + c] = y;
            }
        }
        self.wr(a.out, &out)
    }

    pub(crate) fn dflash_kv_write_impl(&mut self, a: &DFlashKvWrite) -> Result<()> {
        let kv = self.rd(a.kv, a.rows * 2 * a.n_kv * a.hd)?;
        let kn = self.rd(a.k_norm, a.hd)?;
        let invf = self.rd(a.inv_freq, a.hd / 2)?;
        let mut kc = self.bytes(a.k_cache, a.win * a.n_kv * a.hd * 2)?.to_vec();
        let mut vc = self.bytes(a.v_cache, a.win * a.n_kv * a.hd * 2)?.to_vec();
        for row in 0..a.rows {
            let pos = a.pos0 + row;
            let slot = pos & (a.win - 1);
            for h in 0..a.n_kv {
                let k0 = (row * 2 * a.n_kv + h) * a.hd;
                let v0 = (row * 2 * a.n_kv + a.n_kv + h) * a.hd;
                let mut kvec = kv[k0..k0 + a.hd].to_vec();
                head_norm_rope(&mut kvec, &kn, &invf, pos, a.eps);
                let dst = (slot * a.n_kv + h) * a.hd;
                for j in 0..a.hd {
                    let b = f32_to_f16(kvec[j]).to_le_bytes();
                    kc[(dst + j) * 2] = b[0];
                    kc[(dst + j) * 2 + 1] = b[1];
                    let vb = f32_to_f16(kv[v0 + j]).to_le_bytes();
                    vc[(dst + j) * 2] = vb[0];
                    vc[(dst + j) * 2 + 1] = vb[1];
                }
            }
        }
        crate::Backend::upload(self, a.k_cache, &kc)?;
        crate::Backend::upload(self, a.v_cache, &vc)
    }

    pub(crate) fn dflash_qkv_prep_impl(&mut self, a: &DFlashQkvPrep) -> Result<()> {
        let tot_h = a.n_head + 2 * a.n_kv;
        let qkv = self.rd(a.qkv, a.rows * tot_h * a.hd)?;
        let qn = self.rd(a.q_norm, a.hd)?;
        let kn = self.rd(a.k_norm, a.hd)?;
        let invf = self.rd(a.inv_freq, a.hd / 2)?;
        let mut qo = vec![0.0f32; a.rows * a.n_head * a.hd];
        let mut ko = vec![0.0f32; a.rows * a.n_kv * a.hd];
        let mut vo = vec![0.0f32; a.rows * a.n_kv * a.hd];
        for row in 0..a.rows {
            let pos = a.pos0 + row;
            for h in 0..a.n_head {
                let s = (row * tot_h + h) * a.hd;
                let mut v = qkv[s..s + a.hd].to_vec();
                head_norm_rope(&mut v, &qn, &invf, pos, a.eps);
                qo[(row * a.n_head + h) * a.hd..][..a.hd].copy_from_slice(&v);
            }
            for h in 0..a.n_kv {
                let sk = (row * tot_h + a.n_head + h) * a.hd;
                let sv = (row * tot_h + a.n_head + a.n_kv + h) * a.hd;
                let mut k = qkv[sk..sk + a.hd].to_vec();
                head_norm_rope(&mut k, &kn, &invf, pos, a.eps);
                ko[(row * a.n_kv + h) * a.hd..][..a.hd].copy_from_slice(&k);
                vo[(row * a.n_kv + h) * a.hd..][..a.hd].copy_from_slice(&qkv[sv..sv + a.hd]);
            }
        }
        self.wr(a.q_out, &qo)?;
        self.wr(a.k_out, &ko)?;
        self.wr(a.v_out, &vo)
    }

    pub(crate) fn dflash_attn_impl(&mut self, a: &DFlashAttn) -> Result<()> {
        let q = self.rd(a.q, a.rows * a.n_head * a.hd)?;
        let kb = self.rd(a.k_blk, a.rows * a.n_kv * a.hd)?;
        let vb = self.rd(a.v_blk, a.rows * a.n_kv * a.hd)?;
        let kc_b = self.bytes(a.k_cache, a.win * a.n_kv * a.hd * 2)?.to_vec();
        let vc_b = self.bytes(a.v_cache, a.win * a.n_kv * a.hd * 2)?.to_vec();
        let rd_f16 = |buf: &[u8], idx: usize| f16_to_f32(u16::from_le_bytes([buf[idx * 2], buf[idx * 2 + 1]]));
        let grp = a.n_head / a.n_kv;
        let mut out = vec![0.0f32; a.rows * a.n_head * a.hd];
        for row in 0..a.rows {
            let p_start = (a.ctx_len + row + 1).saturating_sub(a.win);
            for qh in 0..a.n_head {
                let kvh = qh / grp;
                let qv = &q[(row * a.n_head + qh) * a.hd..][..a.hd];
                let mut scores = Vec::with_capacity((a.ctx_len - p_start) + row + 1);
                for p in p_start..a.ctx_len {
                    let slot = p & (a.win - 1);
                    let base = (slot * a.n_kv + kvh) * a.hd;
                    let mut d = 0.0f64;
                    for j in 0..a.hd {
                        d += qv[j] as f64 * rd_f16(&kc_b, base + j) as f64;
                    }
                    scores.push((d as f32) * a.scale);
                }
                for b in 0..=row {
                    let kv = &kb[(b * a.n_kv + kvh) * a.hd..][..a.hd];
                    let d: f64 = qv.iter().zip(kv).map(|(&x, &y)| x as f64 * y as f64).sum();
                    scores.push((d as f32) * a.scale);
                }
                let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let inv_l = 1.0 / exps.iter().sum::<f32>();
                let dst = &mut out[(row * a.n_head + qh) * a.hd..][..a.hd];
                let mut si = 0;
                for p in p_start..a.ctx_len {
                    let w = exps[si] * inv_l;
                    si += 1;
                    let slot = p & (a.win - 1);
                    let base = (slot * a.n_kv + kvh) * a.hd;
                    for j in 0..a.hd {
                        dst[j] += w * rd_f16(&vc_b, base + j);
                    }
                }
                for b in 0..=row {
                    let w = exps[si] * inv_l;
                    si += 1;
                    let vv = &vb[(b * a.n_kv + kvh) * a.hd..][..a.hd];
                    for j in 0..a.hd {
                        dst[j] += w * vv[j];
                    }
                }
            }
        }
        self.wr(a.out, &out)
    }

    pub(crate) fn dflash_topk16_part_impl(&mut self, a: &DFlashTopk16) -> Result<()> {
        let logits = self.rd(a.logits, a.rows * a.vocab)?;
        let chunk = a.vocab.div_ceil(a.n_ctas);
        let mut vals = vec![f32::NEG_INFINITY; a.rows * a.n_ctas * 16];
        let mut ids = vec![u32::MAX; a.rows * a.n_ctas * 16];
        for row in 0..a.rows {
            let r = &logits[row * a.vocab..(row + 1) * a.vocab];
            for cta in 0..a.n_ctas {
                let s0 = cta * chunk;
                let s1 = (s0 + chunk).min(a.vocab);
                let mut top: Vec<(f32, u32)> = (s0..s1).map(|i| (r[i], i as u32)).collect();
                top.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                top.truncate(16);
                let base = (row * a.n_ctas + cta) * 16;
                for (k, &(v, i)) in top.iter().enumerate() {
                    vals[base + k] = v;
                    ids[base + k] = i;
                }
            }
        }
        self.wr(a.vals, &vals)?;
        self.wr_u32(a.ids, &ids)
    }

    pub(crate) fn dflash_cap_feat_impl(&mut self, a: &DFlashCapFeat) -> Result<()> {
        if a.rows == 0 || a.width == 0 {
            return Ok(());
        }
        let src = self.rd(a.src, a.rows * a.width)?;
        for r in 0..a.rows {
            let dst_v = a.dst.add_f32((r * a.n_feat + a.feat_idx) * a.width);
            self.wr(dst_v, &src[r * a.width..(r + 1) * a.width])?;
        }
        Ok(())
    }
}
