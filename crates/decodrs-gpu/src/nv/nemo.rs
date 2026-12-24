//! NVIDIA launch logic for NemoChonk-Nano-95B-A7B-Preview ops.

use super::{Arg, NvBackend};
use crate::{Error, NemoGdpArgs, NemoIdxSelectArgs, NemoMoeRouteArgs, NemoSparseAttnArgs, Result, View};

impl NvBackend {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_hc_read_norm_impl(
        &mut self,
        streams: View,
        hc_w: View,
        norm_w: View,
        out: View,
        n_tok: usize,
        n_embd: usize,
        n_streams: usize,
        eps: f32,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if n_streams == 0 || n_streams > 16 || n_embd == 0 {
            return Err(Error::Shape("nemo_hc_read_norm: need 1..=16 streams and n_embd > 0".into()));
        }
        let ps = self.ptr_f32(streams, n_tok * n_streams * n_embd)?;
        let ph = self.ptr_f32(hc_w, n_streams)?;
        let pn = self.ptr_f32(norm_w, n_embd)?;
        let po = self.ptr_f32(out, n_tok * n_embd)?;
        if n_streams == 3 && n_embd == 3072 && ps % 16 == 0 && pn % 16 == 0 && po % 16 == 0 {
            return self.launch(
                "nemo_hc_read_norm_3k",
                (n_tok as u32, 1),
                256,
                0,
                &[Arg::Ptr(ps), Arg::Ptr(ph), Arg::Ptr(pn), Arg::Ptr(po), Arg::F32(eps)],
            );
        }
        self.launch(
            "nemo_hc_read_norm",
            (n_tok as u32, 1),
            256,
            0,
            &[
                Arg::Ptr(ps),
                Arg::Ptr(ph),
                Arg::Ptr(pn),
                Arg::Ptr(po),
                Arg::U32(n_embd as u32),
                Arg::U32(n_streams as u32),
                Arg::F32(eps),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_hc_read_norm_dual_impl(
        &mut self,
        streams: View,
        hc_w1: View,
        norm_w1: View,
        out1: View,
        hc_w2: View,
        norm_w2: View,
        out2: View,
        n_tok: usize,
        n_embd: usize,
        n_streams: usize,
        eps: f32,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if n_streams == 3 && n_embd == 3072 {
            let ps = self.ptr_f32(streams, n_tok * n_streams * n_embd)?;
            let ph1 = self.ptr_f32(hc_w1, n_streams)?;
            let pn1 = self.ptr_f32(norm_w1, n_embd)?;
            let po1 = self.ptr_f32(out1, n_tok * n_embd)?;
            let ph2 = self.ptr_f32(hc_w2, n_streams)?;
            let pn2 = self.ptr_f32(norm_w2, n_embd)?;
            let po2 = self.ptr_f32(out2, n_tok * n_embd)?;
            if ps % 16 == 0 && pn1 % 16 == 0 && po1 % 16 == 0 && pn2 % 16 == 0 && po2 % 16 == 0 {
                return self.launch(
                    "nemo_hc_read_norm_dual_3k",
                    (n_tok as u32, 1),
                    256,
                    0,
                    &[
                        Arg::Ptr(ps),
                        Arg::Ptr(ph1),
                        Arg::Ptr(pn1),
                        Arg::Ptr(po1),
                        Arg::Ptr(ph2),
                        Arg::Ptr(pn2),
                        Arg::Ptr(po2),
                        Arg::F32(eps),
                    ],
                );
            }
        }
        self.nemo_hc_read_norm_impl(streams, hc_w1, norm_w1, out1, n_tok, n_embd, n_streams, eps)?;
        self.nemo_hc_read_norm_impl(streams, hc_w2, norm_w2, out2, n_tok, n_embd, n_streams, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_hc_write_impl(
        &mut self,
        streams: View,
        mix: View,
        write_w: View,
        u: View,
        n_tok: usize,
        n_embd: usize,
        n_streams: usize,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if n_streams == 0 || n_streams > 4 || n_embd == 0 {
            return Err(Error::Shape("nemo_hc_write: need 1..=4 streams and n_embd > 0".into()));
        }
        let ps = self.ptr_f32(streams, n_tok * n_streams * n_embd)?;
        let pm = self.ptr_f32(mix, n_streams * n_streams)?;
        let pw = self.ptr_f32(write_w, n_streams)?;
        let pu = self.ptr_f32(u, n_tok * n_embd)?;
        if n_streams == 3 && n_embd % 4 == 0 && ps % 16 == 0 && pu % 16 == 0 {
            return self.launch(
                "nemo_hc_write_3",
                ((n_embd / 4).div_ceil(256) as u32, n_tok as u32),
                256,
                0,
                &[Arg::Ptr(ps), Arg::Ptr(pm), Arg::Ptr(pw), Arg::Ptr(pu), Arg::U32(n_embd as u32)],
            );
        }
        self.launch(
            "nemo_hc_write",
            (n_embd.div_ceil(256) as u32, n_tok as u32),
            256,
            0,
            &[
                Arg::Ptr(ps),
                Arg::Ptr(pm),
                Arg::Ptr(pw),
                Arg::Ptr(pu),
                Arg::U32(n_embd as u32),
                Arg::U32(n_streams as u32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_hc_write_add_impl(
        &mut self,
        streams: View,
        mix: View,
        write_w: View,
        u: View,
        b: View,
        n_tok: usize,
        n_embd: usize,
        n_streams: usize,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if n_streams == 3 && n_embd % 4 == 0 {
            let ps = self.ptr_f32(streams, n_tok * n_streams * n_embd)?;
            let pm = self.ptr_f32(mix, n_streams * n_streams)?;
            let pw = self.ptr_f32(write_w, n_streams)?;
            let pu = self.ptr_f32(u, n_tok * n_embd)?;
            let pb = self.ptr_f32(b, n_tok * n_embd)?;
            if ps % 16 == 0 && pu % 16 == 0 && pb % 16 == 0 {
                return self.launch(
                    "nemo_hc_write_add_3",
                    ((n_embd / 4).div_ceil(256) as u32, n_tok as u32),
                    256,
                    0,
                    &[
                        Arg::Ptr(ps),
                        Arg::Ptr(pm),
                        Arg::Ptr(pw),
                        Arg::Ptr(pu),
                        Arg::Ptr(pb),
                        Arg::U32(n_embd as u32),
                    ],
                );
            }
        }
        crate::Backend::add(self, u, b, u, n_tok * n_embd)?;
        self.nemo_hc_write_impl(streams, mix, write_w, u, n_tok, n_embd, n_streams)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_hc_write_read_norm_impl(
        &mut self,
        streams: View,
        mix: View,
        write_w: View,
        u: View,
        hc_w: View,
        norm_w: View,
        out: View,
        n_tok: usize,
        n_embd: usize,
        n_streams: usize,
        eps: f32,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if n_streams == 3 && n_embd == 3072 {
            let ps = self.ptr_f32(streams, n_tok * n_streams * n_embd)?;
            let pm = self.ptr_f32(mix, n_streams * n_streams)?;
            let pw = self.ptr_f32(write_w, n_streams)?;
            let pu = self.ptr_f32(u, n_tok * n_embd)?;
            let ph = self.ptr_f32(hc_w, n_streams)?;
            let pn = self.ptr_f32(norm_w, n_embd)?;
            let po = self.ptr_f32(out, n_tok * n_embd)?;
            if ps % 16 == 0 && pu % 16 == 0 && pn % 16 == 0 && po % 16 == 0 {
                return self.launch(
                    "nemo_hc_write_read_norm_3k",
                    (n_tok as u32, 1),
                    256,
                    0,
                    &[
                        Arg::Ptr(ps),
                        Arg::Ptr(pm),
                        Arg::Ptr(pw),
                        Arg::Ptr(pu),
                        Arg::Ptr(ph),
                        Arg::Ptr(pn),
                        Arg::Ptr(po),
                        Arg::F32(eps),
                    ],
                );
            }
        }
        self.nemo_hc_write_impl(streams, mix, write_w, u, n_tok, n_embd, n_streams)?;
        self.nemo_hc_read_norm_impl(streams, hc_w, norm_w, out, n_tok, n_embd, n_streams, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_layer_norm_impl(
        &mut self,
        x: View,
        weight: View,
        bias: View,
        out: View,
        n_rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(Error::Shape("nemo_layer_norm: dim must be > 0".into()));
        }
        let px = self.ptr_f32(x, n_rows * dim)?;
        let pw = self.ptr_f32(weight, dim)?;
        let pb = self.ptr_f32(bias, dim)?;
        let po = self.ptr_f32(out, n_rows * dim)?;
        self.launch(
            "nemo_layer_norm",
            (n_rows as u32, 1),
            256,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pw),
                Arg::Ptr(pb),
                Arg::Ptr(po),
                Arg::U32(dim as u32),
                Arg::F32(eps),
            ],
        )
    }

    pub(crate) fn nemo_relu_clamp_sqr_impl(&mut self, x: View, n: usize, cap: f32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let px = self.ptr_f32(x, n)?;
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        self.launch_1d(
            "nemo_relu_clamp_sqr",
            n,
            256,
            &[Arg::Ptr(px), Arg::U32(n as u32), Arg::F32(cap), Arg::F32(inv_cap)],
        )
    }

    pub(crate) fn nemo_linear_q_rcsqr_down_impl(
        &mut self,
        w: &crate::QMat,
        x: View,
        y: View,
        n_rows: usize,
        cap: f32,
    ) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        if n_rows <= super::qmat::MV_FUSED_MAX {
            self.nemo_relu_clamp_sqr_impl(x, n_rows * w.cols, cap)?;
            return self.linear_q_impl(w, x, y, n_rows);
        }
        let px = self.ptr_f32(x, n_rows * w.cols)?;
        let bq = self.scratch("q_act_q", n_rows * w.cols)?;
        let bd = self.scratch("q_act_d", n_rows * w.cols / 8)?;
        let (pq, pd) = (self.ptr(bq.into(), n_rows * w.cols)?, self.ptr(bd.into(), n_rows * w.cols / 8)?);
        let nblk = n_rows * w.cols / 32;
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        self.launch_1d(
            "nemo_q8_act_rcsqr",
            nblk * 32,
            256,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pq),
                Arg::Ptr(pd),
                Arg::U32(nblk as u32),
                Arg::F32(cap),
                Arg::F32(inv_cap),
            ],
        )?;
        let py = self.ptr_f32(y, n_rows * w.rows)?;
        let pairs = super::qmat::Pairs {
            ids: 0,
            n: n_rows,
            xdiv: 1,
            rows: n_rows,
            epi: super::qmat::Epi::None,
            gin: false,
            act: Some((pq, pd)),
        };
        self.q_run(w, x, n_rows, &pairs, py)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_experts_rcsqr_down_impl(
        &mut self,
        w: &crate::QMat,
        x: View,
        ids: View,
        k: usize,
        y: View,
        n_rows: usize,
        cap: f32,
    ) -> Result<()> {
        if n_rows == 0 || k == 0 {
            return Ok(());
        }
        let n = n_rows * k;
        // When n_rows <= MV_FUSED_MAX, q_mv rounds f32 activations in-kernel (no q8_act),
        // so apply in-place relu_clamp_sqr first; for larger batches fuse directly into q8_act.
        if n_rows <= super::qmat::MV_FUSED_MAX {
            self.nemo_relu_clamp_sqr_impl(x, n * w.cols, cap)?;
            return self.linear_q_experts_impl(w, x, true, ids, k, y, n_rows);
        }
        let px = self.ptr_f32(x, n * w.cols)?;
        let bq = self.scratch("q_act_q", n * w.cols)?;
        let bd = self.scratch("q_act_d", n * w.cols / 8)?;
        let (pq, pd) = (self.ptr(bq.into(), n * w.cols)?, self.ptr(bd.into(), n * w.cols / 8)?);
        let nblk = n * w.cols / 32;
        let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
        self.launch_1d(
            "nemo_q8_act_rcsqr",
            nblk * 32,
            256,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pq),
                Arg::Ptr(pd),
                Arg::U32(nblk as u32),
                Arg::F32(cap),
                Arg::F32(inv_cap),
            ],
        )?;
        let pid = self.ptr(ids, n * 4)?;
        let py = self.ptr_f32(y, n * w.rows)?;
        let pairs = super::qmat::Pairs {
            ids: pid,
            n,
            xdiv: 1,
            rows: n_rows,
            epi: super::qmat::Epi::None,
            gin: false,
            act: Some((pq, pd)),
        };
        self.q_run(w, x, n, &pairs, py)
    }

    pub(crate) fn nemo_moe_route_impl(&mut self, a: &NemoMoeRouteArgs) -> Result<()> {
        if a.n_tok == 0 {
            return Ok(());
        }
        if a.n_exp == 0 || a.n_exp > 1024 || a.k == 0 || a.k > 32 || a.k > a.n_exp {
            return Err(Error::Shape(format!(
                "nemo_moe_route: unsupported n_exp={} k={}",
                a.n_exp, a.k
            )));
        }
        let pl = self.ptr_f32(a.logits, a.n_tok * a.n_exp)?;
        let pb = match a.bias {
            Some(b) => self.ptr_f32(b, a.n_exp)?,
            None => 0,
        };
        let pi = self.ptr(a.ids, a.n_tok * a.k * 4)?;
        let pw = self.ptr_f32(a.wts, a.n_tok * a.k)?;
        self.launch(
            "nemo_moe_route",
            (a.n_tok as u32, 1),
            128,
            0,
            &[
                Arg::Ptr(pl),
                Arg::Ptr(pb),
                Arg::Ptr(pi),
                Arg::Ptr(pw),
                Arg::U32(a.n_exp as u32),
                Arg::U32(a.k as u32),
                Arg::F32(a.scale),
                Arg::U32(a.norm as u32),
                Arg::U32(a.bias_on_logits as u32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_moe_combine_impl(
        &mut self,
        exp_y: View,
        wts: View,
        out: View,
        n_tok: usize,
        k: usize,
        dim: usize,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let pe = self.ptr_f32(exp_y, n_tok * k * dim)?;
        let pw = self.ptr_f32(wts, n_tok * k)?;
        let po = self.ptr_f32(out, n_tok * dim)?;
        self.launch(
            "nemo_moe_combine",
            (dim.div_ceil(256) as u32, n_tok as u32),
            256,
            0,
            &[
                Arg::Ptr(pe),
                Arg::Ptr(pw),
                Arg::Ptr(po),
                Arg::U32(k as u32),
                Arg::U32(dim as u32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_moe_combine_norm_impl(
        &mut self,
        exp_y: View,
        wts: View,
        norm_w: View,
        out: View,
        n_tok: usize,
        k: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if dim == 768 && k <= 32 {
            let pe = self.ptr_f32(exp_y, n_tok * k * dim)?;
            let pw = self.ptr_f32(wts, n_tok * k)?;
            let pn = self.ptr_f32(norm_w, dim)?;
            let po = self.ptr_f32(out, n_tok * dim)?;
            return self.launch(
                "nemo_moe_combine_norm_768",
                (n_tok as u32, 1),
                256,
                0,
                &[
                    Arg::Ptr(pe),
                    Arg::Ptr(pw),
                    Arg::Ptr(pn),
                    Arg::Ptr(po),
                    Arg::U32(k as u32),
                    Arg::F32(eps),
                ],
            );
        }
        self.nemo_moe_combine_impl(exp_y, wts, out, n_tok, k, dim)?;
        crate::Backend::norm(self, crate::NormKind::Rms, out, dim, out, n_tok, dim, Some(norm_w), eps)
    }

    pub(crate) fn nemo_gdp_impl(&mut self, a: &NemoGdpArgs) -> Result<()> {
        if a.n_tok == 0 {
            return Ok(());
        }
        if a.d == 0 || a.d > 128 || a.v == 0 || a.v > 64 || a.r == 0 || a.r > 4 || a.h == 0 {
            return Err(Error::Shape(format!(
                "nemo_gdp: need h>0, 1<=d<=128, 1<=v<=64, 1<=r<=4 (got h={} d={} v={} r={})",
                a.h, a.d, a.v, a.r
            )));
        }
        let ch = a.h * a.d * (1 + a.r) + a.h * a.v * a.r;
        let hv = a.h * a.v;
        let pqkv = self.ptr_f32(a.qkv, a.n_tok * ch)?;
        let pgate = self.ptr_f32(a.gate, a.n_tok * hv)?;
        let palpha = self.ptr_f32(a.alpha, a.n_tok * a.h)?;
        let pbeta = self.ptr_f32(a.beta, a.n_tok * a.r * a.h)?;
        let pdt = self.ptr_f32(a.dt_bias, a.h)?;
        let pa = self.ptr_f32(a.a, a.h)?;
        let pn = self.ptr_f32(a.norm, hv)?;
        let pst = self.ptr_f32(a.state, a.h * a.v * a.d)?;
        let po = self.ptr_f32(a.out, a.n_tok * hv)?;
        if a.d == 128 && a.v == 64 && a.r == 3 {
            if a.n_tok == 1 {
                return self.launch(
                    "nemo_gdp_r1",
                    (a.h as u32, 1),
                    512,
                    0,
                    &[
                        Arg::Ptr(pqkv),
                        Arg::Ptr(pgate),
                        Arg::Ptr(palpha),
                        Arg::Ptr(pbeta),
                        Arg::Ptr(pdt),
                        Arg::Ptr(pa),
                        Arg::Ptr(pn),
                        Arg::Ptr(pst),
                        Arg::Ptr(po),
                        Arg::U32(a.h as u32),
                        Arg::F32(a.decay_min),
                        Arg::F32(a.eps_l2),
                        Arg::F32(a.eps_norm),
                        Arg::F32(1.0 / (a.d as f32).sqrt()),
                    ],
                );
            }
            let units = a.n_tok * a.h;
            let kq = self.scratch("nemo_gdp_kq", units * 512 * 4)?;
            let sc = self.scratch("nemo_gdp_sc", units * 4 * 4)?;
            let pkq = self.ptr(kq.into(), units * 512 * 4)?;
            let psc = self.ptr(sc.into(), units * 4 * 4)?;
            self.launch(
                "nemo_gdp_prep",
                (units.div_ceil(8) as u32, 1),
                256,
                0,
                &[
                    Arg::Ptr(pqkv),
                    Arg::Ptr(palpha),
                    Arg::Ptr(pbeta),
                    Arg::Ptr(pdt),
                    Arg::Ptr(pa),
                    Arg::Ptr(pkq),
                    Arg::Ptr(psc),
                    Arg::U32(a.n_tok as u32),
                    Arg::U32(a.h as u32),
                    Arg::F32(a.decay_min),
                    Arg::F32(a.eps_l2),
                ],
            )?;
            self.launch(
                "nemo_gdp_rows",
                ((4 * a.h) as u32, 1),
                128,
                0,
                &[
                    Arg::Ptr(pkq),
                    Arg::Ptr(psc),
                    Arg::Ptr(pqkv),
                    Arg::Ptr(pst),
                    Arg::Ptr(po),
                    Arg::U32(a.n_tok as u32),
                    Arg::U32(a.h as u32),
                    Arg::F32(1.0 / (a.d as f32).sqrt()),
                ],
            )?;
            return self.launch(
                "nemo_gdp_gate_norm",
                (a.h as u32, a.n_tok as u32),
                32,
                0,
                &[
                    Arg::Ptr(po),
                    Arg::Ptr(pgate),
                    Arg::Ptr(pn),
                    Arg::U32(a.h as u32),
                    Arg::F32(a.eps_norm),
                ],
            );
        }
        let smem = ((a.v * (a.d + 1) + a.d + a.r * a.d + 16) * 4) as u32;
        self.launch(
            "nemo_gdp",
            (a.h as u32, 1),
            128,
            smem,
            &[
                Arg::Ptr(pqkv),
                Arg::Ptr(pgate),
                Arg::Ptr(palpha),
                Arg::Ptr(pbeta),
                Arg::Ptr(pdt),
                Arg::Ptr(pa),
                Arg::Ptr(pn),
                Arg::Ptr(pst),
                Arg::Ptr(po),
                Arg::U32(a.n_tok as u32),
                Arg::U32(a.h as u32),
                Arg::U32(a.d as u32),
                Arg::U32(a.v as u32),
                Arg::U32(a.r as u32),
                Arg::F32(a.decay_min),
                Arg::F32(a.eps_l2),
                Arg::F32(a.eps_norm),
                Arg::F32(1.0 / (a.d as f32).sqrt()),
            ],
        )
    }

    pub(crate) fn nemo_idx_select_impl(&mut self, a: &NemoIdxSelectArgs) -> Result<()> {
        if a.n_tok == 0 || a.n_kv <= a.top_k {
            return Ok(());
        }
        if a.idx_h == 0 || a.idx_h > 8 || a.idx_h * a.idx_d > 1024 || a.top_k == 0 {
            return Err(Error::Shape(format!(
                "nemo_idx_select: unsupported idx_h={} idx_d={} top_k={}",
                a.idx_h, a.idx_d, a.top_k
            )));
        }
        let pq = self.ptr_f32(a.q_idx, a.n_tok * a.idx_h * a.idx_d)?;
        let pk = self.ptr_f32(a.k_cache, a.n_kv * a.idx_d)?;
        let pw = self.ptr_f32(a.w_idx, a.n_tok * a.idx_h)?;
        let psel = self.ptr(a.sel, a.n_tok * a.top_k * 4)?;
        let sc_stride = a.n_kv.div_ceil(32) * 32;
        let sc_buf = self.scratch("nemo_idx_sc", a.n_tok * sc_stride * 4)?;
        let psc = self.ptr(sc_buf.into(), a.n_tok * sc_stride * 4)?;
        if a.idx_h == 4 && a.idx_d == 128 && a.n_tok >= 4 {
            self.launch(
                "nemo_idx_score_t16",
                (a.n_kv.div_ceil(32) as u32, a.n_tok.div_ceil(16) as u32),
                128,
                0,
                &[
                    Arg::Ptr(pq),
                    Arg::Ptr(pk),
                    Arg::Ptr(pw),
                    Arg::Ptr(psc),
                    Arg::U32(a.n_tok as u32),
                    Arg::U32(a.n_kv as u32),
                    Arg::U32(a.top_k as u32),
                    Arg::F32(a.w_scale),
                    Arg::U32(sc_stride as u32),
                ],
            )?;
        } else if a.idx_h == 4 && a.idx_d == 128 {
            self.launch(
                "nemo_idx_score_t8",
                (a.n_kv.div_ceil(16) as u32, a.n_tok.div_ceil(8) as u32),
                128,
                0,
                &[
                    Arg::Ptr(pq),
                    Arg::Ptr(pk),
                    Arg::Ptr(pw),
                    Arg::Ptr(psc),
                    Arg::U32(a.n_tok as u32),
                    Arg::U32(a.n_kv as u32),
                    Arg::U32(a.top_k as u32),
                    Arg::F32(a.w_scale),
                    Arg::U32(sc_stride as u32),
                ],
            )?;
        } else {
            self.launch(
                "nemo_idx_score",
                (a.n_kv.div_ceil(128) as u32, a.n_tok as u32),
                128,
                0,
                &[
                    Arg::Ptr(pq),
                    Arg::Ptr(pk),
                    Arg::Ptr(pw),
                    Arg::Ptr(psc),
                    Arg::U32(a.n_tok as u32),
                    Arg::U32(a.n_kv as u32),
                    Arg::U32(a.idx_h as u32),
                    Arg::U32(a.idx_d as u32),
                    Arg::U32(a.top_k as u32),
                    Arg::F32(a.w_scale),
                    Arg::U32(sc_stride as u32),
                ],
            )?;
        }
        self.launch(
            "nemo_idx_topk",
            (a.n_tok as u32, 1),
            512,
            0,
            &[
                Arg::Ptr(psc),
                Arg::U32(sc_stride as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(a.n_tok as u32),
                Arg::U32(a.top_k as u32),
                Arg::Ptr(psel),
            ],
        )
    }

    pub(crate) fn nemo_mqa_sparse_impl(&mut self, a: &NemoSparseAttnArgs) -> Result<()> {
        if a.n_tok == 0 {
            return Ok(());
        }
        if a.hd == 0 || a.hd > 256 || a.n_head == 0 || a.n_kv < a.n_tok {
            return Err(Error::Shape("nemo_mqa_sparse: invalid dimensions".into()));
        }
        if a.k_cache.off % 2 != 0 || a.v_cache.off % 2 != 0 {
            return Err(Error::Shape("nemo_mqa_sparse: unaligned f16 cache".into()));
        }
        let pq = self.ptr_f32(a.q, a.n_tok * a.n_head * a.hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * a.hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * a.hd * 2)?;
        let psel = self.ptr(a.sel, a.n_tok * a.top_k * 4)?;
        let po = self.ptr_f32(a.out, a.n_tok * a.n_head * a.hd)?;
        let max_keys = a.n_kv.min(a.top_k);
        if a.n_head == 16 && a.hd == 256 {
            return self.nemo_mqa_tc_launch(pq, pk, pv, psel, po, a.n_tok, a.n_kv, a.top_k, a.scale, max_keys);
        }
        let want = (6 * self.info.sm_count as usize).div_ceil(a.n_head * a.n_tok);
        let nsplit = want.clamp(1, (max_keys / 64).max(1));
        let klen = max_keys.div_ceil(nsplit).div_ceil(8) * 8;
        let rec = a.hd + 2;
        let part = self.scratch("attn_part", a.n_tok * a.n_head * nsplit * rec * 4)?;
        let pp = self.ptr(part.into(), a.n_tok * a.n_head * nsplit * rec * 4)?;
        self.launch(
            "nemo_mqa_sparse",
            ((a.n_head * nsplit) as u32, a.n_tok as u32),
            256,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(psel),
                Arg::Ptr(pp),
                Arg::U32(a.n_tok as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.hd as u32),
                Arg::U32(a.top_k as u32),
                Arg::F32(a.scale),
                Arg::U32(nsplit as u32),
                Arg::U32(klen as u32),
            ],
        )?;
        self.launch(
            "attn_merge",
            (a.n_head as u32, a.n_tok as u32),
            256,
            0,
            &[
                Arg::Ptr(pp),
                Arg::Ptr(po),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.hd as u32),
                Arg::U32(nsplit as u32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn nemo_mqa_tc_launch(
        &mut self,
        pq: u64,
        pk: u64,
        pv: u64,
        psel: u64,
        po: u64,
        n_tok: usize,
        n_kv: usize,
        top_k: usize,
        scale: f32,
        max_keys: usize,
    ) -> Result<()> {
        // 3 CTAs/SM -> ~246 CTAs saturates 82 SMs; cap splits at max_keys / 32
        let want = (3 * self.info.sm_count as usize).div_ceil(n_tok);
        let nsplit = want.clamp(1, (max_keys / 32).max(1));
        let klen = max_keys.div_ceil(nsplit).div_ceil(16) * 16;
        let pp = if nsplit > 1 {
            let rec = 256 + 2;
            let part = self.scratch("attn_part", n_tok * 16 * nsplit * rec * 4)?;
            self.ptr(part.into(), n_tok * 16 * nsplit * rec * 4)?
        } else {
            0
        };
        self.launch(
            "nemo_mqa_tc",
            (nsplit as u32, n_tok as u32),
            128,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(psel),
                Arg::Ptr(pp),
                Arg::Ptr(po),
                Arg::U32(n_tok as u32),
                Arg::U32(n_kv as u32),
                Arg::U32(top_k as u32),
                Arg::F32(scale),
                Arg::U32(nsplit as u32),
                Arg::U32(klen as u32),
            ],
        )?;
        if nsplit > 1 {
            self.launch(
                "attn_merge",
                (16u32, n_tok as u32),
                256,
                0,
                &[
                    Arg::Ptr(pp),
                    Arg::Ptr(po),
                    Arg::U32(16),
                    Arg::U32(256),
                    Arg::U32(nsplit as u32),
                ],
            )?;
        }
        Ok(())
    }
}
