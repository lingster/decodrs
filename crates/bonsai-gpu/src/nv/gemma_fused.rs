//! Launch logic of the fused gemma4 glue kernels (`kernels/gemma_fused.ptx`).

use super::{Arg, NvBackend};
use crate::{AttnPrepArgs, Error, Result, View};

impl NvBackend {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_add_norm_impl(&mut self, t: View, post: View, x: View, s: f32, next: Option<(View, View)>, n_tok: usize, dim: usize, eps: f32) -> Result<()> {
        if n_tok == 0 || dim == 0 {
            return Ok(());
        }
        let n = n_tok * dim;
        let (pt, px, pw1) = (self.ptr_f32(t, n)?, self.ptr_f32(x, n)?, self.ptr_f32(post, dim)?);
        let (pw2, ph) = match next {
            Some((w, h)) => (self.ptr_f32(w, dim)?, self.ptr_f32(h, n)?),
            None => (0, 0),
        };
        // the block size `norm` uses for this width: same summation order
        let block = if dim <= 512 { 32 } else if dim <= 2048 { 256 } else { 1024 };
        self.launch("g4_tail", (n_tok as u32, 1), block, 0, &[Arg::Ptr(pt), Arg::Ptr(px), Arg::Ptr(ph), Arg::Ptr(pw1), Arg::Ptr(pw2), Arg::U32(dim as u32), Arg::F32(eps), Arg::F32(s)])
    }

    pub(crate) fn attn_prep_impl(&mut self, a: &AttnPrepArgs) -> Result<()> {
        let (n, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if n == 0 {
            return Ok(());
        }
        if nh == 0 || nkv == 0 || hd == 0 || a.n_rot % 2 != 0 || a.n_rot > hd {
            return Err(Error::Shape("attn_prep: need heads, n_rot even and <= hd".into()));
        }
        if a.k_dst.off % 2 != 0 || a.v_dst.off % 2 != 0 {
            return Err(Error::Shape("attn_prep: unaligned f16 destination".into()));
        }
        let pq = self.ptr_f32(a.q, n * nh * hd)?;
        let pk = self.ptr_f32(a.k, n * nkv * hd)?;
        let pv = if a.v_from_k { pk } else { self.ptr_f32(a.v, n * nkv * hd)? };
        let (pqw, pkw) = (self.ptr_f32(a.q_norm, hd)?, self.ptr_f32(a.k_norm, hd)?);
        let pcs = self.ptr_f32(a.cs, n * a.n_rot)?;
        let pkd = self.ptr(a.k_dst, n * nkv * hd * 2)?;
        let pvd = self.ptr(a.v_dst, n * nkv * hd * 2)?;
        self.launch(
            "g4_attn_prep",
            ((nh + 2 * nkv) as u32, n as u32),
            32,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(pqw),
                Arg::Ptr(pkw),
                Arg::Ptr(pcs),
                Arg::Ptr(pkd),
                Arg::Ptr(pvd),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::U32(hd as u32),
                Arg::U32(a.n_rot as u32),
                Arg::F32(a.eps),
            ],
        )
    }

    pub(crate) fn geglu_rows_impl(&mut self, gu: View, y: View, n_tok: usize, dim: usize) -> Result<()> {
        let n = n_tok * dim;
        if n == 0 {
            return Ok(());
        }
        if 2 * n > u32::MAX as usize {
            return Err(Error::Shape("geglu_rows: too many elements".into()));
        }
        let args = [Arg::Ptr(self.ptr_f32(gu, 2 * n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n_tok as u32), Arg::U32(dim as u32)];
        self.launch_1d("g4_geglu_rows", n, 256, &args)
    }

    pub(crate) fn round_q8_impl(&mut self, x: View, n: usize, block: usize) -> Result<()> {
        if block == 0 || n % block != 0 || block % 32 != 0 {
            return Err(Error::Shape("round_q8: n must be a multiple of the block, the block a multiple of 32".into()));
        }
        let px = self.ptr_f32(x, n)?;
        self.launch("g4_round_q8", ((n / block) as u32, 1), 32, 0, &[Arg::Ptr(px), Arg::U32(block as u32)])
    }
}
