//! Attention and gated-delta-net launch logic.
use super::{Arg, NvBackend};
use crate::{AttnArgs, Error, GdnArgs, Result};

impl NvBackend {
    pub(crate) fn attention_impl(&mut self, a: &AttnArgs) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if nt == 0 {
            return Ok(());
        }
        if nkv == 0 || nh % nkv != 0 || a.n_kv < nt || hd > 256 || hd == 0 {
            return Err(Error::Shape("attention: need n_head % n_head_kv == 0, n_kv >= n_tok, hd <= 256".into()));
        }
        if a.k_cache.off % 2 != 0 || a.v_cache.off % 2 != 0 {
            return Err(Error::Shape("attention: unaligned f16 cache view".into()));
        }
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        // Split the key range so that a single decode token still fills the
        // card (6 resident 256-thread CTAs per SM), but never below 64 keys
        // per split.
        let want = (6 * self.info.sm_count as usize).div_ceil(nh * nt);
        let nsplit = want.clamp(1, (a.n_kv / 64).max(1));
        let klen = a.n_kv.div_ceil(nsplit).div_ceil(8) * 8;
        let rec = hd + 2;
        let part = self.scratch("attn_part", nt * nh * nsplit * rec * 4)?;
        let pp = self.ptr(part.into(), nt * nh * nsplit * rec * 4)?;
        self.launch(
            "attention",
            ((nh * nsplit) as u32, nt as u32),
            256,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(pp),
                Arg::U32(nt as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::U32(hd as u32),
                Arg::F32(a.scale),
                Arg::U32(nsplit as u32),
                Arg::U32(klen as u32),
            ],
        )?;
        self.launch(
            "attn_merge",
            (nh as u32, nt as u32),
            256,
            0,
            &[Arg::Ptr(pp), Arg::Ptr(po), Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::U32(nsplit as u32)],
        )
    }

    pub(crate) fn gdn_delta_impl(&mut self, a: &GdnArgs) -> Result<()> {
        let (nt, hk, hv, s) = (a.n_tok, a.hk, a.hv, a.s);
        if nt == 0 {
            return Ok(());
        }
        if !s.is_power_of_two() || !(32..=128).contains(&s) || hk == 0 || hv == 0 {
            return Err(Error::Shape("gdn_delta: head dim must be 32, 64 or 128".into()));
        }
        let w = 2 * hk * s + hv * s;
        let args = [
            Arg::Ptr(self.ptr_f32(a.qkv, nt * w)?),
            Arg::Ptr(self.ptr_f32(a.alpha, nt * hv)?),
            Arg::Ptr(self.ptr_f32(a.beta, nt * hv)?),
            Arg::Ptr(self.ptr_f32(a.dt_bias, hv)?),
            Arg::Ptr(self.ptr_f32(a.a, hv)?),
            Arg::Ptr(self.ptr_f32(a.state, hv * s * s)?),
            Arg::Ptr(self.ptr_f32(a.out, nt * hv * s)?),
            Arg::U32(nt as u32),
            Arg::U32(hk as u32),
            Arg::U32(hv as u32),
            Arg::U32(s as u32),
            Arg::F32(a.eps),
            Arg::F32(1.0 / (s as f32).sqrt()),
        ];
        // state [s][s+1] (padded rows) + raw k [s] + raw q [s] + 4 warps x 3 partial sums
        let smem = (s * (s + 1) * 4 + 8 * s + 48) as u32;
        if !self.gdn_smem_set {
            // 66 KiB for s = 128: above the 48 KiB default, needs the opt-in
            self.set_max_smem("gdn_delta", (128 * 129 * 4 + 8 * 128 + 48) as u32)?;
            self.gdn_smem_set = true;
        }
        self.launch("gdn_delta", (hv as u32, 1), s as u32, smem, &args)
    }
}
