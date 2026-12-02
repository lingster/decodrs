//! Attention and gated-delta-net launch logic.
use super::{Arg, NvBackend};
use crate::{AttnArgs, Error, GdnArgs, Result};

/// Most query heads per KV head the K/V-sharing kernel `attention_g` is
/// unrolled for (`GMAX` in `kernels/attn.ptx`); wider groups use `attention`.
const ATTN_GMAX: usize = 6;

/// `attention_g512` (`kernels/attn_g512.ptx`): most query heads per KV head,
/// its dynamic shared memory (q[16][512] | partial[16][16][33] | p | f, f32)
/// and the fewest keys a key split is given.
const ATTN_G512_GMAX: usize = 16;
const ATTN_G512_SMEM: u32 = 67648;
const ATTN_G512_MIN_KEYS: usize = 16;

impl NvBackend {
    /// Bench / test only: force the one-CTA-per-head `attention` kernel even
    /// where `attention_g` applies.
    pub fn set_attention_ungrouped(&mut self, on: bool) {
        self.attn_ungrouped = on;
    }

    /// Kernel and key split of an attention launch: `(kernel, CTAs per
    /// split, nsplit, klen)`. The split decides the order in which a query's
    /// keys are summed, so two launches agree bit for bit only if it is the
    /// same (the two-query kernel of the decode pass relies on this).
    pub(crate) fn attn_geometry(&self, nt: usize, n_kv: usize, nh: usize, nkv: usize) -> (&'static str, usize, usize, usize) {
        let group = nh / nkv;
        let grouped = group <= ATTN_GMAX && !self.attn_ungrouped;
        let (kernel, units, resident, min_keys) = if grouped { ("attention_g", nkv, 4, 32) } else { ("attention", nh, 6, 64) };
        let want = (resident * self.info.sm_count as usize).div_ceil(units * nt);
        let nsplit = want.clamp(1, (n_kv / min_keys).max(1));
        let klen = n_kv.div_ceil(nsplit).div_ceil(8) * 8;
        (kernel, units, nsplit, klen)
    }

    /// The decode pass's attention: one query, or two (`a.n_tok <= 2`), each
    /// bit-identical to a one-query `attention` launch at its position. One
    /// launch of `attention_g2` (same arithmetic as `attention_g` without
    /// its shared-memory bank conflict; for two queries the K/V rows are read
    /// once) when the one-query key split is the same for both positions,
    /// which it is except where it changes (every 32 keys below 2176, every
    /// 544 above); one-query launches of `attention` otherwise.
    pub(crate) fn attention_pair_impl(&mut self, a: &AttnArgs) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if !(1..=2).contains(&nt) || a.n_kv < nt {
            return Err(Error::Shape("attention_pair: one or two query tokens".into()));
        }
        if nkv == 0 || nh % nkv != 0 || hd > 512 || hd == 0 {
            return Err(Error::Shape("attention: need n_head % n_head_kv == 0, hd <= 512".into()));
        }
        let g0 = self.attn_geometry(1, a.n_kv + 1 - nt, nh, nkv);
        let g1 = self.attn_geometry(1, a.n_kv, nh, nkv);
        if g0 != g1 || g1.0 != "attention_g" || self.attn_pair_off || hd > 256 {
            for t in 0..nt {
                let one = AttnArgs { q: a.q.add_f32(t * nh * hd), out: a.out.add_f32(t * nh * hd), n_tok: 1, n_kv: a.n_kv + 1 - nt + t, ..*a };
                self.attention_impl(&one)?;
            }
            return Ok(());
        }
        let (_, units, nsplit, klen) = g1;
        if a.k_cache.off % 2 != 0 || a.v_cache.off % 2 != 0 {
            return Err(Error::Shape("attention: unaligned f16 cache view".into()));
        }
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        let rec = hd + 2;
        let part = self.scratch("attn_part", nt * nh * nsplit * rec * 4)?;
        let pp = self.ptr(part.into(), nt * nh * nsplit * rec * 4)?;
        self.launch(
            "attention_g2",
            ((units * nsplit) as u32, 1),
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
        self.launch("attn_merge", (nh as u32, nt as u32), 256, 0, &[Arg::Ptr(pp), Arg::Ptr(po), Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::U32(nsplit as u32)])
    }

    /// Bench / test only: always run the two queries of `attention_pair` as
    /// two one-query launches.
    pub fn set_attention_pair_off(&mut self, off: bool) {
        self.attn_pair_off = off;
    }

    pub(crate) fn attention_impl(&mut self, a: &AttnArgs) -> Result<()> {
        self.attention_core(a, 0)
    }

    /// `Backend::attention_window`. The one or two queries of a decode pass
    /// (a window that hides nothing is plain attention there) run as plain
    /// attention on a cache view that starts at the query's first visible
    /// key (through the decode kernel `attention_g2` where it applies), so a
    /// windowed decode step costs what an unwindowed one over `window` keys
    /// costs; batches pass the window to the tensor-core kernels (a tile
    /// starts at its first row's first visible key) or, exact, to the
    /// per-query kernels, which start each query's key range at its own.
    pub(crate) fn attention_window_impl(&mut self, a: &AttnArgs, window: usize) -> Result<()> {
        if a.n_kv < a.n_tok {
            return Err(Error::Shape("attention_window: n_kv < n_tok".into()));
        }
        if window == 0 {
            return self.attention_impl(a);
        }
        if a.n_tok > 2 {
            // batches, also while the window hides nothing (see `attention_core`)
            return self.attention_core(a, window);
        }
        if a.n_kv <= window {
            return self.attention_impl(a);
        }
        let w = a.n_head * a.hd;
        let row = a.n_head_kv * a.hd * 2;
        for t in 0..a.n_tok {
            let p = a.n_kv - a.n_tok + t;
            let start = p + 1 - window.min(p + 1);
            let one = AttnArgs {
                q: a.q.add_f32(t * w),
                out: a.out.add_f32(t * w),
                k_cache: crate::View { buf: a.k_cache.buf, off: a.k_cache.off + start * row },
                v_cache: crate::View { buf: a.v_cache.buf, off: a.v_cache.off + start * row },
                n_tok: 1,
                n_kv: p + 1 - start,
                ..*a
            };
            self.attention_pair_impl(&one)?;
        }
        Ok(())
    }

    /// `attention` with an optional sliding window (`window == 0`: none).
    fn attention_core(&mut self, a: &AttnArgs, window: usize) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if nt == 0 {
            return Ok(());
        }
        if nkv == 0 || nh % nkv != 0 || a.n_kv < nt || hd > 512 || hd == 0 {
            return Err(Error::Shape("attention: need n_head % n_head_kv == 0, n_kv >= n_tok, hd <= 512".into()));
        }
        if a.k_cache.off % 2 != 0 || a.v_cache.off % 2 != 0 {
            return Err(Error::Shape("attention: unaligned f16 cache view".into()));
        }
        let windowed = window != 0 && a.n_kv > window;
        // Tensor cores: head dim 256 (`attn_mma`, `attn_mma_win`) and 512
        // (`attn_mma512`). A caller's window is passed on even while it
        // hides nothing (`n_kv <= window`): `attn_mma_win` is then the same
        // arithmetic, bit for bit, as `attn_mma`, in a faster instruction
        // schedule (ptxas loads a block's V fragments ahead of their mma
        // there). Plain `attention` (`window == 0`) keeps `attn_mma`.
        if self.attention_mma(a, window)? || self.attention_mma512(a, window)? {
            return Ok(());
        }
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        // One CTA per (query, head, key split), or per (query, KV head, key
        // split) when the kernel that shares K/V loads between the query
        // heads of a KV head applies. Split the key range so that a single
        // decode token still fills the card, but never below `min_keys`
        // keys per split (each split costs a merge record per head).
        // A query sees at most `window` keys.
        let n_keys = if windowed { window } else { a.n_kv };
        let (kernel, units, nsplit, klen, block, smem) = if hd > 256 && nh / nkv <= ATTN_G512_GMAX && !self.attn_ungrouped {
            // head dims up to 512, up to 16 query heads per KV head (Gemma's
            // full layers: 16 on one): one 512-thread CTA per (query, KV
            // head, split) loads every K/V row once for all of the KV
            // head's query heads; one resident per SM (its shared memory),
            // chunks of 16 keys
            if !self.funcs.contains_key("attention_g512") {
                self.set_max_smem("attention_g512", ATTN_G512_SMEM)?; // once: this also resolves the function
            }
            let want = (self.info.sm_count as usize).div_ceil(nkv * nt);
            let nsplit = want.clamp(1, (n_keys / ATTN_G512_MIN_KEYS).max(1));
            ("attention_g512", nkv, nsplit, n_keys.div_ceil(nsplit).div_ceil(16) * 16, 512, ATTN_G512_SMEM)
        } else if hd > 256 {
            // wider groups: one 512-thread CTA per (query, head, split),
            // 3 resident per SM, chunks of 16 keys
            let want = (3 * self.info.sm_count as usize).div_ceil(nh * nt);
            let nsplit = want.clamp(1, (n_keys / 64).max(1));
            ("attention_h512", nh, nsplit, n_keys.div_ceil(nsplit).div_ceil(16) * 16, 512, 0)
        } else {
            let (kernel, units, nsplit, klen) = self.attn_geometry(nt, n_keys, nh, nkv);
            (kernel, units, nsplit, klen, 256, 0)
        };
        let rec = hd + 2;
        let part = self.scratch("attn_part", nt * nh * nsplit * rec * 4)?;
        let pp = self.ptr(part.into(), nt * nh * nsplit * rec * 4)?;
        self.launch(
            kernel,
            ((units * nsplit) as u32, nt as u32),
            block,
            smem,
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
                Arg::U32(if windowed { window as u32 } else { u32::MAX }),
            ],
        )?;
        self.launch(
            "attn_merge",
            (nh as u32, nt as u32),
            block,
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
        if self.gdn_rows(a)? {
            return Ok(());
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
