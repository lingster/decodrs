//! Multi-sequence serving: attention over a key/value cache held in pages
//! (`kernels/attn2_pg.ptx`, `kernels/attn_mma_pg.ptx`: the decode and the
//! prefill kernels with one page-table look-up per block of keys).

use super::{Arg, NvBackend};
use crate::{attention_paged_gather, AttnArgs, Error, PagedKv, Result};

impl NvBackend {
    pub(crate) fn attention_paged_impl(&mut self, a: &AttnArgs, pg: &PagedKv, decode: bool) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if nt == 0 {
            return Ok(());
        }
        if nkv == 0 || nh % nkv != 0 || a.n_kv < nt || hd > 256 || hd == 0 {
            return Err(Error::Shape("attention_paged: need n_head % n_head_kv == 0, n_kv >= n_tok, hd <= 256".into()));
        }
        if !pg.page_rows.is_power_of_two() || pg.page_rows < 16 {
            return Err(Error::Shape("attention_paged: a page holds a power of two of rows, at least 16".into()));
        }
        let shift = pg.page_rows.trailing_zeros();
        let n_pages = a.n_kv.div_ceil(pg.page_rows);
        let ptbl = self.ptr(pg.table, n_pages * 8)?;
        let pool = self.ptr(pg.pool, 0)?;
        let (pk, pv) = (pool + pg.k_off as u64, pool + pg.v_off as u64);
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        if !decode {
            return match self.mma_paged(a, pq, po, pk, pv, ptbl, shift)? {
                true => Ok(()),
                false => attention_paged_gather(self, a, pg, false),
            };
        }
        if nt > 2 {
            return Err(Error::Shape("attention_paged: a decode entry has one or two rows".into()));
        }
        if self.attn_geometry(1, a.n_kv, nh, nkv).0 != "attention_g" {
            return attention_paged_gather(self, a, pg, true);
        }
        // two queries share a launch only where their one-query key splits agree
        let g0 = self.attn_geometry(1, a.n_kv + 1 - nt, nh, nkv);
        let g1 = self.attn_geometry(1, a.n_kv, nh, nkv);
        let runs: Vec<(usize, usize, usize)> = if g0 == g1 { vec![(0, nt, a.n_kv)] } else { (0..nt).map(|t| (t, 1, a.n_kv + 1 - nt + t)).collect() };
        let rec = hd + 2;
        for (t0, n, n_kv) in runs {
            let (_, units, nsplit, klen) = self.attn_geometry(1, n_kv, nh, nkv);
            let part = self.scratch("attn_part", nt * nh * nsplit * rec * 4)?;
            let pp = self.ptr(part.into(), nt * nh * nsplit * rec * 4)?;
            let (q, o) = (pq + (t0 * nh * hd * 4) as u64, po + (t0 * nh * hd * 4) as u64);
            self.launch(
                "attention_g2_pg",
                ((units * nsplit) as u32, 1),
                256,
                0,
                &[
                    Arg::Ptr(q),
                    Arg::Ptr(pk),
                    Arg::Ptr(pv),
                    Arg::Ptr(pp),
                    Arg::U32(n as u32),
                    Arg::U32(n_kv as u32),
                    Arg::U32(nh as u32),
                    Arg::U32(nkv as u32),
                    Arg::U32(hd as u32),
                    Arg::F32(a.scale),
                    Arg::U32(nsplit as u32),
                    Arg::U32(klen as u32),
                    Arg::Ptr(ptbl),
                    Arg::U32(shift),
                ],
            )?;
            self.launch("attn_merge", (nh as u32, n as u32), 256, 0, &[Arg::Ptr(pp), Arg::Ptr(o), Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::U32(nsplit as u32)])?;
        }
        Ok(())
    }

    /// `attn_mma_pg` at any row count. `Ok(false)`: not a shape it takes.
    #[allow(clippy::too_many_arguments)]
    fn mma_paged(&mut self, a: &AttnArgs, pq: u64, po: u64, pk: u64, pv: u64, ptbl: u64, shift: u32) -> Result<bool> {
        const QBYTES: usize = 49152;
        const ENTRY: usize = 16896;
        const NRING: usize = 3;
        const NCOP: usize = 4;
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        let smem = (QBYTES + NRING * ENTRY + 16) as u32;
        if hd != 256 || self.attn_ungrouped || pk % 16 != 0 || pv % 16 != 0 || smem > self.info.max_smem_optin {
            return Ok(false);
        }
        if !self.attn_mma_pg_smem_set {
            self.set_max_smem("attn_mma_pg", smem)?;
            self.attn_mma_pg_smem_set = true;
        }
        let rows = nt * (nh / nkv);
        let warps = if self.attn_tune_warps != 0 { self.attn_tune_warps } else { (rows * nkv).div_ceil(16 * self.info.sm_count as usize).clamp(1, 6) };
        let tiles = rows.div_ceil(16 * warps);
        self.launch(
            "attn_mma_pg",
            (tiles as u32, nkv as u32),
            32 * (warps + NCOP) as u32,
            smem,
            &[Arg::Ptr(pq), Arg::Ptr(pk), Arg::Ptr(pv), Arg::Ptr(po), Arg::U32(nt as u32), Arg::U32(a.n_kv as u32), Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::F32(a.scale), Arg::Ptr(ptbl), Arg::U32(shift)],
        )?;
        Ok(true)
    }
}
