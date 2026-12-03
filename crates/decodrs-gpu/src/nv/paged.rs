//! Multi-sequence serving: attention over a key/value cache held in pages
//! (`kernels/attn2_pg.ptx`, `kernels/attn_mma_pg.ptx`: the decode and the
//! prefill kernels with one page-table look-up per block of keys).

use super::{Arg, NvBackend};
use crate::{attention_paged_gather, AttnArgs, Error, PagedKv, Result, SeqKv, ATTN_CHUNK_KEYS};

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

    /// `Backend::attention_shared` on the tensor cores (`attn_mma_pg` in
    /// chunk mode, `attn_merge_ns`). `Ok(false)`: not a shape it takes.
    pub(crate) fn attention_shared_impl(&mut self, a: &AttnArgs, pg: &PagedKv, seqs: &[SeqKv], shared_keys: usize) -> Result<bool> {
        const QBYTES: usize = 49152;
        const ENTRY: usize = 16896;
        const NRING: usize = 3;
        const NCOP: usize = 4;
        const REC: usize = (256 + 2) * 4;
        let (nh, nkv, hd, n) = (a.n_head, a.n_head_kv, a.hd, seqs.len());
        if n == 0 {
            return Ok(true);
        }
        let smem = (QBYTES + NRING * ENTRY + 16) as u32;
        if hd != 256 || nkv == 0 || nh % nkv != 0 || self.attn_ungrouped || smem > self.info.max_smem_optin || !pg.page_rows.is_power_of_two() || pg.page_rows < 16 {
            return Ok(false);
        }
        if shared_keys % ATTN_CHUNK_KEYS != 0 || seqs.iter().any(|s| s.n_kv == 0 || s.n_kv <= shared_keys && shared_keys > 0) {
            return Err(Error::Shape("attention_shared: shared_keys is a multiple of the chunk and below every n_kv".into()));
        }
        let pool = self.ptr(pg.pool, 0)?;
        let (pk, pv) = (pool + pg.k_off as u64, pool + pg.v_off as u64);
        if pk % 16 != 0 || pv % 16 != 0 {
            return Ok(false);
        }
        let shift = pg.page_rows.trailing_zeros();
        let w = nh * hd;
        let pq = self.ptr_f32(a.q, n * w)?;
        let po = self.ptr_f32(a.out, n * w)?;
        let chunks = |n_kv: usize| n_kv.div_ceil(ATTN_CHUNK_KEYS);
        let ns = seqs.iter().map(|s| chunks(s.n_kv)).max().unwrap();
        let part = self.scratch("attn_chunk_part", n * nh * ns * REC)?;
        let pp = self.ptr(part.into(), n * nh * ns * REC)?;
        if !self.attn_mma_ck_smem_set {
            self.set_max_smem("attn_mma_ck", smem)?;
            self.attn_mma_ck_smem_set = true;
        }
        let cb = (ATTN_CHUNK_KEYS / 16) as u32;
        let g = nh / nkv;
        // (queries, records, tokens, n_kv, first chunk, chunks, flat, table)
        let launch = |be: &mut Self, q: u64, rec: u64, ntok: usize, n_kv: usize, c0: usize, nch: usize, flat: bool, tbl: u64| -> Result<()> {
            let rows = ntok * g;
            // 224 registers per thread: eight warps (four compute, four copiers) launch, nine do not
            let warps = rows.div_ceil(16).clamp(1, 4);
            let tiles = rows.div_ceil(16 * warps);
            be.launch(
                "attn_mma_ck",
                ((tiles * nch) as u32, nkv as u32),
                32 * (warps + NCOP) as u32,
                smem,
                &[
                    Arg::Ptr(q),
                    Arg::Ptr(pk),
                    Arg::Ptr(pv),
                    Arg::Ptr(rec),
                    Arg::U32(ntok as u32),
                    Arg::U32(n_kv as u32),
                    Arg::U32(nh as u32),
                    Arg::U32(nkv as u32),
                    Arg::F32(a.scale),
                    Arg::Ptr(tbl),
                    Arg::U32(shift),
                    Arg::U32(cb),
                    Arg::U32(nch as u32),
                    Arg::U32(c0 as u32),
                    Arg::U32(ns as u32),
                    Arg::U32(flat as u32),
                ],
            )
        };
        let tbl = |be: &Self, s: &SeqKv| be.ptr(s.table, s.n_kv.div_ceil(pg.page_rows) * 8);
        // the shared chunks, once for every row
        let sc = if n > 1 { shared_keys / ATTN_CHUNK_KEYS } else { 0 };
        if sc > 0 {
            let t0 = tbl(self, &seqs[0])?;
            launch(self, pq, pp, n, sc * ATTN_CHUNK_KEYS, 0, sc, true, t0)?;
        }
        // every sequence's own chunks, then its merge
        for (i, s) in seqs.iter().enumerate() {
            if s.n_kv <= ATTN_CHUNK_KEYS {
                // a single chunk is never shared: the decode kernel serves it faster
                let one = AttnArgs { q: a.q.add_f32(i * w), out: a.out.add_f32(i * w), n_tok: 1, n_kv: s.n_kv, ..*a };
                self.attention_paged_impl(&one, &PagedKv { table: s.table, ..*pg }, true)?;
                continue;
            }
            let (q, rec, out) = (pq + (i * w * 4) as u64, pp + (i * nh * ns * REC) as u64, po + (i * w * 4) as u64);
            let t = tbl(self, s)?;
            launch(self, q, rec, 1, s.n_kv, sc, chunks(s.n_kv) - sc, false, t)?;
            self.launch("attn_merge_ns", (nh as u32, 1), 256, 0, &[Arg::Ptr(rec), Arg::Ptr(out), Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::U32(chunks(s.n_kv) as u32), Arg::U32(ns as u32)])?;
        }
        Ok(true)
    }
}
