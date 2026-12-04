//! The decode rows of [`Qwen3Ops::q3_attention`](crate::q3::Qwen3Ops) on
//! the tensor cores (`kernels/q3_attn_dm.ptx`): keys in chunks of 512
//! absolute positions, q and the probabilities as two f16 parts each; a key
//! chunk that every decode row holds in the same pages (below
//! `Q3Attn::shared_keys`) is read once for groups of 8 rows. The default;
//! the f32 kernel `q3_attn_dec` is selected per backend with
//! [`NvBackend::set_q3_attn_dec`] or for the process with
//! `DECODRS_Q3_ATTN_DEC=old`.

use super::{Arg, NvBackend};
use crate::Result;

/// Keys per chunk of `q3_attn_dm` (records merged by `q3_attn_dec_merge`).
pub(crate) const DM_CHUNK: usize = 512;
/// Decode rows per CTA on shared chunks (16 query vectors: one mma tile).
const DM_GROUP: usize = 8;

/// The process-wide default: the tensor-core kernel unless `DECODRS_Q3_ATTN_DEC=old`.
fn dm_default() -> bool {
    !std::env::var("DECODRS_Q3_ATTN_DEC").is_ok_and(|v| v == "old")
}

/// Calls of at most this many decode rows may take the few-row variant
/// `q3_attn_dmf` (`kernels/q3_attn_dm_body.inc`, FEW).
const FEW_ROWS: usize = 16;
/// Its shared memory per CTA: two K | V buffers, the chunk state, 512 key offsets.
const FEW_SMEM: u32 = 2 * 33280 + 512 * 8;

/// The process-wide default of the few-row variant: on iff `DECODRS_Q3_ATTN_FEW=1`.
fn few_default() -> bool {
    std::env::var("DECODRS_Q3_ATTN_FEW").is_ok_and(|v| v == "1")
}

/// By default (`DECODRS_Q3_ATTN_FEW=1`) the variant serves only launches of
/// at most one CTA per SM: its 70 KB of shared memory let one CTA run on an
/// SM at a time, so a larger grid queues (measured: 16 rows, or 8 rows past
/// a 1000-token prefix, were 2% slower on it; 1-8 rows 4-7% faster).
fn few_fits(ctas: usize, sms: usize) -> bool {
    ctas <= sms
}

/// Pointers and sizes of one launch.
pub(crate) struct DmArgs {
    pub q: u64,
    pub out: u64,
    pub pos: u64,
    pub seq: u64,
    pub kbase: u64,
    pub vbase: u64,
    pub table: u64,
    pub stride: u32,
    pub page_rows: u32,
    pub block_bytes: u64,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub scale: f32,
    /// Decode rows (the first rows of the call, one per sequence).
    pub n_dec: usize,
    /// Largest `pos + 1` of the call.
    pub max_kv: usize,
    /// Leading positions every sequence holds in the same pages.
    pub shared_keys: usize,
}

impl NvBackend {
    /// Decode rows on the tensor cores (`Some(true)`), on the f32 kernel
    /// `q3_attn_dec` (`Some(false)`), or the default (`None`: the tensor
    /// cores unless `DECODRS_Q3_ATTN_DEC=old`). Per backend, for
    /// tests and comparisons.
    pub fn set_q3_attn_dec(&mut self, mma: Option<bool>) {
        self.q3_attn_dm = mma;
    }

    /// Calls of at most 16 decode rows on the variant kernel `q3_attn_dmf`
    /// whatever their grid (`Some(true)`: tests), never (`Some(false)`), or
    /// the default (`None`: with `DECODRS_Q3_ATTN_FEW=1` the launches of at
    /// most one CTA per SM, else off). The same bits either way: the
    /// variant reads the page table once per chunk and overlaps the next
    /// block's K | V copies with the current block's arithmetic.
    pub fn set_q3_attn_few(&mut self, on: Option<bool>) {
        self.q3_attn_few = on;
    }

    /// The kernel for a call of `nd` decode rows in `ctas` CTAs.
    fn dm_entry(&mut self, nd: usize, ctas: usize) -> Result<(&'static str, u32)> {
        let on = match self.q3_attn_few {
            Some(force) => force,
            None => few_default() && few_fits(ctas, self.info.sm_count as usize),
        };
        if nd > FEW_ROWS || !on || FEW_SMEM > self.info.max_smem_optin {
            return Ok(("q3_attn_dm", 0));
        }
        if !self.q3_dmf_smem_set {
            self.set_max_smem("q3_attn_dmf", FEW_SMEM)?;
            self.q3_dmf_smem_set = true;
        }
        self.q3_dmf_calls += 1;
        Ok(("q3_attn_dmf", FEW_SMEM))
    }

    /// Calls that took the few-row variant so far (tests).
    pub fn q3_attn_few_calls(&self) -> u64 {
        self.q3_dmf_calls
    }

    pub(crate) fn dm_enabled(&self) -> bool {
        self.q3_attn_dm.unwrap_or_else(dm_default)
    }

    pub(crate) fn q3_attn_dm(&mut self, a: &DmArgs) -> Result<()> {
        let nd = a.n_dec;
        let maxch = a.max_kv.div_ceil(DM_CHUNK).max(1);
        let nsc = (a.shared_keys / DM_CHUNK).min(maxch);
        let ngroups = nd.div_ceil(DM_GROUP);
        let items = nsc * ngroups + nd * (maxch - nsc);
        let rec = (super::q3::Q3_HD + 4) * 4;
        let part = self.scratch("q3_attn_dec_part", nd * a.n_head * maxch * rec)?;
        let pp = self.ptr(part.into(), nd * a.n_head * maxch * rec)?;
        let (entry, smem) = self.dm_entry(nd, items * a.n_head_kv)?;
        self.launch(
            entry,
            (items as u32, a.n_head_kv as u32),
            128,
            smem,
            &[
                Arg::Ptr(a.q),
                Arg::Ptr(a.out),
                Arg::Ptr(a.pos),
                Arg::Ptr(a.seq),
                Arg::Ptr(a.kbase),
                Arg::Ptr(a.vbase),
                Arg::Ptr(a.table),
                Arg::U32(a.stride),
                Arg::U32(a.page_rows),
                Arg::Ptr(a.block_bytes),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.n_head_kv as u32),
                Arg::F32(a.scale),
                Arg::Ptr(pp),
                Arg::U32(maxch as u32),
                Arg::U32(nd as u32),
                Arg::U32(nsc as u32),
                Arg::U32(ngroups as u32),
            ],
        )?;
        if maxch > 1 {
            // chunks of 512 keys = 16 steps of 32 in the merge kernel's terms
            let ck = (DM_CHUNK / 32) as u32;
            self.launch("q3_attn_dec_merge", (nd as u32, a.n_head as u32), 64, 0, &[Arg::Ptr(a.out), Arg::Ptr(pp), Arg::Ptr(a.pos), Arg::U32(a.n_head as u32), Arg::U32(ck), Arg::U32(maxch as u32)])?;
        }
        Ok(())
    }
}
