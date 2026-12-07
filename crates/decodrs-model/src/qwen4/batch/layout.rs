//! Where every piece of a sequence's cache lives (spec sections 6, 7, 9).
//!
//! # Decision
//!
//! The blocks are cut into two **parts** at `split` (24 on the real model:
//! blocks 0-23 and 24-47, one card each on a two-card backend). Each part
//! has its own pool of fixed-size **units**; unit `u` exists in both pools,
//! so one id names "unit `u` of part 0 and unit `u` of part 1" and the
//! scheduler sees one pool of units of twice the size.
//!
//! * A **page** (the unit of sharing) is one unit: `page_rows` positions of
//!   the K/V rows and the raw and pooled indexer keys of every attention
//!   block of the part (6 on the real model: 256 x 6 x 2,368 B = 3.5 MiB per
//!   part). These rows are prefix-pure (spec 7), so pages are shared by
//!   reference between sequences with a common prefix. `page_rows` is a
//!   multiple of the pool ratio: a page never splits a pool.
//! * A **state slot** (the unit of checkpointing) holds what cannot be
//!   shared: each GDN block's recurrent state and conv history and the
//!   n-gram block's conv history, first fit into units (18 units per part on
//!   the real model, 118 MB per live sequence or checkpoint).
//!
//! The scheduler places checkpoints where requests branch and copies state
//! slots on a fork (the Inkling contract, unchanged).

use super::super::hparams::Qwen4Hparams;

/// Where one block's cache or state lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockPlace {
    /// Byte offsets inside a page unit of the block's part.
    Attn { part: usize, k_off: usize, v_off: usize, raw_off: usize, pooled_off: usize },
    /// `(unit within the state slot, byte offset)` of the recurrent state and the conv history.
    Gdn { part: usize, s_at: (usize, usize), conv_at: (usize, usize) },
}

/// The geometry of the pools and of a state slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4Layout {
    pub n_ctx: usize,
    pub page_rows: usize,
    pub max_rows: usize,
    pub max_seq_rows: usize,
    pub max_seqs: usize,
    /// First block of part 1 (`n_layer`: everything in part 0).
    pub split: usize,
    /// Parts in use: 2 for a split model, 1 when one device holds it all.
    pub parts: usize,
    pub unit_bytes: usize,
    pub units_per_slot: usize,
    /// Units in each part's pool.
    pub n_units: usize,
    /// Page-table entries per sequence.
    pub table_len: usize,
    pub blocks: Vec<BlockPlace>,
    /// `(part, unit, offset)` of the n-gram conv history.
    pub ple_at: Option<(usize, usize, usize)>,
    /// Planar Q4_0 K/V rows (`144 B` per 256-dim head) instead of FP16 (`512 B`).
    pub kv_q4: bool,
}

/// Bytes of the cache of one attention block per page: K, V, raw keys, pooled keys.
fn attn_parts(hp: &Qwen4Hparams, il: usize, page_rows: usize, kv_q4: bool) -> [usize; 4] {
    let kv = if kv_q4 {
        page_rows * hp.n_head_kv * decodrs_gpu::q4::Q4_KV_HEAD_BYTES
    } else {
        page_rows * hp.n_head_kv * hp.head_dim * 2
    };
    let r = hp.compress[il];
    let (raw, pooled) = if r > 0 { (page_rows * hp.idx_head_dim * 2, page_rows / r * hp.idx_head_dim * 2) } else { (0, 0) };
    [kv, kv, raw, pooled]
}

impl Q4Layout {
    /// `budget_bytes` for pages and state slots of **one** part (each part's
    /// pool gets this much).
    #[allow(clippy::too_many_arguments)]
    pub fn new(hp: &Qwen4Hparams, split: usize, n_ctx: usize, page_rows: usize, max_rows: usize, max_seq_rows: usize, max_seqs: usize, budget_bytes: usize) -> Result<Self, String> {
        Self::new_with_kv(hp, split, n_ctx, page_rows, max_rows, max_seq_rows, max_seqs, budget_bytes, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_kv(
        hp: &Qwen4Hparams,
        split: usize,
        n_ctx: usize,
        page_rows: usize,
        max_rows: usize,
        max_seq_rows: usize,
        max_seqs: usize,
        budget_bytes: usize,
        kv_q4: bool,
    ) -> Result<Self, String> {
        if kv_q4 && hp.head_dim != 256 {
            return Err(format!("qwen4 batch: q4_0 KV requires head_dim 256 (got {})", hp.head_dim));
        }
        if page_rows == 0 || max_rows == 0 || max_seq_rows == 0 || max_seqs == 0 || n_ctx == 0 || split > hp.n_layer {
            return Err("qwen4 batch: page_rows, rows, sequences, context must be at least 1 and the split a block".into());
        }
        let r = hp.kpool();
        if r > 0 && page_rows % r != 0 {
            return Err(format!("qwen4 batch: page_rows {page_rows} not a multiple of the pool ratio {r}"));
        }
        let part_of = |il: usize| (il >= split) as usize;
        // pages: every attention block of a part, side by side
        let mut used = [0usize; 2];
        let mut blocks = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            if hp.recurrent[il] {
                blocks.push(BlockPlace::Gdn { part: part_of(il), s_at: (0, 0), conv_at: (0, 0) });
                continue;
            }
            let p = part_of(il);
            let [k, v, raw, pooled] = attn_parts(hp, il, page_rows, kv_q4);
            let at = used[p];
            used[p] += k + v + raw + pooled;
            blocks.push(BlockPlace::Attn { part: p, k_off: at, v_off: at + k, raw_off: at + k + v, pooled_off: at + k + v + raw });
        }
        let has_gdn = hp.recurrent.iter().any(|&r| r);
        let (d, c) = (hp.gdn_head_dim(), hp.gdn_conv_dim());
        let s_bytes = if has_gdn { hp.gdn_v_heads() * d * d * 4 } else { 0 };
        let conv_bytes = if has_gdn { (hp.ssm_d_conv - 1) * c * 4 } else { 0 };
        let ple_bytes = hp.ple.as_ref().map_or(0, |p| p.conv_hist() * hp.hc_dim() * 4);
        let unit_bytes = used.into_iter().chain([s_bytes, conv_bytes, ple_bytes]).max().unwrap_or(0).max(256).next_multiple_of(256);
        // state pieces, first fit per part
        let mut at = [(0usize, 0usize); 2];
        let mut fit = |p: usize, bytes: usize| {
            let (u, off) = &mut at[p];
            let a = bytes.next_multiple_of(256);
            if *off + a > unit_bytes {
                (*u, *off) = (*u + 1, 0);
            }
            *off += a;
            (*u, *off - a)
        };
        for (il, b) in blocks.iter_mut().enumerate() {
            if let BlockPlace::Gdn { part, s_at, conv_at } = b {
                *s_at = fit(*part, s_bytes);
                *conv_at = fit(*part, conv_bytes);
                debug_assert_eq!(*part, part_of(il));
            }
        }
        let ple_at = hp.ple.as_ref().map(|p| {
            let part = part_of(p.layer);
            let (u, off) = fit(part, ple_bytes);
            (part, u, off)
        });
        let units_per_slot = (0..2).map(|p| at[p].0 + (at[p].1 > 0) as usize).max().unwrap_or(0).max(1);
        let parts = if split >= hp.n_layer { 1 } else { 2 };
        let n_units = budget_bytes / unit_bytes;
        if n_units < units_per_slot + 1 {
            return Err(format!("qwen4 batch: {budget_bytes} bytes per part hold no sequence (unit {unit_bytes} bytes, state slot {units_per_slot} units)"));
        }
        Ok(Q4Layout { n_ctx, page_rows, max_rows, max_seq_rows, max_seqs, split, parts, unit_bytes, units_per_slot, n_units, table_len: n_ctx.div_ceil(page_rows), blocks, ple_at, kv_q4 })
    }

    pub fn part_of(&self, il: usize) -> usize {
        (il >= self.split) as usize
    }

    /// A state slot in every part.
    pub fn state_bytes(&self) -> usize {
        self.parts * self.units_per_slot * self.unit_bytes
    }

    /// A page in both parts.
    pub fn page_bytes(&self) -> usize {
        self.parts * self.unit_bytes
    }

    /// Both pools.
    pub fn budget_bytes(&self) -> usize {
        self.parts * self.n_units * self.unit_bytes
    }

    /// u32 words of a pass's row table (see `memory.rs`).
    pub fn meta_words(&self) -> usize {
        let (r, s) = (self.max_rows, self.max_seqs);
        2 * r + 2 * s + s * self.table_len + self.units_per_slot * s
    }
}
