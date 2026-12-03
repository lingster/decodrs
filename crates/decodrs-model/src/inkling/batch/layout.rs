//! Where every piece of a sequence's cache lives (spec section 7).
//!
//! # Decision
//!
//! One pool of fixed-size **units**. A unit holds `page_rows` positions of
//! the keys and values of `group` cache slots, `group` = the number of
//! full-attention slots (8 on Inkling-2-Mini, so a unit is 256 x 8 x 2 x
//! 2 KiB = 8 MiB).
//!
//! * A **page** (the scheduler's unit of sharing) is one unit: the 8
//!   full-attention slots of `page_rows` positions. Full-attention rows are
//!   prefix-pure (no RoPE, `tau` touches only q), so pages are shared
//!   between sequences by reference, exactly as for a plain attention model.
//! * A **state slot** (the scheduler's unit of checkpointing) holds what a
//!   sequence cannot share: the 40 sliding slots as a ring of `wrap` units
//!   per group of 8 slots (5 x 5 = 25 units: positions `p - 1279 .. p`, the
//!   window of 1024 plus one pass of up to 256 rows), and the conv history
//!   of all 48 slots (3.8 MB, one unit). 26 units = 208 MiB per sequence or
//!   checkpoint, whatever its length.
//!
//! Why not two page pools with old sliding pages released (the spec's
//! sketch): a checkpoint (or a fork point) needs the last 1023 sliding rows
//! anyway, 4 pages of 42 MB, so pinning sliding pages per page boundary
//! costs as much as a ring per checkpoint and gains nothing; and the
//! scheduler (`decodrs-sched`) already places checkpoints where requests
//! branch and copies state slots on a fork. With the ring a sequence's
//! sliding cache is constant-size, full-attention pages cost 32 KiB per
//! position, and the scheduler contract (pages + state slots from one
//! budget) holds unchanged.

use super::super::hparams::InklingHparams;

/// The kind of a cache slot (layer visit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotKind {
    /// Full attention: block `idx` of the sequence's pages.
    Full { idx: usize },
    /// Sliding window: block `idx` of ring group `group`.
    Swa { group: usize, idx: usize },
}

/// Conv parts of a slot, in this order: K, V, attention output, FFN output.
pub const CONV_K: usize = 0;
pub const CONV_V: usize = 1;
pub const CONV_ATTN: usize = 2;
pub const CONV_FFN: usize = 3;

/// The geometry of the pool and of a state slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InkLayout {
    pub n_ctx: usize,
    pub page_rows: usize,
    /// Rows per pass, and per sequence per pass.
    pub max_rows: usize,
    pub max_seq_rows: usize,
    /// Sequences per pass.
    pub max_seqs: usize,
    /// Cache slots per unit (the full-attention slot count).
    pub group: usize,
    pub n_groups: usize,
    /// Ring length of a sliding group, in units.
    pub wrap: usize,
    pub unit_bytes: usize,
    pub units_per_slot: usize,
    pub n_units: usize,
    /// Page-table entries per sequence: `n_ctx / page_rows`, rounded up.
    pub table_len: usize,
    pub kinds: Vec<SlotKind>,
    /// Per slot and conv part: (unit within the state slot, byte offset).
    pub conv_at: Vec<[(usize, usize); 4]>,
    /// Bytes of one K (or V) block of one slot in a unit.
    pub kv_block: usize,
}

impl InkLayout {
    /// `budget_bytes` for pages and state slots together.
    pub fn new(hp: &InklingHparams, n_ctx: usize, page_rows: usize, max_rows: usize, max_seq_rows: usize, max_seqs: usize, budget_bytes: usize) -> Result<Self, String> {
        if page_rows == 0 || max_rows == 0 || max_seq_rows == 0 || max_seqs == 0 || n_ctx == 0 {
            return Err("inkling batch: page_rows, rows, sequences and context must be at least 1".into());
        }
        let n_slot = hp.n_slot();
        let mut kinds = Vec::with_capacity(n_slot);
        let (mut nf, mut ns) = (0, 0);
        for s in 0..n_slot {
            if hp.is_swa(hp.slot_phys(s)) {
                kinds.push(SlotKind::Swa { group: ns, idx: 0 });
                ns += 1;
            } else {
                kinds.push(SlotKind::Full { idx: nf });
                nf += 1;
            }
        }
        let group = nf.max(1);
        for k in kinds.iter_mut() {
            if let SlotKind::Swa { group: g, idx } = k {
                (*g, *idx) = (*g / group, *g % group);
            }
        }
        let n_groups = ns.div_ceil(group);
        let wrap = (hp.n_swa + max_seq_rows - 1).div_ceil(page_rows);
        let kv_block = page_rows * hp.n_embd_kv() * 2;
        let conv_part = |p: usize| (hp.n_conv - 1) * 4 * if p < 2 { hp.n_embd_kv() } else { hp.n_embd };
        let unit_bytes = (group * 2 * kv_block).max(conv_part(CONV_ATTN)).next_multiple_of(256);
        // the conv parts, first fit into units after the ring
        let (mut u, mut off) = (n_groups * wrap, 0usize);
        let mut conv_at = Vec::with_capacity(n_slot);
        for _ in 0..n_slot {
            conv_at.push([0, 1, 2, 3].map(|p| {
                if off + conv_part(p) > unit_bytes {
                    (u, off) = (u + 1, 0);
                }
                off += conv_part(p);
                (u, off - conv_part(p))
            }));
        }
        let units_per_slot = u + 1;
        let n_units = budget_bytes / unit_bytes;
        if n_units < units_per_slot + 1 {
            return Err(format!("inkling batch: {budget_bytes} bytes hold no sequence (unit {unit_bytes} bytes, state slot {units_per_slot} units)"));
        }
        let table_len = n_ctx.div_ceil(page_rows);
        Ok(InkLayout { n_ctx, page_rows, max_rows, max_seq_rows, max_seqs, group, n_groups, wrap, unit_bytes, units_per_slot, n_units, table_len, kinds, conv_at, kv_block })
    }

    /// Byte offsets of slot `idx`'s key and value blocks inside a unit.
    pub fn kv_offsets(&self, idx: usize) -> (usize, usize) {
        (idx * 2 * self.kv_block, idx * 2 * self.kv_block + self.kv_block)
    }

    /// Units of the ring of a sliding group: entry `g * wrap + e` of a state slot.
    pub fn ring_unit(&self, group: usize, e: usize) -> usize {
        group * self.wrap + e
    }

    /// Conv units: the ones a state slot holds after its ring.
    pub fn conv_units(&self) -> std::ops::Range<usize> {
        self.n_groups * self.wrap..self.units_per_slot
    }

    pub fn state_bytes(&self) -> usize {
        self.units_per_slot * self.unit_bytes
    }

    pub fn budget_bytes(&self) -> usize {
        self.n_units * self.unit_bytes
    }

    /// u32 words of a pass's row table (see `memory.rs`).
    pub fn meta_words(&self) -> usize {
        let (r, s) = (self.max_rows, self.max_seqs);
        2 * r + 2 * s + s * self.table_len + self.n_groups * s * self.wrap + self.units_per_slot * s
    }
}
