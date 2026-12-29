//! Batched (prompt prefill) launch logic and the tensor-core ceiling probes.

use super::{Arg, NvBackend};
use crate::ptq::{BLOCK_BYTES, QK};

/// `NCOP`, `WMAX` of `kernels/ptq_s4.ptx`.
const S4_NCOP: usize = 2;
const S4_WMAX: usize = 22;
use crate::{AttnArgs, Backend, Buf, Error, GdnArgs, Result};

/// Column order of a PTQ1_0 block as the integer tensor-core kernel decodes
/// it (`kernels/ptq_s4.ptx`): entry `(t*4 + r)*8 + i` is the block-local
/// element held in nibble `i` of A/B register `r` of lane `t`. Lane `t` owns
/// bytes `6t..6t+5` of `qs` as three little-endian words; chain step
/// `c = 4r + (i & 3)` peels trit `c % 5` of word `c / 5`, low byte into
/// nibbles 0..3, high byte into nibbles 4..7; step 15 is trit `t` of the
/// `qh` pair.
pub fn s4_perm() -> [u8; QK] {
    let mut perm = [0u8; QK];
    for t in 0..4 {
        for r in 0..4 {
            for i in 0..8 {
                let (c, half) = (4 * r + (i & 3), i >> 2);
                let el = if c < 15 {
                    let (m, n) = (6 * t + 2 * (c / 5) + half, c % 5);
                    if m < 16 {
                        16 * n + m
                    } else {
                        80 + 8 * n + (m - 16)
                    }
                } else {
                    120 + 2 * t + half
                };
                perm[(t * 4 + r) * 8 + i] = el as u8;
            }
        }
    }
    perm
}

/// Column order for the 2-plane native `s8`/`u8` kernel (`kernels/ptq_s8.ptx`):
/// reorders each 8-element `(t, r)` group of [`s4_perm`] into
/// `[0, 2, 4, 6, 1, 3, 5, 7]` so `half=0` packs even nibbles into `b0` and
/// `half=1` packs odd nibbles into `b1`.
pub fn s8_perm() -> [u8; QK] {
    let p4 = s4_perm();
    let mut perm = [0u8; QK];
    for g in 0..16 {
        let base = g * 8;
        let order = [0, 2, 4, 6, 1, 3, 5, 7];
        for (dst, src) in order.into_iter().enumerate() {
            perm[base + dst] = p4[base + src];
        }
    }
    perm
}

/// Bench-only probes of the fixed-point linear (multi-sequence serving).
#[derive(Clone, Copy, Debug, Default)]
pub struct FxTune {
    /// 1 = skip the activation launch (`act_s4`), 2 = skip the product launch
    pub skip: u32,
    /// `ptq_s4`: every compute warp loads its own weights (no weight bytes
    /// through the copiers), whatever the layout
    pub no_wshared: bool,
    /// small-row kernel: tiles (16 rows) per CTA (0 = automatic)
    pub warps: usize,
    /// small-row kernel: warps per tile (0 = automatic)
    pub ksplit: usize,
    /// small-row kernel: most blocks per staged chunk (0 = as many as fit)
    pub chunk: usize,
    /// small-row kernel: 1 = zero block stride (every k-block reads the
    /// first one's rows: the weights come from cache)
    pub probe: u32,
}

impl NvBackend {
    /// Bench only: probes of the fixed-point linear.
    pub fn set_fx_tune(&mut self, t: FxTune) {
        self.fx_tune = t;
    }

    /// Integer tensor-core path (`act_s4_p{P}` + `ptq_s4_p{P}`): activations
    /// quantised to `4 * planes` bits per (token, 128-column block).
    /// `add != 0` (single segment): `y = add + W x`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_s4(&mut self, pw: u64, px: u64, py: [u64; 3], seg: (usize, usize), rows: usize, bpr: usize, row_stride: u64, blk_stride: u64, n_tok: usize, add: u64) -> Result<()> {
        // multi-sequence serving: 1..16 rows take the small-row kernel (same results)
        if self.fx_applies(pw, rows, row_stride, blk_stride, n_tok) {
            return self.linear_fx(pw, px, py, seg, rows, bpr, blk_stride, n_tok, add);
        }
        let planes = self.opts.act_planes as usize;
        // On Blackwell (sm_120*), s4 MMA is lowered to 2x s8 MMA; use our native
        // 2-plane s8/u8 tensor-core kernel (`ptq_s8_p2`) for 2x fewer IMMAs and
        // full 22-warp occupancy. Also opt-in on sm_86 via `DECODRS_PTQ_S8=1` for
        // cross-arch bit-exactness verification.
        let use_s8 = planes == 4
            && match std::env::var("DECODRS_PTQ_S8").as_deref() {
                Ok("1") => true,
                Ok("0") => false,
                _ => super::CUDA_ARCH.starts_with("sm_120"),
            };
        let (act, mma) = if use_s8 {
            ("act_s8_p2", "ptq_s8_p2")
        } else {
            match planes {
                3 => ("act_s4_p3", "ptq_s4_p3"),
                4 => ("act_s4_p4", "ptq_s4_p4"),
                _ => return Err(Error::Shape(format!("act_planes must be 3 or 4, not {planes}"))),
            }
        };
        let perm_key = if use_s8 { "s8_perm" } else { "s4_perm" };
        let perm = match self.scratch.get(perm_key).copied() {
            Some(b) => b,
            None => {
                let b = self.alloc_raw(QK, false)?;
                let tbl = if use_s8 { s8_perm() } else { s4_perm() };
                self.upload(b.into(), &tbl)?;
                self.scratch.insert(perm_key, b);
                b
            }
        };
        let pperm = self.ptr(perm.into(), QK)?;
        // 8 tokens per B fragment, up to 8 fragments (64 tokens) per warp
        let nfrag = n_tok.div_ceil(8).min(8);
        let tok_tiles = n_tok.div_ceil(8 * nfrag);
        let n_slots = tok_tiles * 8 * nfrag;
        let rec = nfrag * (2 * planes * 256 + 32);
        let nb = tok_tiles * bpr * rec;
        let records = self.scratch("s4_records", nb)?;
        let pb = self.ptr(records.into(), nb)?;
        if self.fx_tune.skip != 1 {
            self.launch_1d(act, n_slots * bpr * 32, 256, &[Arg::Ptr(px), Arg::Ptr(pb), Arg::Ptr(pperm), Arg::U32(n_tok as u32), Arg::U32(bpr as u32), Arg::U32(nfrag as u32), Arg::U32(n_slots as u32)])?;
        }
        if self.fx_tune.skip == 2 {
            return Ok(());
        }
        // The copiers also stream the weights when a CTA's rows of a block
        // are contiguous 16-byte units (block-major layout, rows % 4 == 0);
        // otherwise each compute warp loads its own.
        let wshared = row_stride == BLOCK_BYTES as u64 && blk_stride == (rows * BLOCK_BYTES) as u64 && rows % 4 == 0 && pw % 16 == 0 && !self.fx_tune.no_wshared;
        // On sm_120, ptxas lowers s4 MMA to s8 MMA (~101 regs/thread), so cap
        // compute warps at 16 for ptq_s4 (ptq_s8_p2 stays <= 80 regs and uses all 22).
        // On sm_80 (A100), ptxas allocates 89 regs for ptq_s4 (rounds to 96 -> 21 warps/CTA
        // = 19 compute + 2 copier warps).
        let wmax = if !use_s8 && super::CUDA_ARCH.starts_with("sm_120") {
            16
        } else if super::CUDA_ARCH == "sm_80" {
            19
        } else {
            S4_WMAX
        };
        let warps = self.s4_warps(rows, tok_tiles).min(wmax);
        let row_tiles = rows.div_ceil(16 * warps);
        // ring: 2 x (plane record of 8 fragments + 448 weight bytes per warp), counters
        let smem = (2 * (8 * (2 * planes * 256 + 32) + S4_WMAX * 448) + 16) as u32;
        if use_s8 {
            if !self.s8_smem_set {
                self.set_max_smem(mma, smem)?;
                self.s8_smem_set = true;
            }
        } else if !self.s4_smem_set[planes - 3] {
            self.set_max_smem(mma, smem)?;
            self.s4_smem_set[planes - 3] = true;
        }
        self.launch(
            mma,
            (row_tiles as u32, tok_tiles as u32),
            32 * (warps + S4_NCOP) as u32,
            smem,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(pb),
                Arg::Ptr(py[0]),
                Arg::Ptr(py[1]),
                Arg::Ptr(py[2]),
                Arg::Ptr(add),
                Arg::U32(rows as u32),
                Arg::U32(bpr as u32),
                Arg::Ptr(row_stride),
                Arg::Ptr(blk_stride),
                Arg::U32(n_tok as u32),
                Arg::U32(nfrag as u32),
                Arg::U32(seg.0 as u32),
                Arg::U32(seg.1 as u32),
                Arg::U32(wshared as u32),
            ],
        )
    }

    /// Compute warps (16 rows each) per CTA of the integer tensor-core
    /// kernel; the CTA has two more warps, the copiers.
    ///
    /// One CTA per SM (its ring is ~48 KiB, its warps 80 registers a
    /// thread), running for the whole K sweep: a launch is a few waves of
    /// `sm_count` CTAs and each wave takes time proportional to the warps
    /// per CTA. Pick the size that needs the least (waves x warps), from 12
    /// warps to the 22 that fit the register file. Measured per-warp
    /// efficiency peaks at 16 warps (12: -7 %, 22: -3 %), hence the 1 % per
    /// warp penalty away from 16.
    pub(crate) fn s4_warps(&self, rows: usize, tok_tiles: usize) -> usize {
        if self.s4_tune_warps != 0 {
            return self.s4_tune_warps;
        }
        let sms = self.info.sm_count as usize;
        // a matrix too small to fill the card once: one row tile per SM
        let small = rows.div_ceil(16 * sms.div_ceil(tok_tiles).max(1)).max(1);
        if small < 12 {
            return small;
        }
        let mut best = (u64::MAX, 12);
        for w in 12..=S4_WMAX {
            let ctas = rows.div_ceil(16 * w) * tok_tiles;
            let cost = (ctas.div_ceil(sms) * w) as u64 * (100 + w.abs_diff(16) as u64);
            if cost < best.0 {
                best = (cost, w);
            }
        }
        best.1
    }

    /// Bench only: force the CTA size of the integer tensor-core kernel
    /// (0 = automatic).
    pub fn set_s4_warps(&mut self, warps: usize) {
        self.s4_tune_warps = warps;
    }

    /// Tensor-core attention (`kernels/attn_mma.ptx`) for many queries with
    /// head dim 256. Returns `Ok(false)` when the shape is not one it
    /// handles (the caller then runs the per-query kernels).
    pub(crate) fn attention_mma(&mut self, a: &AttnArgs) -> Result<bool> {
        const QBYTES: usize = 49152;
        const ENTRY: usize = 16896;
        const NRING: usize = 3;
        const NCOP: usize = 4;
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if hd != 256 || nt < self.opts.attn_mma_min_tokens || self.attn_ungrouped {
            return Ok(false);
        }
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        if pk % 16 != 0 || pv % 16 != 0 {
            return Ok(false); // the copier moves 16-byte units
        }
        let smem = (QBYTES + NRING * ENTRY + 16) as u32;
        if smem > self.info.max_smem_optin {
            return Ok(false);
        }
        if !self.attn_mma_smem_set {
            self.set_max_smem("attn_mma", smem)?;
            self.attn_mma_smem_set = true;
        }
        // 16 query rows per compute warp; as many warps per CTA (<= 6) as
        // keep one CTA on every SM
        let rows = nt * (nh / nkv);
        let warps = if self.attn_tune_warps != 0 { self.attn_tune_warps } else { (rows * nkv).div_ceil(16 * self.info.sm_count as usize).clamp(1, 6) };
        let tiles = rows.div_ceil(16 * warps);
        self.launch(
            "attn_mma",
            (tiles as u32, nkv as u32),
            32 * (warps + NCOP) as u32,
            smem,
            &[Arg::Ptr(pq), Arg::Ptr(pk), Arg::Ptr(pv), Arg::Ptr(po), Arg::U32(nt as u32), Arg::U32(a.n_kv as u32), Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::F32(a.scale)],
        )?;
        Ok(true)
    }

    /// The gated-delta-net recurrence with one warp per state row
    /// (`kernels/gdn_rows.ptx`), for token batches with head dim 128.
    /// Returns `Ok(false)` when the shape is not one it handles.
    pub(crate) fn gdn_rows(&mut self, a: &GdnArgs) -> Result<bool> {
        let (nt, hk, hv, s) = (a.n_tok, a.hk, a.hv, a.s);
        if s != 128 || nt < self.opts.gdn_rows_min_tokens || hv.div_ceil(hk) > 32 {
            return Ok(false);
        }
        let w = 2 * hk * s + hv * s;
        let pqkv = self.ptr_f32(a.qkv, nt * w)?;
        let palpha = self.ptr_f32(a.alpha, nt * hv)?;
        let pbeta = self.ptr_f32(a.beta, nt * hv)?;
        let pdt = self.ptr_f32(a.dt_bias, hv)?;
        let pa = self.ptr_f32(a.a, hv)?;
        let pstate = self.ptr_f32(a.state, hv * s * s)?;
        let pout = self.ptr_f32(a.out, nt * hv * s)?;
        let (nkq, nsc) = (nt * hk * 2 * s * 4, nt * hv * 16);
        let kq = self.scratch("gdn_kq", nkq)?;
        let pkq = self.ptr(kq.into(), nkq)?;
        let sc = self.scratch("gdn_sc", nsc)?;
        let psc = self.ptr(sc.into(), nsc)?;
        self.launch_1d(
            "gdn_prep",
            nt * hk * 32,
            256,
            &[Arg::Ptr(pqkv), Arg::Ptr(palpha), Arg::Ptr(pbeta), Arg::Ptr(pdt), Arg::Ptr(pa), Arg::Ptr(pkq), Arg::Ptr(psc), Arg::U32(nt as u32), Arg::U32(hk as u32), Arg::U32(hv as u32), Arg::F32(a.eps)],
        )?;
        self.launch(
            "gdn_rows",
            ((hv * s / 32) as u32, 1),
            256,
            0,
            &[Arg::Ptr(pkq), Arg::Ptr(psc), Arg::Ptr(pqkv), Arg::Ptr(pstate), Arg::Ptr(pout), Arg::U32(nt as u32), Arg::U32(hk as u32), Arg::U32(hv as u32), Arg::F32(1.0 / (s as f32).sqrt())],
        )?;
        Ok(true)
    }

    /// Bench only: compute warps per CTA of `attn_mma` (0 = automatic).
    pub fn set_attn_mma_warps(&mut self, warps: usize) {
        self.attn_tune_warps = warps.min(6);
    }

    /// Bench only: `ctas` CTAs of 256 threads each run `iters` x 8 mma
    /// instructions on register fragments. `kind`: 0 = f16 m16n8k16,
    /// 1 = s8 m16n8k32, 2 = s4 m16n8k64. `out` needs `ctas * 1024` bytes.
    pub fn bench_mma(&mut self, kind: u32, ctas: u32, iters: u32, out: Buf) -> Result<()> {
        let po = self.ptr(out.into(), ctas as usize * 1024)?;
        let name = ["bench_mma_f16", "bench_mma_s8", "bench_mma_s4"][kind as usize];
        self.launch(name, (ctas, 1), 256, 0, &[Arg::Ptr(po), Arg::U32(iters)])
    }

    /// Bench only: the mma loop with `chains` (1, 2, 4, 8; s4: 1, 2, 8)
    /// independent accumulators, `ctas` CTAs of `warps` warps.
    pub fn bench_mma_chain(&mut self, s4: bool, chains: u32, ctas: u32, warps: u32, iters: u32, out: Buf) -> Result<()> {
        let name = match (s4, chains) {
            (false, 1) => "bench_chain_f16_1",
            (false, 2) => "bench_chain_f16_2",
            (false, 4) => "bench_chain_f16_4",
            (false, _) => "bench_chain_f16_8",
            (true, 1) => "bench_chain_s4_1",
            (true, 2) => "bench_chain_s4_2",
            (true, _) => "bench_chain_s4_8",
        };
        let po = self.ptr(out.into(), ctas as usize * warps as usize * 128)?;
        self.launch(name, (ctas, 1), 32 * warps, 0, &[Arg::Ptr(po), Arg::U32(iters)])
    }

    /// Bench only: `iters` x 16 instructions of kind `pat` (see
    /// `bench_ins_*` in `kernels/bench.ptx`) in `ctas` CTAs of `warps` warps.
    pub fn bench_ins(&mut self, pat: u32, ctas: u32, warps: u32, iters: u32, out: Buf) -> Result<()> {
        const NAMES: [&str; 10] = ["bench_ins_0", "bench_ins_1", "bench_ins_2", "bench_ins_3", "bench_ins_4", "bench_ins_5", "bench_ins_6", "bench_ins_7", "bench_ins_8", "bench_ins_9"];
        let po = self.ptr(out.into(), ctas as usize * warps as usize * 128)?;
        self.launch(NAMES[pat as usize], (ctas, 1), 32 * warps, 0, &[Arg::Ptr(po), Arg::U32(iters)])
    }

    /// Bench only: the mma loop with per-mma overhead (`lds` 0..=2 shared
    /// loads, `alu` in {0, 4, 8, 12} integer instructions), `s4` or f16.
    pub fn bench_mma_overhead(&mut self, s4: bool, lds: u32, alu: u32, ctas: u32, iters: u32, out: Buf) -> Result<()> {
        const NAMES: [[[&str; 4]; 3]; 2] = [
            [
                ["bench_ov_f16_0_0", "bench_ov_f16_0_4", "bench_ov_f16_0_8", "bench_ov_f16_0_12"],
                ["bench_ov_f16_1_0", "bench_ov_f16_1_4", "bench_ov_f16_1_8", "bench_ov_f16_1_12"],
                ["bench_ov_f16_2_0", "bench_ov_f16_2_4", "bench_ov_f16_2_8", "bench_ov_f16_2_12"],
            ],
            [
                ["bench_ov_s4_0_0", "bench_ov_s4_0_4", "bench_ov_s4_0_8", "bench_ov_s4_0_12"],
                ["bench_ov_s4_1_0", "bench_ov_s4_1_4", "bench_ov_s4_1_8", "bench_ov_s4_1_12"],
                ["bench_ov_s4_2_0", "bench_ov_s4_2_4", "bench_ov_s4_2_8", "bench_ov_s4_2_12"],
            ],
        ];
        let po = self.ptr(out.into(), ctas as usize * 1024)?;
        self.launch(NAMES[s4 as usize][lds as usize][(alu / 4) as usize], (ctas, 1), 256, 0, &[Arg::Ptr(po), Arg::U32(iters)])
    }
}
