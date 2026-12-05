//! The mixer's projections on tensor cores, every row count: the
//! tensor-core definition of [`crate::q4::Q4Mix`] (f16 operands; per 16
//! columns one `mma.m16n8k16` with f32 accumulation; segments of 256
//! columns chained from 0 and added in order into groups of 2560, the
//! groups added in order; output `o` at mma row `o % 16`, row `t` at mma
//! column `t % 8`). Variants (same bits):
//!
//! | rows | down + inject | up |
//! |---|---|---|
//! | 1 .. 8 / 16, then tiles of 32 below 129 | `q4g_tcv_down{1,2,4}`: a CTA per 16 outputs, group and 8 / 16 / 32 rows, a warp per segment | `q4g_tcv_up{1,2,4}`: 16 channels x 4 streams x 8 / 16 / 32 rows |
//! | 129 + | `q4g_tc_down`: 64 outputs x 64 rows per CTA of 8 warps through shared memory | `q4g_tc_up`: 16 channels x 4 streams x 64 rows |
//!
//! Several groups (K > 2560): each CTA writes its group's sums to a scratch
//! `part [G][R][nout]` and the last CTA of the tile (an arrival count it
//! resets) adds them in order and runs the epilogue.

use super::{Arg, NvBackend};
use crate::cpu::mix_p1;
use crate::Result;

/// Fewest rows that take the tiled kernels (below: the few-row ones, in
/// tiles of 32 rows). Single f16: 129. Two-part (default): never — its
/// tiled kernels measured slower than the few-row ones at 129 .. 512 rows
/// (256 rows: 510 against 308 us; ledger 2026-12-04 11:17).
/// `DECODRS_Q4G_TILED` overrides, for measurements.
pub(super) fn tiled_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let def = if mix_p1() { usize::MAX } else { 129 };
        std::env::var("DECODRS_Q4G_TILED").ok().and_then(|v| v.parse().ok()).unwrap_or(def)
    })
}

/// The few-row up kernels load the epilogue's xn before the products
/// (`q4g_tcv_up{1,2,4}x`, same bits; measured 1.3 us faster at 1 row, 4 us
/// at 32). `DECODRS_Q4G_UPX=0` selects the earlier `q4g_tcv_up{1,2,4}`.
fn up_xpf() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4G_UPX").map(|v| v != "0").unwrap_or(true))
}

/// `DECODRS_Q4G_CPA=1`: the tiled down on f16 xn stages it by cp.async
/// (`q4g_tc_down_hc`, same bits). Candidate.
fn cpa() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4G_CPA").is_ok_and(|v| v == "1"))
}

/// `DECODRS_Q4G_UC=10` / `5`: the 1-row up with 10 / 5 chunks per load
/// batch (default 8; same bits). Candidate.
fn up1_uc() -> Option<&'static str> {
    static V: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DECODRS_Q4G_UC").as_deref() {
        Ok("10") => Some("q4g_tcv_up1x_uc10"),
        Ok("5") => Some("q4g_tcv_up1x_uc5"),
        _ => None,
    })
}

/// The pointers and sizes of the down + inject launch.
pub(super) struct TcDown {
    pub r: usize,
    pub k: usize,
    pub rank: usize,
    pub nout: usize,
    pub pd: u64,
    pub pi: u64,
    pub px: u64,
    pub plo: u64,
    pub pinj: u64,
    pub inv: f32,
    /// `px` holds f16 halves (`q4g_mix_pre_h`; two-part definition:
    /// `q4g_mix_pre_h2`, high then low parts): the tiled kernel stages them
    /// as they are (`q4g_tc_down_h`, `_h_p1`); only for `r >= tiled_min()`.
    pub xh: bool,
}

/// Dynamic shared memory of the P1 tiled kernels: A, B and B-low double
/// buffers of 64 x 80 halves.
const P1_SMEM: u32 = 3 * 2 * 64 * 80 * 2;

/// 8-row column tiles of a few-row variant (1, 2 or 4).
fn nt(r: usize) -> usize {
    match r {
        0..=8 => 1,
        9..=16 => 2,
        _ => 4,
    }
}

impl NvBackend {
    /// The two-part tiled kernels' dynamic shared memory limit, set once per
    /// device (setting it before every launch stalls the stream).
    fn p1_smem_once(&mut self) -> Result<()> {
        if !self.q4g_p1_smem_set {
            for name in ["q4g_tc_down_p1", "q4g_tc_down_h_p1", "q4g_tc_up_p1"] {
                self.set_max_smem(name, P1_SMEM)?;
            }
            self.q4g_p1_smem_set = true;
        }
        Ok(())
    }

    pub(super) fn tc_down(&mut self, d: &TcDown) -> Result<()> {
        let ng = d.k.div_ceil(2560);
        let (name, ot, rt, threads) = if d.r < tiled_min() {
            let t = nt(d.r);
            let names = if mix_p1() { ["q4g_tcv_down1_p1", "q4g_tcv_down2_p1", "", "q4g_tcv_down4_p1"] } else { ["q4g_tcv_down1", "q4g_tcv_down2", "", "q4g_tcv_down4"] };
            (names[t - 1], d.nout.div_ceil(16), d.r.div_ceil(8 * t), 320)
        } else {
            let name = match (d.xh, cpa(), mix_p1()) {
                (true, _, true) => "q4g_tc_down_h_p1",
                (false, _, true) => "q4g_tc_down_p1",
                (true, true, _) => "q4g_tc_down_hc",
                (true, false, _) => "q4g_tc_down_h",
                _ => "q4g_tc_down",
            };
            (name, d.nout.div_ceil(64), d.r.div_ceil(64), 256)
        };
        let part = self.scratch("q4g_tc_part", (ng * d.r * d.nout * 4).max(4))?;
        let pp = self.ptr(part.into(), 4)?;
        let pc = self.zeroed_scratch(if d.r < tiled_min() { "q4g_tcv_cnt" } else { "q4g_tc_cnt" }, ot * rt * 4)?;
        let args = [
            Arg::U32(d.r as u32),
            Arg::U32(d.k as u32),
            Arg::U32(d.rank as u32),
            Arg::U32(d.nout as u32),
            Arg::Ptr(d.pd),
            Arg::Ptr(d.pi),
            Arg::Ptr(d.px),
            Arg::Ptr(pp),
            Arg::Ptr(pc),
            Arg::Ptr(d.plo),
            Arg::Ptr(d.pinj),
            Arg::F32(d.inv),
            Arg::U32(0),
        ];
        let smem = if name.ends_with("_p1") && threads == 256 { P1_SMEM } else { 0 };
        if smem > 0 {
            self.p1_smem_once()?;
        }
        self.launch(name, (ot as u32, (rt * ng) as u32), threads, smem, &args)
    }

    /// `ij`: (scratch, inj) the fused down's inject outputs to copy, or (0, 0).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tc_up(&mut self, n: usize, rank: usize, r: usize, plo: u64, pup: u64, pxn: u64, pcur: u64, inv: f32, ij: (u64, u64)) -> Result<()> {
        let args = [Arg::U32(n as u32), Arg::U32(rank as u32), Arg::U32(r as u32), Arg::Ptr(plo), Arg::Ptr(pup), Arg::Ptr(pxn), Arg::Ptr(pcur), Arg::F32(inv), Arg::Ptr(ij.0), Arg::Ptr(ij.1)];
        if r < tiled_min() {
            let t = nt(r);
            if mix_p1() {
                let name = ["q4g_tcv_up1x_p1", "q4g_tcv_up2x_p1", "", "q4g_tcv_up4x_p1"][t - 1];
                return self.launch(name, (n.div_ceil(16) as u32, r.div_ceil(8 * t) as u32), 128, 0, &args);
            }
            if let (1, true, Some(name)) = (t, up_xpf(), up1_uc()) {
                return self.launch(name, (n.div_ceil(16) as u32, r.div_ceil(8) as u32), 128, 0, &args);
            }
            let name = if up_xpf() { ["q4g_tcv_up1x", "q4g_tcv_up2x", "", "q4g_tcv_up4x"] } else { ["q4g_tcv_up1", "q4g_tcv_up2", "", "q4g_tcv_up4"] }[t - 1];
            return self.launch(name, (n.div_ceil(16) as u32, r.div_ceil(8 * t) as u32), 128, 0, &args);
        }
        if mix_p1() {
            self.p1_smem_once()?;
            return self.launch("q4g_tc_up_p1", (n.div_ceil(16) as u32, r.div_ceil(64) as u32), 128, P1_SMEM, &args);
        }
        self.launch("q4g_tc_up", (n.div_ceil(16) as u32, r.div_ceil(64) as u32), 128, 0, &args)
    }

    /// 1 .. 2 rows, n = 2560: the pre kernel fused into the down launch
    /// (`q4g_tcv_downp`, bit-identical). `pre` = the 8 pre arguments
    /// (res, out, wts, k, sh, sg, inj, norm) and eps; inject outputs go to
    /// `pijs`.
    pub(super) fn tc_down_fused(&mut self, d: &TcDown, pre: [Arg; 8], eps: f32, pxn: u64, pijs: u64) -> Result<()> {
        let ot = d.nout.div_ceil(16);
        let part = self.scratch("q4g_tc_part", (4 * d.r * d.nout * 4).max(4))?;
        let pp = self.ptr(part.into(), 4)?;
        let pc = self.zeroed_scratch("q4g_tcv_cnt", ot * 4)?;
        let pcp = self.zeroed_scratch("q4g_tcv_cntp", 4 * 4)?;
        let mut args = vec![
            Arg::U32(d.r as u32),
            Arg::U32(d.k as u32),
            Arg::U32(d.rank as u32),
            Arg::U32(d.nout as u32),
            Arg::Ptr(d.pd),
            Arg::Ptr(d.pi),
            Arg::Ptr(pxn),
            Arg::Ptr(pp),
            Arg::Ptr(pc),
            Arg::Ptr(d.plo),
            Arg::Ptr(pijs),
            Arg::F32(d.inv),
            Arg::U32(0),
        ];
        args.extend(pre);
        args.extend([Arg::F32(eps), Arg::Ptr(pcp)]);
        self.launch(if mix_p1() { "q4g_tcv_downp_p1" } else { "q4g_tcv_downp" }, (ot as u32, 4), 320, 0, &args)
    }
}
