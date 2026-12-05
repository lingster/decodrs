//! Runners of the quantized mixer's glue ops (`q4_hc_pre`, `q4_hc_lo`,
//! `q4_hc_post`) and of the whole `q4_mix_q` on any backend, from host data:
//! guarded inputs, NaN-filled outputs, optional register poisoning.
#![allow(dead_code)]

use super::{add_view, get, Bufs, OutIn, Q4Be};
use decodrs_gpu::q4::{Q4HcLo, Q4HcPost, Q4HcPre, Q4MixQ};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::Backend;

pub const HC: usize = 4;

/// Run `q4_hc_pre` on `r` rows; returns (res after, xn).
pub fn run_pre<B: Q4Be>(be: &mut B, n: usize, r: usize, res: &[f32], add: Option<&(OutIn, &[f32])>, norm: &[f32], poison: bool) -> (Vec<f32>, Vec<f32>) {
    let w = HC * n;
    let mut b = Bufs::default();
    let a = Q4HcPre {
        n_rows: r,
        n,
        hc: HC,
        res: b.guarded(be, &res[..r * w]),
        add: add_view(be, &mut b, add, r, n),
        norm: be.param_f32(&mut b, norm),
        xn: b.nan_out(be, r * w),
        eps: 1e-6,
    };
    if poison {
        be.poison();
    }
    be.q4_hc_pre(&a).unwrap();
    let out = (get(be, a.res, r * w), get(be, a.xn, r * w));
    b.free(be);
    out
}

/// Run `q4_hc_lo` on `r` rows (`inj` when given); returns (lo, inj).
pub fn run_lo<B: Q4Be>(be: &mut B, rank: usize, r: usize, lo: &[f32], inj: Option<&[f32]>, poison: bool) -> (Vec<f32>, Vec<f32>) {
    let mut b = Bufs::default();
    let a = Q4HcLo { n_rows: r, rank, hc: HC, lo: b.guarded(be, &lo[..r * rank]), inj: inj.map(|v| b.guarded(be, &v[..r * HC])) };
    if poison {
        be.poison();
    }
    be.q4_hc_lo(&a).unwrap();
    let out = (get(be, a.lo, r * rank), a.inj.map(|v| get(be, v, r * HC)).unwrap_or_default());
    b.free(be);
    out
}

/// Run `q4_hc_post` on `r` rows; returns cur.
pub fn run_post<B: Q4Be>(be: &mut B, n: usize, r: usize, xn: &[f32], g: &[f32], poison: bool) -> Vec<f32> {
    let w = HC * n;
    let mut b = Bufs::default();
    let a = Q4HcPost { n_rows: r, n, hc: HC, xn: b.guarded(be, &xn[..r * w]), g: b.guarded(be, &g[..r * w]), cur: b.nan_out(be, r * n) };
    if poison {
        be.poison();
    }
    be.q4_hc_post(&a).unwrap();
    let out = get(be, a.cur, r * n);
    b.free(be);
    out
}

/// The quantized projections of one `q4_mix_q` case (on-disk bytes).
pub struct MixQW<'a> {
    pub n: usize,
    pub rank: usize,
    pub down: (QFmt, &'a [u8]),
    pub inject: Option<(QFmt, &'a [u8])>,
    pub up: (QFmt, &'a [u8]),
}

/// Run `q4_mix_q` on `r` rows; returns (res after, cur, inj).
pub fn run_mix_q<B: Q4Be + Backend>(
    be: &mut B,
    wq: &MixQW,
    r: usize,
    res: &[f32],
    add: Option<&(OutIn, &[f32])>,
    norm: &[f32],
    poison: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    run_mix_q_as(be, wq, r, res, add, norm, poison, false)
}

/// [`run_mix_q`], or (`composed`) its definition `mix_q_composed` on the
/// same backend.
#[allow(clippy::too_many_arguments)]
pub fn run_mix_q_as<B: Q4Be + Backend>(
    be: &mut B,
    wq: &MixQW,
    r: usize,
    res: &[f32],
    add: Option<&(OutIn, &[f32])>,
    norm: &[f32],
    poison: bool,
    composed: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (n, rank) = (wq.n, wq.rank);
    let w = HC * n;
    let mut b = Bufs::default();
    let down = be.load_qmat(wq.down.0, wq.down.1, rank, w, 1, None).unwrap();
    let inject = wq.inject.map(|(f, d)| be.load_qmat(f, d, HC, w, 1, None).unwrap());
    let up = be.load_qmat(wq.up.0, wq.up.1, w, rank, 1, None).unwrap();
    let a = Q4MixQ {
        n_rows: r,
        n,
        hc: HC,
        res: b.guarded(be, &res[..r * w]),
        add: add_view(be, &mut b, add, r, n),
        norm: be.param_f32(&mut b, norm),
        down,
        inject,
        up,
        cur: b.nan_out(be, r * n),
        inj: b.nan_out(be, r * HC),
        xn: b.nan_out(be, r * w),
        lo: b.nan_out(be, r * rank),
        g: b.nan_out(be, r * w),
        eps: 1e-6,
    };
    if poison {
        be.poison();
    }
    if composed {
        decodrs_gpu::q4::mix_q_composed(be, &a).unwrap();
    } else {
        be.q4_mix_q(&a).unwrap();
    }
    let out = (get(be, a.res, r * w), get(be, a.cur, r * n), if inject.is_some() { get(be, a.inj, r * HC) } else { Vec::new() });
    for m in [Some(down), inject, Some(up)].into_iter().flatten() {
        be.free(m.buf).unwrap();
    }
    b.free(be);
    out
}
