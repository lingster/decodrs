//! Helpers of the Qwen3.8-Flash-Next glue tests (`tests/q4_glue*.rs`): run
//! `q4_mix`, `q4_router` and `q4_ple` on any backend from host data, with
//! guarded inputs, NaN-filled outputs and (on the device) poisoned registers.
#![allow(dead_code, unused_imports)]

#[path = "bufs.rs"]
pub mod ink;
#[path = "hc.rs"]
pub mod hc;

use decodrs_gpu::host::f32_to_bf16;
use decodrs_gpu::ink::ConvState;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q4::{Q4Add, Q4Mix, Q4Out, Q4Ple, Q4Router, Qwen4Ops};
use decodrs_gpu::{DType, View};
pub use ink::{assert_rel, backends, bits, get, get_u32, Bufs};

/// A backend the tests run, with an optional register poisoning before each
/// call, and how it holds a parameter (the two-card backend: on the card of
/// the last `place_hint`, through `q4_load_dense`).
pub trait Q4Be: Qwen4Ops + Sized {
    fn poison(&mut self) {}
    fn param_f32(&mut self, b: &mut Bufs, v: &[f32]) -> View {
        b.guarded(self, v)
    }
    fn param_bytes(&mut self, b: &mut Bufs, v: &[u8]) -> View {
        b.bytes(self, v)
    }
}
impl Q4Be for decodrs_gpu::cpu::CpuBackend {}
impl Q4Be for NvBackend {
    fn poison(&mut self) {
        self.poison_registers_for_tests().unwrap();
    }
}

/// Relative tolerances (of `assert_rel`) of the mixer's cur and inj against
/// the CPU definition: the two-part definition (default) 5e-6 (measured
/// worst 2e-6: f32 mma sums against f64, exp by ex2.approx); with
/// `DECODRS_Q4_MIX_P1=0` (single f16 operands) 3e-4, where an operand one
/// f32 ulp apart across an f16 boundary moves its product by 2^-11.
pub fn mix_tol() -> f32 {
    if std::env::var("DECODRS_Q4_MIX_P1").is_ok_and(|v| v == "0") {
        3e-4
    } else {
        5e-6
    }
}

/// A dense weight as `dtype` (BF16: the values must already be BF16-exact).
pub fn weight<B: Q4Be>(be: &mut B, b: &mut Bufs, v: &[f32], dtype: DType) -> View {
    match dtype {
        DType::BF16 => be.param_bytes(b, &v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect::<Vec<u8>>()),
        _ => be.param_f32(b, v),
    }
}

/// Round to BF16 values.
pub fn bf(v: Vec<f32>) -> Vec<f32> {
    v.iter().map(|&x| decodrs_gpu::host::bf16_to_f32(f32_to_bf16(x))).collect()
}

pub enum OutIn<'a> {
    Plain(&'a [f32]),
    Moe { src: &'a [f32], wts: &'a [f32], k: usize, shared: &'a [f32], sgate: &'a [f32] },
}

pub struct MixCase<'a> {
    pub n: usize,
    pub rank: usize,
    pub r: usize,
    pub dtype: DType,
    pub res: &'a [f32],
    /// (out, inj of the previous mixer)
    pub add: Option<(OutIn<'a>, &'a [f32])>,
    pub norm: &'a [f32],
    pub down: &'a [f32],
    pub up: &'a [f32],
    pub inject: Option<&'a [f32]>,
    /// the new inj written over the previous one (same memory)
    pub inj_in_place: bool,
}

/// The pending combine `(out, inj)` of `r` rows as device views.
pub fn add_view<B: Q4Be>(be: &mut B, b: &mut Bufs, add: Option<&(OutIn, &[f32])>, r: usize, n: usize) -> Option<Q4Add> {
    let hc = 4;
    add.map(|(o, inj)| {
        let out = match o {
            OutIn::Plain(v) => Q4Out::Plain(b.guarded(be, &v[..r * n])),
            OutIn::Moe { src, wts, k, shared, sgate } => Q4Out::Moe {
                src: b.guarded(be, &src[..r * k * n]),
                wts: b.guarded(be, &wts[..r * k]),
                k: *k,
                shared: b.guarded(be, &shared[..r * n]),
                sgate: b.guarded(be, &sgate[..r]),
            },
        };
        Q4Add { out, inj: b.guarded(be, &inj[..r * hc]) }
    })
}

/// Run `q4_mix`; returns (res after, cur, inj).
pub fn run_mix<B: Q4Be>(be: &mut B, c: &MixCase, poison: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (n, r, hc) = (c.n, c.r, 4);
    let w = hc * n;
    let mut b = Bufs::default();
    let res = b.guarded(be, &c.res[..r * w]);
    let add = add_view(be, &mut b, c.add.as_ref(), r, n);
    let inj = match (&add, c.inj_in_place) {
        (Some(a), true) => a.inj,
        _ => b.nan_out(be, r * hc),
    };
    let a = Q4Mix {
        n_rows: r,
        n,
        hc,
        rank: c.rank,
        res,
        add,
        norm: be.param_f32(&mut b, c.norm),
        down: weight(be, &mut b, c.down, c.dtype),
        up: weight(be, &mut b, c.up, c.dtype),
        inject: c.inject.map(|m| weight(be, &mut b, m, c.dtype)),
        dtype: c.dtype,
        cur: b.nan_out(be, r * n),
        inj,
        eps: 1e-6,
    };
    if poison {
        be.poison();
    }
    be.q4_mix(&a).unwrap();
    let out = (get(be, a.res, r * w), get(be, a.cur, r * n), if c.inject.is_some() { get(be, a.inj, r * hc) } else { Vec::new() });
    b.free(be);
    out
}

pub struct RouterCase<'a> {
    pub r: usize,
    pub cols: usize,
    pub ne: usize,
    pub k: usize,
    pub dtype: DType,
    pub x: &'a [f32],
    pub w: &'a [f32],
    pub shared: &'a [f32],
}

/// Run `q4_router`; returns (ids, wts, sgate).
pub fn run_router<B: Q4Be>(be: &mut B, c: &RouterCase, poison: bool) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let (r, k) = (c.r, c.k);
    let mut b = Bufs::default();
    let a = Q4Router {
        n_rows: r,
        x: b.guarded(be, &c.x[..r * c.cols]),
        w: weight(be, &mut b, c.w, c.dtype),
        shared: weight(be, &mut b, c.shared, c.dtype),
        dtype: c.dtype,
        cols: c.cols,
        n_exp: c.ne,
        k,
        ids: b.u32(be, &vec![u32::MAX; r * k]),
        wts: b.nan_out(be, r * k),
        sgate: b.nan_out(be, r),
    };
    if poison {
        be.poison();
    }
    be.q4_router(&a).unwrap();
    let out = (get_u32(be, a.ids, r * k), get(be, a.wts, r * k), get(be, a.sgate, r));
    b.free(be);
    out
}

/// The cpu's softmax probabilities of one row (for judging near-ties).
pub fn probs(x: &[f32], w: &[f32], ne: usize) -> Vec<f64> {
    let cols = x.len();
    let l: Vec<f64> = (0..ne).map(|e| (0..cols).map(|i| w[e * cols + i] as f64 * x[i] as f64).sum()).collect();
    let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let s: f64 = l.iter().map(|v| (v - m).exp()).sum();
    l.iter().map(|v| (v - m).exp() / s).collect()
}

/// The n-gram block's weights of one test.
pub struct PleW<'a> {
    pub n: usize,
    pub norms: [&'a [f32]; 3],
    pub taps: &'a [f32],
}

/// One `q4_ple` call: (sequence, first position, rows) and the row inputs.
pub struct PleCall<'a> {
    pub seqs: &'a [(usize, usize, usize)],
    /// the pending combine (out, inj), applied to res first
    pub add: Option<(OutIn<'a>, &'a [f32])>,
    pub key_raw: &'a [f32],
    pub value: &'a [f32],
    pub res: &'a [f32],
}

/// History blocks: 9 positions of `4 n` f32 at word offset 2 of each block.
pub fn ple_block_floats(n: usize) -> usize {
    9 * 4 * n + 3
}

/// Run the calls in order on one backend sharing a history pool; returns
/// each call's res, then the pool.
pub fn run_ple<B: Q4Be>(be: &mut B, wt: &PleW, blocks: &[u32], init: &[f32], calls: &[PleCall], poison: bool) -> (Vec<Vec<f32>>, Vec<f32>) {
    let (n, w) = (wt.n, 4 * wt.n);
    let mut b = Bufs::default();
    let pool = b.f32(be, init);
    let nk = be.param_f32(&mut b, wt.norms[0]);
    let nq = be.param_f32(&mut b, wt.norms[1]);
    let nc = be.param_f32(&mut b, wt.norms[2]);
    let taps = be.param_f32(&mut b, wt.taps);
    let mut outs = Vec::new();
    for c in calls {
        let mut cb = Bufs::default();
        let spans: Vec<(usize, usize)> = c.seqs.iter().map(|s| (s.1, s.2)).collect();
        let rows = ink::rows(be, &mut cb, &spans);
        let r = rows.n_rows;
        let blk: Vec<u32> = c.seqs.iter().map(|s| blocks[s.0]).collect();
        let hist = ConvState { pool, blocks: cb.u32(be, &blk), block_bytes: ple_block_floats(n) * 4, off: 8 };
        let add = add_view(be, &mut cb, c.add.as_ref(), r, n);
        let a = Q4Ple {
            rows: &rows,
            add,
            key_raw: cb.guarded(be, &c.key_raw[..r * w]),
            value: cb.guarded(be, &c.value[..r * n]),
            res: cb.guarded(be, &c.res[..r * w]),
            norm_key: nk,
            norm_query: nq,
            norm_conv: nc,
            taps,
            hist,
            n,
            hc: 4,
            n_conv: 4,
            dil: 3,
            eps: 1e-6,
        };
        if poison {
            be.poison();
        }
        be.q4_ple(&a).unwrap();
        outs.push(get(be, a.res, r * w));
        cb.free(be);
    }
    let st = get(be, pool, init.len());
    b.free(be);
    (outs, st)
}
