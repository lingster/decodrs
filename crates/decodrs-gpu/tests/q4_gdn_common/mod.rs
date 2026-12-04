//! Helpers of the `q4_gdn` tests (`tests/q4_gdn*.rs`): a random GDN block
//! with a state pool of several sequences, run on any backend.
#![allow(dead_code)]

#[path = "../ink_common/mod.rs"]
pub mod ink;

use decodrs_gpu::host::Rng;
use decodrs_gpu::q4::{ConvState, InkRows, Q4Gdn, Qwen4Ops};
use decodrs_gpu::{Backend, Buf, View};

/// Buffers of one run on any backend, freed together (`ink::Bufs` needs
/// `InklingOps`, which the two-card backend does not have).
#[derive(Default)]
pub struct Bufs(Vec<Buf>);

impl Bufs {
    pub fn f32<B: Backend + ?Sized>(&mut self, be: &mut B, v: &[f32]) -> View {
        let b = be.alloc_f32(v).unwrap();
        self.0.push(b);
        b.into()
    }
    pub fn u32<B: Backend + ?Sized>(&mut self, be: &mut B, v: &[u32]) -> View {
        let b = be.alloc(v.len().max(1) * 4).unwrap();
        be.upload(b.into(), &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        self.0.push(b);
        b.into()
    }
    /// `v` between NaN guards, 16-byte aligned.
    pub fn guarded<B: Backend + ?Sized>(&mut self, be: &mut B, v: &[f32]) -> View {
        let g = ink::GUARD;
        let mut all = vec![f32::NAN; v.len() + 2 * g];
        all[g..g + v.len()].copy_from_slice(v);
        self.f32(be, &all).add_f32(g)
    }
    pub fn nan_out<B: Backend + ?Sized>(&mut self, be: &mut B, n: usize) -> View {
        self.guarded(be, &vec![f32::NAN; n])
    }
    pub fn free<B: Backend + ?Sized>(self, be: &mut B) {
        for b in self.0 {
            be.free(b).unwrap();
        }
    }
}

/// The rows of a pass: sequences with `rows[s]` rows each, positions from 0.
pub fn pass_rows<B: Backend + ?Sized>(be: &mut B, bufs: &mut Bufs, rows: &[usize]) -> InkRows {
    let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
    for (s, &n) in rows.iter().enumerate() {
        span.extend([pos.len() as u32, n as u32]);
        pos.extend((0..n as u32).collect::<Vec<_>>());
        seq.extend(std::iter::repeat_n(s as u32, n));
    }
    InkRows {
        n_rows: pos.len(),
        n_seqs: rows.len(),
        pos: bufs.u32(be, &pos),
        seq: bufs.u32(be, &seq),
        span: bufs.u32(be, &span),
        max_kv: rows.iter().copied().max().unwrap_or(0),
        max_seq_rows: rows.iter().copied().max().unwrap_or(0),
    }
}

pub const D: usize = 128;
/// Padding (f32) at the start of every state block and of the pools, so a
/// wrong block or offset reads other data.
pub const PAD: usize = 4;

/// Weights of one block and its shape.
#[derive(Clone)]
pub struct Block {
    pub hk: usize,
    pub hv: usize,
    pub taps: Vec<f32>,
    pub dt: Vec<f32>,
    pub a: Vec<f32>,
    pub norm: Vec<f32>,
}

impl Block {
    pub fn c(&self) -> usize {
        2 * self.hk * D + self.hv * D
    }
    pub fn state_len(&self) -> usize {
        self.hv * D * D
    }
    pub fn new(rng: &mut Rng, hk: usize, hv: usize) -> Block {
        let c = 2 * hk * D + hv * D;
        Block {
            hk,
            hv,
            taps: rng.normals(c * 4, 0.5),
            dt: rng.normals(hv, 1.0),
            a: rng.normals(hv, 0.5).iter().map(|x| -x.exp()).collect(),
            norm: rng.normals(D, 0.2).iter().map(|x| 1.0 + x).collect(),
        }
    }
}

/// Per-row inputs of a call.
#[derive(Clone)]
pub struct Inputs {
    pub qkv: Vec<f32>,
    pub alpha: Vec<f32>,
    pub beta: Vec<f32>,
    pub z: Vec<f32>,
}

impl Inputs {
    pub fn new(rng: &mut Rng, b: &Block, n_rows: usize) -> Inputs {
        Inputs {
            qkv: rng.normals(n_rows * b.c(), 1.0),
            alpha: rng.normals(n_rows * b.hv, 1.0),
            beta: rng.normals(n_rows * b.hv, 1.5),
            z: rng.normals(n_rows * b.hv * D, 1.0),
        }
    }
    /// Rows `r0 .. r0 + n`.
    pub fn slice(&self, b: &Block, r0: usize, n: usize) -> Inputs {
        let (c, hv) = (b.c(), b.hv);
        Inputs {
            qkv: self.qkv[r0 * c..(r0 + n) * c].to_vec(),
            alpha: self.alpha[r0 * hv..(r0 + n) * hv].to_vec(),
            beta: self.beta[r0 * hv..(r0 + n) * hv].to_vec(),
            z: self.z[r0 * hv * D..(r0 + n) * hv * D].to_vec(),
        }
    }
    /// Rows of several calls' inputs side by side (in order).
    pub fn concat(parts: &[&Inputs]) -> Inputs {
        let cat = |f: fn(&Inputs) -> &Vec<f32>| parts.iter().flat_map(|p| f(p).iter().copied()).collect();
        Inputs { qkv: cat(|p| &p.qkv), alpha: cat(|p| &p.alpha), beta: cat(|p| &p.beta), z: cat(|p| &p.z) }
    }
}

/// The pools: `n_blocks` state blocks and conv-history blocks (host copies).
#[derive(Clone, PartialEq)]
pub struct Pools {
    pub state: Vec<f32>,
    pub conv: Vec<f32>,
}

impl Pools {
    pub fn state_block(b: &Block) -> usize {
        PAD + b.state_len()
    }
    pub fn conv_block(b: &Block) -> usize {
        PAD + 3 * b.c()
    }
    /// Random states and histories (scale `s`) in every block.
    pub fn new(rng: &mut Rng, b: &Block, n_blocks: usize, s: f32) -> Pools {
        Pools { state: rng.normals(PAD + n_blocks * Self::state_block(b), s), conv: rng.normals(PAD + n_blocks * Self::conv_block(b), 1.0) }
    }
    /// The state of block `k` (without padding).
    pub fn state_of(&self, b: &Block, k: usize) -> &[f32] {
        let o = PAD + k * Self::state_block(b) + PAD;
        &self.state[o..o + b.state_len()]
    }
    pub fn conv_of(&self, b: &Block, k: usize) -> &[f32] {
        let o = PAD + k * Self::conv_block(b) + PAD;
        &self.conv[o..o + 3 * b.c()]
    }
}

/// One call: sequences with `rows[s]` rows each, sequence `s` in block
/// `blocks[s]`, inputs for all rows in sequence order. Returns `out` and
/// the pools afterwards.
pub fn run<B: Qwen4Ops>(be: &mut B, b: &Block, x: &Inputs, rows: &[usize], blocks: &[u32], pools: &Pools, poison: impl FnOnce(&mut B)) -> (Vec<f32>, Pools) {
    run_placed(be, b, x, rows, blocks, pools, None, poison)
}

/// [`run`] with the block's weights loaded by `q4_load_dense` as part
/// `place = (part, parts)` of the model (`None`: plain guarded buffers).
#[allow(clippy::too_many_arguments)]
pub fn run_placed<B: Qwen4Ops>(be: &mut B, b: &Block, x: &Inputs, rows: &[usize], blocks: &[u32], pools: &Pools, place: Option<(usize, usize)>, poison: impl FnOnce(&mut B)) -> (Vec<f32>, Pools) {
    let mut bufs = Bufs::default();
    let mut weight = |be: &mut B, v: &[f32]| match place {
        None => bufs.guarded(be, v),
        Some((part, parts)) => {
            be.place_hint(part, parts).unwrap();
            let w = be.q4_load_dense(&v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            bufs.0.push(w);
            w.into()
        }
    };
    let (taps, dt_bias, a_log, norm) = (weight(be, &b.taps), weight(be, &b.dt), weight(be, &b.a), weight(be, &b.norm));
    let r = pass_rows(be, &mut bufs, rows);
    let nr = r.n_rows;
    let state_pool = bufs.f32(be, &pools.state);
    let conv_pool = bufs.f32(be, &pools.conv);
    let blk = bufs.u32(be, blocks);
    let st = |pool: View, bb: usize| ConvState { pool: pool.add_f32(PAD), blocks: blk, block_bytes: bb * 4, off: PAD * 4 };
    let a = Q4Gdn {
        rows: &r,
        qkv: bufs.guarded(be, &x.qkv),
        alpha: bufs.guarded(be, &x.alpha),
        beta: bufs.guarded(be, &x.beta),
        z: bufs.guarded(be, &x.z),
        taps,
        dt_bias,
        a: a_log,
        norm,
        conv: st(conv_pool, Pools::conv_block(b)),
        state: st(state_pool, Pools::state_block(b)),
        out: bufs.nan_out(be, nr * b.hv * D),
        hk: b.hk,
        hv: b.hv,
        d: D,
        n_conv: 4,
        l2_eps: 1e-6,
        eps: 1e-6,
    };
    poison(be);
    be.q4_gdn(&a).unwrap();
    let out = be.download_f32(a.out, nr * b.hv * D).unwrap();
    let after = Pools { state: be.download_f32(state_pool, pools.state.len()).unwrap(), conv: be.download_f32(conv_pool, pools.conv.len()).unwrap() };
    bufs.free(be);
    (out, after)
}

pub fn no_poison<B>(_: &mut B) {}

/// Rows `r0 .. r0 + n` of an output `[R][hv * D]`.
pub fn out_rows(b: &Block, out: &[f32], r0: usize, n: usize) -> Vec<f32> {
    out[r0 * b.hv * D..(r0 + n) * b.hv * D].to_vec()
}
