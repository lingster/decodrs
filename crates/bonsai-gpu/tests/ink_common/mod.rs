//! A scenario for the Inkling attention ops (`ink_attn_prep`, `ink_attention`):
//! the rows of a call (spans of several sequences), their inputs, a paged
//! key/value pool (page table or ring, blocks scattered, everything outside
//! the rows a sequence may see poisoned with f16 NaN) and conv histories,
//! built on the host once and uploaded identically to any backend.
#![allow(dead_code)]

use bonsai_gpu::host::{f16_to_f32, f32_to_f16};
use bonsai_gpu::ink::{ConvState, InkAttn, InkAttnPrep, InkRows, InklingOps, KvPages};
use bonsai_gpu::{Backend, View};

pub const NH: usize = 24;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const NREL: usize = 16;
pub const EXTENT: usize = 1024;
pub const NCONV: usize = 4;
const KVW: usize = NKV * HD;
const ROW: usize = KVW * 2;
/// f16 NaN in every byte pair
pub const POISON: u8 = 0x7e;

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| ((0..6).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).sum::<f32>()) * scale * 0.7).collect()
    }
    fn around_one(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 0.5 + (self.next() % 1001) as f32 / 1000.0).collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    /// 0 = full attention
    pub window: usize,
    pub page_rows: usize,
    /// a ring of blocks (sliding slots) instead of a page table
    pub ring: bool,
    pub dyn_taps: bool,
    pub tau: Option<(usize, f32)>,
    pub gate: bool,
    /// the cache already holds the call's own rows (attention without prep)
    pub prefill_rows: bool,
    pub seed: u64,
}

impl Cfg {
    pub fn sliding() -> Cfg {
        Cfg { window: 1024, page_rows: 256, ring: true, dyn_taps: false, tau: None, gate: true, prefill_rows: true, seed: 7 }
    }
    pub fn full() -> Cfg {
        Cfg { window: 0, page_rows: 256, ring: false, dyn_taps: true, tau: Some((8192, 0.1)), gate: true, prefill_rows: true, seed: 11 }
    }
}

/// Everything a call reads, on the host.
pub struct Host {
    pub cfg: Cfg,
    /// (first position, rows) per sequence
    pub seqs: Vec<(usize, usize)>,
    pub n_rows: usize,
    pub q: Vec<f32>,
    pub r: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub kdyn: Vec<f32>,
    pub vdyn: Vec<f32>,
    pub qs: Vec<f32>,
    pub rs: Vec<f32>,
    pub ktaps: Vec<f32>,
    pub vtaps: Vec<f32>,
    pub sink: Vec<f32>,
    pub relb: Vec<f32>,
    pub gate: Vec<f32>,
    pub pool: Vec<u8>,
    pub table: Vec<u32>,
    pub stride: usize,
    pub wrap: usize,
    pub block_bytes: usize,
    pub k_off: usize,
    pub v_off: usize,
    pub conv: Vec<f32>,
    pub kblk: Vec<u32>,
    pub vblk: Vec<u32>,
    pub conv_bb: usize,
    pub pos: Vec<u32>,
    pub seq: Vec<u32>,
    pub span: Vec<u32>,
}

/// Distinct odd block ids `0 < id < 2 n + 1` in a scrambled order.
fn scrambled(n: usize) -> Vec<u32> {
    let mut o: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
    if n % 7 == 0 {
        o = (0..n).rev().collect();
    }
    o.into_iter().map(|i| (2 * i + 1) as u32).collect()
}

impl Host {
    pub fn new(cfg: Cfg, seqs: &[(usize, usize)]) -> Host {
        let mut g = Rng(cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let n_rows: usize = seqs.iter().map(|s| s.1).sum();
        let pr = cfg.page_rows;
        let max_rows = seqs.iter().map(|s| s.1).max().unwrap_or(1);
        let max_end = seqs.iter().map(|s| s.0 + s.1).max().unwrap_or(1);
        let wrap = if cfg.ring { (cfg.window + max_rows - 1).div_ceil(pr) } else { 0 };
        let stride = if cfg.ring { wrap + 1 } else { max_end.div_ceil(pr) + 1 };
        let k_off = ROW + 16;
        let v_off = k_off + pr * ROW + 16;
        let block_bytes = v_off + pr * ROW + 16;
        let ids = scrambled(seqs.len() * stride);
        let mut pool = vec![POISON; (2 * seqs.len() * stride + 1) * block_bytes];
        let table = ids.clone();
        let (cr, cb) = ((NCONV - 1) * KVW * 4, (NCONV - 1) * KVW * 4 + 256);
        let conv_ids = scrambled(2 * seqs.len());
        let (kblk, vblk): (Vec<u32>, Vec<u32>) = (0..seqs.len()).map(|s| (conv_ids[2 * s], conv_ids[2 * s + 1])).unzip();
        let mut conv = g.normals((4 * seqs.len() + 1) * cb / 4, 1.0);
        let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
        let mut first = 0;
        for (s, &(start, n)) in seqs.iter().enumerate() {
            span.extend([first as u32, n as u32]);
            first += n;
            for i in 0..n {
                pos.push((start + i) as u32);
                seq.push(s as u32);
            }
            let lo = if cfg.window > 0 { (start + 1).saturating_sub(cfg.window) } else { 0 };
            let hi = if cfg.prefill_rows { start + n } else { start };
            for p in lo..hi {
                let e = if cfg.ring { (p / pr) % wrap } else { p / pr };
                let base = table[s * stride + e] as usize * block_bytes + (p % pr) * ROW;
                for (off, sc) in [(k_off, 2.0), (v_off, 1.0)] {
                    for (i, x) in g.normals(KVW, sc).into_iter().enumerate() {
                        pool[base + off + 2 * i..][..2].copy_from_slice(&f32_to_f16(x).to_le_bytes());
                    }
                }
            }
        }
        // a sequence at position 0 has an all-zero history
        for (s, &(start, _)) in seqs.iter().enumerate() {
            if start == 0 {
                for b in [kblk[s], vblk[s]] {
                    conv[(b as usize * cb + 64) / 4..][..cr / 4].iter_mut().for_each(|x| *x = 0.0);
                }
            }
        }
        let gsc = if cfg.gate { 1.0 } else { 0.0 };
        Host {
            cfg,
            seqs: seqs.to_vec(),
            n_rows,
            q: g.normals(n_rows * NH * HD, 2.0),
            r: g.normals(n_rows * NH * NREL, 1.5),
            k: g.normals(n_rows * KVW, 1.0),
            v: g.normals(n_rows * KVW, 1.0),
            kdyn: g.normals(n_rows * NKV * NCONV, 0.3),
            vdyn: g.normals(n_rows * NKV * NCONV, 0.3),
            qs: g.around_one(NH * HD),
            rs: g.around_one(NH * NREL),
            ktaps: g.normals(KVW * NCONV, 0.4),
            vtaps: g.normals(KVW * NCONV, 0.4),
            sink: g.normals(n_rows * NH, 1.0),
            relb: g.normals(EXTENT * NREL, 0.5),
            gate: g.normals(n_rows * NH * HD, gsc),
            pool,
            table,
            stride,
            wrap,
            block_bytes,
            k_off,
            v_off,
            conv,
            kblk,
            vblk,
            conv_bb: cb,
            pos,
            seq,
            span,
        }
    }

    pub fn rows_hint(&self) -> (usize, usize) {
        (self.seqs.iter().map(|s| s.0 + s.1).max().unwrap_or(0), self.seqs.iter().map(|s| s.1).max().unwrap_or(0))
    }
}

/// The host data on one backend.
pub struct Dev {
    pub q: View,
    pub r: View,
    pub k: View,
    pub v: View,
    pub kdyn: View,
    pub vdyn: View,
    pub qs: View,
    pub rs: View,
    pub ktaps: View,
    pub vtaps: View,
    pub sink: View,
    pub relb: View,
    pub gate: View,
    pub out: View,
    pub pool: View,
    pub table: View,
    pub conv: View,
    pub kblk: View,
    pub vblk: View,
    pub rows: InkRows,
}

fn u32s(be: &mut dyn Backend, x: &[u32]) -> View {
    let b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = be.alloc(b.len().max(4)).unwrap();
    be.upload(buf.into(), &b).unwrap();
    buf.into()
}

pub fn upload(be: &mut dyn Backend, h: &Host) -> Dev {
    let mut f = |x: &[f32]| -> View { be.alloc_f32(x).unwrap().into() };
    let (q, r, k, v, kdyn, vdyn) = (f(&h.q), f(&h.r), f(&h.k), f(&h.v), f(&h.kdyn), f(&h.vdyn));
    let (qs, rs, ktaps, vtaps, sink, relb, gate) = (f(&h.qs), f(&h.rs), f(&h.ktaps), f(&h.vtaps), f(&h.sink), f(&h.relb), f(&h.gate));
    let out = f(&vec![f32::NAN; h.n_rows * NH * HD]);
    let conv = f(&h.conv);
    let pool = be.alloc(h.pool.len()).unwrap();
    be.upload(pool.into(), &h.pool).unwrap();
    let (max_kv, max_seq_rows) = h.rows_hint();
    let rows = InkRows { n_rows: h.n_rows, n_seqs: h.seqs.len(), pos: u32s(be, &h.pos), seq: u32s(be, &h.seq), span: u32s(be, &h.span), max_kv, max_seq_rows };
    let (table, kblk, vblk) = (u32s(be, &h.table), u32s(be, &h.kblk), u32s(be, &h.vblk));
    Dev { q, r, k, v, kdyn, vdyn, qs, rs, ktaps, vtaps, sink, relb, gate, out, pool: pool.into(), table, conv, kblk, vblk, rows }
}

pub fn kv(h: &Host, d: &Dev) -> KvPages {
    KvPages { pool: d.pool, table: d.table, table_stride: h.stride, wrap: h.wrap, page_rows: h.cfg.page_rows, block_bytes: h.block_bytes, k_off: h.k_off, v_off: h.v_off }
}

pub fn prep<B: InklingOps>(be: &mut B, h: &Host, d: &Dev) -> bonsai_gpu::Result<()> {
    let st = |blocks| ConvState { pool: d.conv, blocks, block_bytes: h.conv_bb, off: 64 };
    let dy = |v| if h.cfg.dyn_taps { Some(v) } else { None };
    be.ink_attn_prep(&InkAttnPrep {
        rows: &d.rows,
        q: d.q,
        r: d.r,
        k: d.k,
        v: d.v,
        k_dyn: dy(d.kdyn),
        v_dyn: dy(d.vdyn),
        q_scale: d.qs,
        r_scale: d.rs,
        k_taps: d.ktaps,
        v_taps: d.vtaps,
        k_state: st(d.kblk),
        v_state: st(d.vblk),
        kv: kv(h, d),
        tau: if h.cfg.window == 0 { h.cfg.tau } else { None },
        n_head: NH,
        n_head_kv: NKV,
        hd: HD,
        n_rel: NREL,
        n_conv: NCONV,
        qk_clip: 22.627417,
        rel_clip: 8.0,
        eps: 1e-6,
    })
}

pub fn attention<B: InklingOps>(be: &mut B, h: &Host, d: &Dev) -> bonsai_gpu::Result<()> {
    be.ink_attention(&InkAttn {
        rows: &d.rows,
        q: d.q,
        r: d.r,
        sink: d.sink,
        rel_bias: d.relb,
        extent: EXTENT,
        window: h.cfg.window,
        kv: kv(h, d),
        gate: if h.cfg.gate { Some(d.gate) } else { None },
        out: d.out,
        n_head: NH,
        n_head_kv: NKV,
        hd: HD,
        n_rel: NREL,
        scale: 1.0 / (HD as f32).sqrt(),
        shared_keys: 0,
    })
}

/// The pool read back as f16 values (NaN where poisoned).
pub fn pool_f32(be: &mut dyn Backend, h: &Host, d: &Dev) -> Vec<f32> {
    let mut b = vec![0u8; h.pool.len()];
    be.download(d.pool, &mut b).unwrap();
    b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}
