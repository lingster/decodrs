//! A scenario for the `qwen4exp` attention ops (`q4_attn_prep`, `q4_select`,
//! `q4_attention`): the rows of a call (spans of several sequences), their
//! inputs, and a paged cache pool (K, V, raw and pooled indexer keys per
//! block, blocks scattered, everything not written poisoned with f16 NaN),
//! built on the host once and uploaded identically to any backend.
#![allow(dead_code)]

pub mod emu;
pub mod ops;
mod rng;

use decodrs_gpu::host::f32_to_f16;
pub use rng::Rng;

/// Query heads of Qwen3.8 (the default; Qwen4-35B-A3B has 16, `Cfg::nh`).
pub const NH: usize = 24;
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const IH: usize = 4;
pub const IHD: usize = 128;
pub const RATIO: usize = 4;
pub const NROT: usize = 64;
pub const KVW: usize = NKV * HD;
/// f16 NaN in every byte pair
pub const POISON: u8 = 0x7e;

#[derive(Clone, Copy, Debug)]
pub struct Cfg {
    pub page_rows: usize,
    pub n_top: usize,
    pub seed: u64,
    /// the cache already holds the call's own rows (and the pools they
    /// complete): select / attention without prep
    pub prefill_rows: bool,
    /// pooled keys repeat every 7 pools and every 5th is zero (exact ties)
    pub ties: bool,
    /// query heads (over NKV KV heads)
    pub nh: usize,
}

impl Cfg {
    pub fn new(n_top: usize) -> Cfg {
        Cfg { page_rows: 256, n_top, seed: 5, prefill_rows: true, ties: false, nh: NH }
    }
}

/// Everything a call reads, on the host.
pub struct Host {
    pub cfg: Cfg,
    /// (first position, rows) per sequence
    pub seqs: Vec<(usize, usize)>,
    pub n_rows: usize,
    /// prep inputs: raw `attn_q` (query | gate per head), K, V, indexer raw
    /// key and raw queries, gammas, the rope table
    pub qg: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub raw: Vec<f32>,
    pub qraw: Vec<f32>,
    pub qn: Vec<f32>,
    pub kn: Vec<f32>,
    pub ikn: Vec<f32>,
    pub iqn: Vec<f32>,
    pub rope: Vec<f32>,
    /// select / attention inputs: prepared queries and indexer queries
    pub q: Vec<f32>,
    pub iq: Vec<f32>,
    pub pool: Vec<u8>,
    pub table: Vec<u32>,
    pub stride: usize,
    pub block_bytes: usize,
    pub k_off: usize,
    pub v_off: usize,
    pub raw_off: usize,
    pub pooled_off: usize,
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

fn put_f16(pool: &mut [u8], at: usize, x: &[f32]) {
    for (i, &v) in x.iter().enumerate() {
        pool[at + 2 * i..][..2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
    }
}

impl Host {
    pub fn new(cfg: Cfg, seqs: &[(usize, usize)]) -> Host {
        let mut g = Rng(cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let n_rows: usize = seqs.iter().map(|s| s.1).sum();
        let pr = cfg.page_rows;
        assert!(pr % RATIO == 0);
        let max_end = seqs.iter().map(|s| s.0 + s.1).max().unwrap_or(1);
        let stride = max_end.div_ceil(pr) + 1;
        let k_off = 16;
        let v_off = k_off + pr * KVW * 2 + 16;
        let raw_off = v_off + pr * KVW * 2 + 16;
        let pooled_off = raw_off + pr * IHD * 2 + 16;
        let block_bytes = pooled_off + pr / RATIO * IHD * 2 + 16;
        let table = scrambled(seqs.len() * stride);
        let mut pool = vec![POISON; (2 * seqs.len() * stride + 1) * block_bytes];
        let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
        let mut first = 0;
        for (s, &(start, n)) in seqs.iter().enumerate() {
            span.extend([first as u32, n as u32]);
            first += n;
            for i in 0..n {
                pos.push((start + i) as u32);
                seq.push(s as u32);
            }
            let hi = if cfg.prefill_rows { start + n } else { start };
            let at = |p: usize| table[s * stride + p / pr] as usize * block_bytes;
            let mut keys: Vec<Vec<f32>> = Vec::new();
            for p in 0..hi {
                let b = at(p) + (p % pr) * KVW * 2;
                put_f16(&mut pool, b + k_off, &g.normals(KVW, 1.0));
                put_f16(&mut pool, b + v_off, &g.normals(KVW, 1.0));
                put_f16(&mut pool, at(p) + raw_off + (p % pr) * IHD * 2, &g.normals(IHD, 1.0));
                if (p + 1) % RATIO == 0 {
                    let j = p / RATIO;
                    let key = if cfg.ties && j % 5 == 0 {
                        vec![0.0; IHD]
                    } else if cfg.ties && j >= 7 {
                        keys[j % 7].clone()
                    } else {
                        g.normals(IHD, 1.0)
                    };
                    put_f16(&mut pool, at(p) + pooled_off + (p % pr) / RATIO * IHD * 2, &key);
                    keys.push(key);
                }
            }
        }
        let n_pos = max_end + 1;
        Host {
            cfg,
            seqs: seqs.to_vec(),
            n_rows,
            qg: g.normals(n_rows * cfg.nh * 2 * HD, 1.5),
            k: g.normals(n_rows * KVW, 1.5),
            v: g.normals(n_rows * KVW, 1.0),
            raw: g.normals(n_rows * IHD, 1.0),
            qraw: g.normals(n_rows * IH * IHD, 1.0),
            qn: g.around_one(HD),
            kn: g.around_one(HD),
            ikn: g.around_one(IHD),
            iqn: g.around_one(IHD),
            rope: decodrs_gpu::q4::rope_table(n_pos, NROT, 1e7),
            q: g.normals(n_rows * cfg.nh * HD, 1.5),
            iq: g.normals(n_rows * IH * IHD, 1.0),
            pool,
            table,
            stride,
            block_bytes,
            k_off,
            v_off,
            raw_off,
            pooled_off,
            pos,
            seq,
            span,
        }
    }

    /// The largest `pos + 1` and the largest rows of one sequence.
    pub fn rows_hint(&self) -> (usize, usize) {
        let m = |f: fn(&(usize, usize)) -> usize| self.seqs.iter().map(f).max().unwrap_or(0);
        (m(|s| s.0 + s.1), m(|s| s.1))
    }

    /// Byte offset of a pooled key in the pool.
    pub fn pooled_at(&self, s: usize, j: usize) -> usize {
        let (p, pr) = (j * RATIO, self.cfg.page_rows);
        self.table[s * self.stride + p / pr] as usize * self.block_bytes + self.pooled_off + (p % pr) / RATIO * IHD * 2
    }

    /// Byte offset of the K row (`v = false`) or V row of position `p`.
    pub fn kv_at(&self, s: usize, p: usize, v: bool) -> usize {
        let pr = self.cfg.page_rows;
        self.table[s * self.stride + p / pr] as usize * self.block_bytes + if v { self.v_off } else { self.k_off } + (p % pr) * KVW * 2
    }

    /// The same scenario with row `r` alone in the call (its sequence keeps
    /// its index and pool; the other spans are empty).
    pub fn only_row(&self, r: usize) -> Host {
        let s = self.seq[r] as usize;
        let mut h = Host { seqs: self.seqs.clone(), pool: self.pool.clone(), table: self.table.clone(), rope: self.rope.clone(), ..Host::new(self.cfg, &[]) };
        h.stride = self.stride;
        h.n_rows = 1;
        h.pos = vec![self.pos[r]];
        h.seq = vec![s as u32];
        h.span = (0..self.seqs.len()).flat_map(|j| if j == s { [0, 1] } else { [0, 0] }).collect();
        let pick = |x: &[f32], w: usize| x[r * w..(r + 1) * w].to_vec();
        (h.qg, h.k, h.v, h.raw, h.qraw) = (pick(&self.qg, self.cfg.nh * 2 * HD), pick(&self.k, KVW), pick(&self.v, KVW), pick(&self.raw, IHD), pick(&self.qraw, IH * IHD));
        (h.q, h.iq) = (pick(&self.q, self.cfg.nh * HD), pick(&self.iq, IH * IHD));
        (h.qn, h.kn, h.ikn, h.iqn) = (self.qn.clone(), self.kn.clone(), self.ikn.clone(), self.iqn.clone());
        h
    }
}
