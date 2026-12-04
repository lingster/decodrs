//! Inputs of the `qwen3` op tests: sequences of rows over a paged K/V pool
//! of one layer, laid out the same on any backend.
#![allow(dead_code)]

use decodrs_gpu::host::{f32_to_f16, Rng};
use decodrs_gpu::ink::{InkRows, KvPages};
use decodrs_gpu::{Backend, View};

pub const HD: usize = 128;
pub const NH: usize = 16;
pub const NKV: usize = 8;
pub const QW: usize = NH * HD;
pub const KVW: usize = NKV * HD;

/// `(first position, rows)` per sequence, the page geometry, and the host
/// data every backend gets.
pub struct Host {
    pub seqs: Vec<(usize, usize)>,
    pub page_rows: usize,
    pub stride: usize,
    pub n_blocks: usize,
    pub n_rows: usize,
    /// u32 words: pos [R] | seq [R] | span [S][2] | table [S][stride].
    pub words: Vec<u32>,
    /// K and V of every block, f16 bytes: block b = K rows then V rows.
    pub pool: Vec<u8>,
    /// The rows' inputs: qkv `[R][QW + 2 KVW]` or q `[R][QW]`.
    pub x: Vec<f32>,
}

impl Host {
    /// Blocks are shuffled so neighbouring pages are not neighbours in the pool.
    pub fn new(seqs: &[(usize, usize)], page_rows: usize, x_width: usize, seed: u64) -> Host {
        let mut rng = Rng(0x5EED ^ seed);
        let stride = seqs.iter().map(|&(p, n)| (p + n).div_ceil(page_rows)).max().unwrap_or(1).max(1);
        let n_blocks = seqs.len() * stride;
        let mut ids: Vec<u32> = (0..n_blocks as u32).collect();
        for i in (1..ids.len()).rev() {
            ids.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
        }
        let n_rows: usize = seqs.iter().map(|s| s.1).sum();
        let mut words = Vec::new();
        for &(p, n) in seqs {
            words.extend((p..p + n).map(|x| x as u32));
        }
        for (i, &(_, n)) in seqs.iter().enumerate() {
            words.extend(std::iter::repeat_n(i as u32, n));
        }
        let mut first = 0;
        for &(_, n) in seqs {
            words.extend([first as u32, n as u32]);
            first += n;
        }
        words.extend(&ids);
        let block = 2 * page_rows * KVW * 2;
        let pool: Vec<u8> = (0..n_blocks * block / 2).flat_map(|_| f32_to_f16(rng.normal()).to_le_bytes()).collect();
        let x = rng.normals(n_rows * x_width, 1.0);
        Host { seqs: seqs.to_vec(), page_rows, stride, n_blocks, n_rows, words, pool, x }
    }

    pub fn block_bytes(&self) -> usize {
        2 * self.page_rows * KVW * 2
    }
}

/// What a backend holds of a [`Host`].
pub struct Dev {
    pub rows: InkRows,
    pub kv: KvPages,
    pub x: View,
}

pub fn upload<B: Backend>(be: &mut B, h: &Host) -> Dev {
    let (r, s) = (h.n_rows, h.seqs.len());
    let meta = be.alloc(h.words.len() * 4).unwrap();
    be.upload(meta.into(), decodrs_gpu::host::u32_bytes(&h.words)).unwrap();
    let pool = be.alloc(h.pool.len()).unwrap();
    be.upload(pool.into(), &h.pool).unwrap();
    let x = be.alloc_f32(&h.x).unwrap();
    let max_kv = h.seqs.iter().map(|&(p, n)| p + n).max().unwrap();
    let max_seq_rows = h.seqs.iter().map(|&(_, n)| n).max().unwrap();
    let rows = InkRows { n_rows: r, n_seqs: s, pos: meta.at(0), seq: meta.at(4 * r), span: meta.at(8 * r), max_kv, max_seq_rows };
    let kv_block = h.page_rows * KVW * 2;
    let kv = KvPages { pool: pool.into(), table: meta.at(4 * (2 * r + 2 * s)), table_stride: h.stride, wrap: 0, page_rows: h.page_rows, block_bytes: h.block_bytes(), k_off: 0, v_off: kv_block };
    Dev { rows, kv, x: x.into() }
}

/// Release what [`upload`] allocated (tests that upload many times stay small).
pub fn release<B: Backend>(be: &mut B, d: Dev) {
    for b in [d.rows.pos.buf, d.kv.pool.buf, d.x.buf] {
        be.free(b).unwrap();
    }
}

/// The f16 pool bytes read back.
pub fn pool_bytes<B: Backend>(be: &mut B, d: &Dev, h: &Host) -> Vec<u8> {
    let mut b = vec![0u8; h.pool.len()];
    be.download(d.kv.pool, &mut b).unwrap();
    b
}

/// The rows of sequence `i` within a call's results `[R][w]`.
pub fn seq_rows<'a>(h: &Host, v: &'a [f32], i: usize, w: usize) -> &'a [f32] {
    let first: usize = h.seqs[..i].iter().map(|s| s.1).sum();
    &v[first * w..(first + h.seqs[i].1) * w]
}

/// A RoPE table `[n_pos][HD / 2][2]` (theta 1e6, like the model).
pub fn rope_table(n_pos: usize) -> Vec<f32> {
    let mut t = Vec::with_capacity(n_pos * HD);
    let scale = 1e6f32.powf(-2.0 / HD as f32);
    for p in 0..n_pos {
        let mut th = p as f32;
        for _ in 0..HD / 2 {
            t.extend([th.cos(), th.sin()]);
            th *= scale;
        }
    }
    t
}
