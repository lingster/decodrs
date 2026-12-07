//! The scenario on a backend: upload, the three ops, read-backs.

use super::*;
use decodrs_gpu::host::f16_to_f32;
use decodrs_gpu::q4::{InkRows, KvPages, Q4Attn, Q4AttnPrep, Q4IdxPrep, Q4Pages, Q4Select, Qwen4Ops};
use decodrs_gpu::{Backend, View};

/// f32 floats of NaN guarding every uploaded array (keeps 16-byte alignment).
const GUARD: usize = 16;

/// The host data on one backend.
pub struct Dev {
    pub qg: View,
    pub k: View,
    pub v: View,
    pub raw: View,
    pub qraw: View,
    pub qn: View,
    pub kn: View,
    pub ikn: View,
    pub iqn: View,
    pub rope: View,
    pub q: View,
    pub iq: View,
    /// outputs, NaN until written: prep's queries and indexer queries,
    /// attention output; `sel` starts as u32::MAX
    pub q_out: View,
    pub iq_out: View,
    pub out: View,
    pub sel: View,
    pub pool: View,
    pub table: View,
    pub rows: InkRows,
}

fn guarded(be: &mut dyn Backend, x: &[f32]) -> View {
    let mut all = vec![f32::NAN; x.len() + 2 * GUARD];
    all[GUARD..GUARD + x.len()].copy_from_slice(x);
    let b: View = be.alloc_f32(&all).unwrap().into();
    b.add_f32(GUARD)
}

pub fn u32s(be: &mut dyn Backend, x: &[u32]) -> View {
    let b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = be.alloc(b.len().max(4)).unwrap();
    be.upload(buf.into(), &b).unwrap();
    buf.into()
}

pub fn upload(be: &mut dyn Backend, h: &Host) -> Dev {
    let nr = h.n_rows;
    let mut f = |x: &[f32]| guarded(be, x);
    let (qg, k, v, raw, qraw) = (f(&h.qg), f(&h.k), f(&h.v), f(&h.raw), f(&h.qraw));
    let (qn, kn, ikn, iqn, rope, q, iq) = (f(&h.qn), f(&h.kn), f(&h.ikn), f(&h.iqn), f(&h.rope), f(&h.q), f(&h.iq));
    let (q_out, iq_out, out) = (f(&vec![f32::NAN; nr * h.cfg.nh * HD]), f(&vec![f32::NAN; nr * IH * IHD]), f(&vec![f32::NAN; nr * h.cfg.nh * HD]));
    let sel = u32s(be, &vec![u32::MAX; nr * h.cfg.n_top]);
    let pool = be.alloc(h.pool.len()).unwrap();
    be.upload(pool.into(), &h.pool).unwrap();
    let (max_kv, max_seq_rows) = h.rows_hint();
    let rows = InkRows { n_rows: nr, n_seqs: h.seqs.len(), pos: u32s(be, &h.pos), seq: u32s(be, &h.seq), span: u32s(be, &h.span), max_kv, max_seq_rows };
    let table = u32s(be, &h.table);
    Dev { qg, k, v, raw, qraw, qn, kn, ikn, iqn, rope, q, iq, q_out, iq_out, out, sel, pool: pool.into(), table, rows }
}

pub fn pages(h: &Host, d: &Dev) -> Q4Pages {
    let kv = KvPages { pool: d.pool, table: d.table, table_stride: h.stride, wrap: 0, page_rows: h.cfg.page_rows, block_bytes: h.block_bytes, k_off: h.k_off, v_off: h.v_off };
    Q4Pages { kv, raw_off: h.raw_off, pooled_off: h.pooled_off, kv_q4: false }
}

pub fn prep<B: Qwen4Ops + ?Sized>(be: &mut B, h: &Host, d: &Dev) -> decodrs_gpu::Result<()> {
    let idx = Q4IdxPrep { raw: d.raw, q_raw: d.qraw, k_norm: d.ikn, q_norm: d.iqn, q: d.iq_out, idx_heads: IH, idx_hd: IHD, ratio: RATIO };
    be.q4_attn_prep(&Q4AttnPrep {
        rows: &d.rows,
        qg: d.qg,
        k: d.k,
        v: d.v,
        q_norm: d.qn,
        k_norm: d.kn,
        rope: d.rope,
        q: d.q_out,
        idx: Some(idx),
        cache: pages(h, d),
        n_head: h.cfg.nh,
        n_head_kv: NKV,
        hd: HD,
        n_rot: NROT,
        eps: 1e-6,
    })
}

/// The selection of the scenario's indexer queries (`h.iq`), or `iq` given.
pub fn select<B: Qwen4Ops + ?Sized>(be: &mut B, h: &Host, d: &Dev, iq: Option<View>) -> decodrs_gpu::Result<()> {
    be.q4_select(&Q4Select { rows: &d.rows, q: iq.unwrap_or(d.iq), cache: pages(h, d), sel: d.sel, idx_heads: IH, idx_hd: IHD, ratio: RATIO, n_top: h.cfg.n_top })
}

/// Attention of the scenario's queries (`h.q`, or `q` given) with the
/// selection in `d.sel` (or dense with `sel = false`); the gate is the
/// second half of each head of `qg`.
pub fn attention<B: Qwen4Ops + ?Sized>(be: &mut B, h: &Host, d: &Dev, q: Option<View>, sel: bool) -> decodrs_gpu::Result<()> {
    be.q4_attention(&Q4Attn {
        rows: &d.rows,
        q: q.unwrap_or(d.q),
        gate: d.qg.add_f32(HD),
        gate_stride: 2 * HD,
        cache: pages(h, d),
        sel: sel.then_some(d.sel),
        ratio: RATIO,
        n_top: h.cfg.n_top,
        out: d.out,
        n_head: h.cfg.nh,
        n_head_kv: NKV,
        hd: HD,
        scale: 1.0 / 16.0,
        shared_keys: 0,
    })
}

pub fn get(be: &mut dyn Backend, v: View, n: usize) -> Vec<f32> {
    be.download_f32(v, n).unwrap()
}

pub fn get_u32(be: &mut dyn Backend, v: View, n: usize) -> Vec<u32> {
    let mut b = vec![0u8; n * 4];
    be.download(v, &mut b).unwrap();
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The pool's bytes.
pub fn pool_bytes(be: &mut dyn Backend, h: &Host, d: &Dev) -> Vec<u8> {
    let mut b = vec![0u8; h.pool.len()];
    be.download(d.pool, &mut b).unwrap();
    b
}

/// An f16 of the pool bytes at `at`.
pub fn f16_at(pool: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([pool[at], pool[at + 1]]))
}

/// Upload new pool bytes (same size) into `d.pool`.
pub fn set_pool(be: &mut dyn Backend, d: &Dev, pool: &[u8]) {
    be.upload(d.pool, pool).unwrap();
}

/// Free every buffer of `d` (each once).
pub fn free(be: &mut dyn Backend, d: &Dev) {
    let views = [d.qg, d.k, d.v, d.raw, d.qraw, d.qn, d.kn, d.ikn, d.iqn, d.rope, d.q, d.iq, d.q_out, d.iq_out, d.out, d.sel, d.pool, d.table, d.rows.pos, d.rows.seq, d.rows.span];
    let mut seen = Vec::new();
    for v in views {
        if !seen.contains(&v.buf) {
            seen.push(v.buf);
            be.free(v.buf).unwrap();
        }
    }
}
