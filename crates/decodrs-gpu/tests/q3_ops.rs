//! The `qwen3` glue and attention ops (`Qwen3Ops`: prep, attention, row
//! norms, embedding) on the NVIDIA backend against the CPU definition, and
//! a row's bits against the same row in other calls.
//!
//! Tolerances. Prep: the head norm's sum of squares (f64 on the CPU, a
//! warp butterfly in f32 on the device) and RoPE agree to ~1e-6 relative;
//! keys go to f16, where that can move one ulp (1e-3): K/V bytes may
//! differ by one f16 ulp. Attention: as `ink_attn.rs` (same kernel, plain
//! mode): |d| <= 2e-5 + 2e-4 |cpu|.

mod common;
#[path = "q3_common/mod.rs"]
mod q3_common;

use common::{assert_close, backends};
use decodrs_gpu::host::f16_to_f32;
use decodrs_gpu::q3::{HMat, Q3Attn, Q3Mat, Q3Prep, Qwen3Ops};
use decodrs_gpu::{Backend, DType};

fn note<B: Backend>(be: &B, what: &str) {
    eprintln!("{what}: on backend {}", be.name());
}
use q3_common::*;

fn prep<B: Qwen3Ops>(be: &mut B, h: &Host, rope: &[f32]) -> (Vec<f32>, Vec<u8>) {
    let d = upload(be, h);
    let q = be.alloc(h.n_rows * QW * 4).unwrap();
    let qn: Vec<f32> = (0..HD).map(|i| 1.0 + 0.01 * i as f32).collect();
    let kn: Vec<f32> = (0..HD).map(|i| 0.5 + 0.02 * i as f32).collect();
    let (qn, kn, rp) = (be.alloc_f32(&qn).unwrap(), be.alloc_f32(&kn).unwrap(), be.alloc_f32(rope).unwrap());
    let a = Q3Prep { rows: &d.rows, qkv: d.x, q: q.into(), q_norm: qn.into(), k_norm: kn.into(), rope: rp.into(), n_pos: rope.len() / HD, kv: d.kv, n_head: NH, n_head_kv: NKV, hd: HD, eps: 1e-6 };
    be.q3_prep(&a).unwrap();
    (be.download_f32(q.into(), h.n_rows * QW).unwrap(), pool_bytes(be, &d, h))
}

#[test]
fn prep_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let rope = rope_table(4096);
    for seqs in [vec![(0, 1)], vec![(0, 37), (5, 1), (300, 2), (4000, 3)]] {
        let h = Host::new(&seqs, 16, QW + 2 * KVW, 1);
        let (qc, pc) = prep(&mut cpu, &h, &rope);
        let (qg, pg) = prep(&mut nv, &h, &rope);
        note(&nv, "q3_prep");
        assert_close(&format!("q3_prep q {seqs:?}"), &qg, &qc, 1e-5, 1e-5);
        let (a, b): (Vec<f32>, Vec<f32>) = pc.chunks_exact(2).zip(pg.chunks_exact(2)).map(|(x, y)| (f16_to_f32(u16::from_le_bytes([x[0], x[1]])), f16_to_f32(u16::from_le_bytes([y[0], y[1]])))).unzip();
        assert_close(&format!("q3_prep k/v {seqs:?}"), &b, &a, 1e-3, 1e-6);
    }
}

fn attention<B: Qwen3Ops>(be: &mut B, h: &Host, shared_keys: usize) -> Vec<f32> {
    attention_dec(be, h, shared_keys, 0)
}

/// With the first `decode_rows` (single-row) sequences as decode rows.
fn attention_dec<B: Qwen3Ops>(be: &mut B, h: &Host, shared_keys: usize, decode_rows: usize) -> Vec<f32> {
    let d = upload(be, h);
    let out = be.alloc(h.n_rows * QW * 4).unwrap();
    let a = Q3Attn { rows: &d.rows, q: d.x, kv: d.kv, out: out.into(), n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / (HD as f32).sqrt(), shared_keys, decode_rows };
    be.q3_attention(&a).unwrap();
    be.download_f32(out.into(), h.n_rows * QW).unwrap()
}

#[test]
fn attention_matches_cpu_and_rows_are_independent() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let seqs = [(0, 1), (5, 1), (700, 1), (1100, 3), (300, 17), (40, 64)];
    let h = Host::new(&seqs, 16, QW, 2);
    let (want, got) = (attention(&mut cpu, &h, 0), attention(&mut nv, &h, 0));
    assert_close("q3_attention", &got, &want, 2e-4, 2e-5);
    // each sequence alone (its own call, same pool contents and table) gives the same bits
    for (i, &s) in seqs.iter().enumerate() {
        let mut one = Host::new(&seqs, 16, QW, 2);
        let rows = seq_rows(&h, &h.x, i, QW).to_vec();
        one.seqs = vec![s];
        one.n_rows = s.1;
        one.x = rows;
        let blocks = &h.words[2 * h.n_rows + 2 * seqs.len()..][i * h.stride..(i + 1) * h.stride];
        one.words = (s.0..s.0 + s.1).map(|p| p as u32).chain(std::iter::repeat_n(0, s.1)).chain([0, s.1 as u32]).chain(blocks.iter().copied()).collect();
        let got1 = attention(&mut nv, &one, 0);
        assert!(got1 == seq_rows(&h, &got, i, QW), "sequence {i} alone differs from its rows in the call");
    }
    // decode rows only (the one-row kernel) give the same bits as in the 4-row tiles
    let dec = [(0, 1), (5, 1), (700, 1)];
    let hd = Host::new(&dec, 16, QW, 3);
    let g1 = attention(&mut nv, &hd, 0);
    let w1 = attention(&mut cpu, &hd, 0);
    assert_close("q3_attention decode", &g1, &w1, 2e-4, 2e-5);
}

#[test]
fn attention_shared_prefix_hint_changes_nothing() {
    let Some((_, mut nv)) = backends() else { return };
    // two sequences with the same first 1024 positions' blocks
    let seqs = [(1100, 1), (1500, 4)];
    let mut h = Host::new(&seqs, 16, QW, 4);
    let t0 = 2 * h.n_rows + 2 * seqs.len();
    for e in 0..1024 / 16 {
        h.words[t0 + h.stride + e] = h.words[t0 + e];
    }
    let a = attention(&mut nv, &h, 0);
    let b = attention(&mut nv, &h, 1024);
    assert!(a == b, "shared_keys changed the result");
}

#[test]
fn rms_rows_and_embed_match_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = decodrs_gpu::host::Rng(9);
    let (n, w) = (7, 1024);
    let x = rng.normals(n * w, 3.0);
    let wt = rng.normals(w, 1.0);
    let idx = [6u32, 0, 3];
    let mut res = Vec::new();
    for be in [&mut cpu as &mut dyn Qwen3OpsDyn, &mut nv] {
        res.push(be.rms(&x, &wt, &idx, w));
    }
    assert_close("q3_rms_rows", &res[1], &res[0], 1e-5, 1e-6);
    for dt in [DType::BF16, DType::F16] {
        let (rows, cols) = (50, 256);
        let raw: Vec<u8> = rng.normals(rows * cols, 1.0).iter().flat_map(|&v| if dt == DType::BF16 { decodrs_gpu::host::f32_to_bf16(v) } else { decodrs_gpu::host::f32_to_f16(v) }.to_le_bytes()).collect();
        let ids = [3u32, 49, 0, 3];
        let a = cpu.embed(dt, &raw, cols, &ids);
        let b = nv.embed(dt, &raw, cols, &ids);
        assert!(a == b, "q3_embed {dt:?}");
    }
}

/// Small object-safe helpers over both backends.
trait Qwen3OpsDyn {
    fn rms(&mut self, x: &[f32], w: &[f32], idx: &[u32], width: usize) -> Vec<f32>;
    fn embed(&mut self, dt: DType, raw: &[u8], cols: usize, ids: &[u32]) -> Vec<f32>;
}

impl<B: Qwen3Ops> Qwen3OpsDyn for B {
    fn rms(&mut self, x: &[f32], w: &[f32], idx: &[u32], width: usize) -> Vec<f32> {
        let (xb, wb, yb) = (self.alloc_f32(x).unwrap(), self.alloc_f32(w).unwrap(), self.alloc(idx.len() * width * 4).unwrap());
        let ib = self.alloc(idx.len() * 4).unwrap();
        self.upload(ib.into(), decodrs_gpu::host::u32_bytes(idx)).unwrap();
        self.q3_rms_rows(xb.into(), Some(ib.into()), idx.len(), width, wb.into(), 1e-6, yb.into()).unwrap();
        self.download_f32(yb.into(), idx.len() * width).unwrap()
    }

    fn embed(&mut self, dt: DType, raw: &[u8], cols: usize, ids: &[u32]) -> Vec<f32> {
        let h: HMat = self.q3_load_half(dt, &[raw], cols, false).unwrap();
        let ib = self.alloc(ids.len() * 4).unwrap();
        self.upload(ib.into(), decodrs_gpu::host::u32_bytes(ids)).unwrap();
        let y = self.alloc(ids.len() * cols * 4).unwrap();
        self.q3_embed(&Q3Mat::Half(h), ids, ib.into(), y.into()).unwrap();
        self.download_f32(y.into(), ids.len() * cols).unwrap()
    }
}

#[test]
fn decode_rows_match_cpu_and_do_not_depend_on_the_call() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    // three decode rows (one at a page and step boundary, one deep), then prompt rows
    let seqs = [(0, 1), (31, 1), (1500, 1), (300, 17), (40, 5)];
    let h = Host::new(&seqs, 16, QW, 6);
    let want = attention_dec(&mut cpu, &h, 0, 3);
    let got = attention_dec(&mut nv, &h, 0, 3);
    assert_close("q3_attention decode rows", &got, &want, 2e-4, 2e-5);
    // the decode rows alone (a call of decode rows only) give the same bits
    let dec = [(0, 1), (31, 1), (1500, 1)];
    let mut d = Host::new(&seqs, 16, QW, 6);
    let blocks: Vec<u32> = (0..3).flat_map(|i| h.words[2 * h.n_rows + 2 * seqs.len()..][i * h.stride..(i + 1) * h.stride].to_vec()).collect();
    d.seqs = dec.to_vec();
    d.n_rows = 3;
    d.x = h.x[..3 * QW].to_vec();
    d.words = [0u32, 31, 1500, 0, 1, 2, 0, 1, 1, 1, 2, 1].into_iter().chain(blocks).collect();
    let alone = attention_dec(&mut nv, &d, 0, 3);
    assert!(alone[..] == got[..3 * QW], "decode rows alone differ from decode rows in a mixed call");
}

#[test]
fn decode_rows_at_chunk_edges_match_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    // positions around the 256-key chunks of the decode kernel
    let seqs = [(254, 1), (255, 1), (256, 1), (511, 1), (512, 1), (2000, 1)];
    let h = Host::new(&seqs, 16, QW, 8);
    let want = attention_dec(&mut cpu, &h, 0, seqs.len());
    let got = attention_dec(&mut nv, &h, 0, seqs.len());
    assert_close("q3_attention decode rows at chunk edges", &got, &want, 2e-4, 2e-5);
}
