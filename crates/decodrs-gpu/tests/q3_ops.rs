//! The `qwen3` glue and attention ops (`Qwen3Ops`: prep, attention, row
//! norms, embedding) on the NVIDIA backend against the CPU definition, and
//! a row's bits against the same row in other calls.
//!
//! Tolerances. Prep: the head norm's sum of squares (f64 on the CPU, a
//! warp butterfly in f32 on the device) and RoPE agree to ~1e-6 relative;
//! keys go to f16, where that can move one ulp (1e-3): K/V bytes may
//! differ by one f16 ulp. Attention, every kernel (decode rows: `q3_attn_dec`;
//! prompt rows: `q3_attn_pf` on the tensor cores with q and the
//! probabilities as two f16 parts each, ~2^-22 relative, or the CUDA-core
//! tile kernel): |d| <= 2e-5 + 2e-4 |cpu|, the f32 kernels' bound (summation
//! order, ex2.approx). Measured worst on these inputs: 0.054 of the bound for
//! the tensor-core kernel, 0.021 for the tile kernel. (A first version with
//! single f16 q and P measured 0.47 of a 1e-3 + 1e-3 |cpu| bound, i.e. 25x
//! this one, and failed a real-model gate.)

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

/// Prompt-row tolerance of the tensor-core kernel (q and P as two f16
/// parts each: the same as the f32 kernels up to summation order).
const PF_RTOL: f32 = 2e-4;
const PF_ATOL: f32 = 2e-5;

/// Both backends, the NVIDIA one with its prompt rows on the tensor-core
/// kernel (`pf`) or on the CUDA-core tile kernel.
fn backends_pf(pf: bool) -> Option<(decodrs_gpu::cpu::CpuBackend, decodrs_gpu::nv::NvBackend)> {
    let (cpu, mut nv) = backends()?;
    nv.set_q3_attn_pf(Some(pf));
    Some((cpu, nv))
}

/// Both backends, the NVIDIA one with its decode rows on the tensor-core
/// kernel `q3_attn_dm` (`mma`, the default) or on the f32 kernel `q3_attn_dec`.
fn backends_dec(mma: bool) -> Option<(decodrs_gpu::cpu::CpuBackend, decodrs_gpu::nv::NvBackend)> {
    let (cpu, mut nv) = backends_pf(true)?;
    nv.set_q3_attn_dec(Some(mma));
    Some((cpu, nv))
}

/// Rows of the first `nd` sequences (decode rows) at the f32 tolerance, the rest at the prompt one.
fn check_split(what: &str, got: &[f32], want: &[f32], h: &Host, nd: usize) {
    let n: usize = h.seqs[..nd].iter().map(|s| s.1).sum::<usize>() * QW;
    assert_close(&format!("{what} (decode rows)"), &got[..n], &want[..n], 2e-4, 2e-5);
    let (w, i) = common::worst(&got[n..], &want[n..], PF_RTOL, PF_ATOL);
    eprintln!("{what}: prompt rows worst {w:.3} of tolerance at {i}");
    assert_close(&format!("{what} (prompt rows)"), &got[n..], &want[n..], PF_RTOL, PF_ATOL);
}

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
    let a = Q3Attn { rows: &d.rows, q: d.x, kv: d.kv, out: out.into(), n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / (HD as f32).sqrt(), shared_keys, decode_rows, carry: None };
    be.q3_attention(&a).unwrap();
    let v = be.download_f32(out.into(), h.n_rows * QW).unwrap();
    be.free(out).unwrap();
    release(be, d);
    v
}

#[test]
fn attention_matches_cpu_and_rows_are_independent() {
    for pf in [true, false] {
        eprintln!("prompt rows on the tensor cores: {pf}");
        attention_rows(pf);
    }
}

fn attention_rows(pf: bool) {
    let Some((mut cpu, mut nv)) = backends_pf(pf) else { return };
    let seqs = [(0, 1), (5, 1), (700, 1), (1100, 3), (300, 17), (40, 64)];
    let h = Host::new(&seqs, 16, QW, 2);
    let (want, got) = (attention(&mut cpu, &h, 0), attention(&mut nv, &h, 0));
    check_split("q3_attention", &got, &want, &h, 0);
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
    check_split("q3_attention one-row prompts", &g1, &w1, &hd, 0);
}

#[test]
fn attention_shared_prefix_hint_changes_nothing() {
    let Some((_, mut nv)) = backends_pf(false) else { return };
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
    for mma in [true, false] {
        let Some((mut cpu, mut nv)) = backends_dec(mma) else { return };
        // three decode rows (one at a page and step boundary, one deep), then prompt rows
        let seqs = [(0, 1), (31, 1), (1500, 1), (300, 17), (40, 5)];
        let h = Host::new(&seqs, 16, QW, 6);
        let want = attention_dec(&mut cpu, &h, 0, 3);
        let got = attention_dec(&mut nv, &h, 0, 3);
        check_split(&format!("q3_attention decode rows (mma {mma})"), &got, &want, &h, 3);
        // the decode rows alone (a call of decode rows only) give the same bits
        let dec = [(0, 1), (31, 1), (1500, 1)];
        let mut d = Host::new(&seqs, 16, QW, 6);
        let blocks: Vec<u32> = (0..3).flat_map(|i| h.words[2 * h.n_rows + 2 * seqs.len()..][i * h.stride..(i + 1) * h.stride].to_vec()).collect();
        d.seqs = dec.to_vec();
        d.n_rows = 3;
        d.x = h.x[..3 * QW].to_vec();
        d.words = [0u32, 31, 1500, 0, 1, 2, 0, 1, 1, 1, 2, 1].into_iter().chain(blocks).collect();
        let alone = attention_dec(&mut nv, &d, 0, 3);
        assert!(alone[..] == got[..3 * QW], "mma {mma}: decode rows alone differ from decode rows in a mixed call");
    }
}

#[test]
fn decode_rows_at_chunk_edges_match_cpu() {
    for mma in [true, false] {
        let Some((mut cpu, mut nv)) = backends_dec(mma) else { return };
        // positions around the 512-key chunks of the decode kernels
        let seqs = [(254, 1), (511, 1), (512, 1), (1023, 1), (1024, 1), (2000, 1)];
        let h = Host::new(&seqs, 16, QW, 8);
        let want = attention_dec(&mut cpu, &h, 0, seqs.len());
        let got = attention_dec(&mut nv, &h, 0, seqs.len());
        assert_close(&format!("q3_attention decode rows at chunk edges (mma {mma})"), &got, &want, 2e-4, 2e-5);
    }
}

/// A row's bits under any cut of its prompt: one sequence's rows evaluated
/// all at once, alone or beside another sequence, and in calls of 1, 7 or
/// 31 consecutive rows (the keys of every position already in the pages,
/// as after `q3_prep`).
#[test]
fn prompt_rows_do_not_depend_on_the_cut() {
    let Some((mut cpu, mut nv)) = backends_pf(true) else { return };
    let (p0, n) = (37usize, 150usize);
    let other = (500usize, 40usize);
    // the reference layout: [this sequence, other], all rows
    let h = Host::new(&[(p0, n), other], 16, QW, 11);
    let full = attention(&mut nv, &h, 0);
    check_split("q3_attention prompt rows", &full, &attention(&mut cpu, &h, 0), &h, 0);
    let stride = h.stride;
    let table = |i: usize| h.words[2 * h.n_rows + 4..][i * stride..(i + 1) * stride].to_vec();
    let t0 = table(0);
    // a call holding rows [a, b) of the sequence only (its own table, same pool)
    let part = |nv: &mut decodrs_gpu::nv::NvBackend, a: usize, b: usize| {
        let mut c = Host::new(&[(p0, n), other], 16, QW, 11);
        let m = b - a;
        c.seqs = vec![(p0 + a, m)];
        c.n_rows = m;
        c.x = h.x[a * QW..b * QW].to_vec();
        c.words = (p0 + a..p0 + b).map(|p| p as u32).chain(std::iter::repeat_n(0, m)).chain([0, m as u32]).chain(t0.iter().copied()).collect();
        attention(nv, &c, 0)
    };
    for cut in [1usize, 7, 31, n] {
        let mut a = 0;
        while a < n {
            let b = (a + cut).min(n);
            let got = part(&mut nv, a, b);
            assert!(got[..] == full[a * QW..b * QW], "rows {a}..{b} (cut {cut}) differ from the same rows in the full call");
            a = b;
        }
    }
}
