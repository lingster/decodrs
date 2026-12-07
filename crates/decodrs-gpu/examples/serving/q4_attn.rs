//! `bench -- q4-attn [--only SUBSTR[|SUBSTR..]] [--json F]`: Qwen3.8-Flash-Next's
//! attention ops (`q4_attn_prep`, `q4_select`, `q4_attention`) at the serving
//! regimes: decode rows of different sequences (dense up to 2,051 keys, then
//! 512 selected pools + tail at 4K-64K context), prompt rows of one sequence
//! plus a few decode rows. Every sequence has its own blocks; the cache holds
//! random f16 rows. Names `q4_<op>/<case>`; `n_tok` = rows of the call. The
//! attention of a gathered case uses the selection `q4_select` made.
use super::Report;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q4::{InkRows, KvPages, Q4Attn, Q4AttnPrep, Q4IdxPrep, Q4Pages, Q4Select, Qwen4Ops};
use decodrs_gpu::{Backend, Buf, View};

const NH: usize = 24;
const NKV: usize = 2;
const HD: usize = 256;
const IH: usize = 4;
const IHD: usize = 128;
const ROW: usize = NKV * HD * 2;
const PR: usize = 256;
const NTOP: usize = 512;

struct Case {
    rows: InkRows,
    cache: Q4Pages,
    qg: View,
    k: View,
    v: View,
    raw: View,
    qraw: View,
    norm: View,
    rope: View,
    q: View,
    iq: View,
    sel: View,
    out: View,
    bufs: Vec<Buf>,
}

fn f32s(nv: &mut NvBackend, bufs: &mut Vec<Buf>, rng: &mut Rng, n: usize, sc: f32) -> View {
    let x: Vec<f32> = (0..n).map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 * sc - sc).collect();
    let b = nv.alloc_f32(&x).unwrap();
    bufs.push(b);
    b.into()
}

fn u32s(nv: &mut NvBackend, bufs: &mut Vec<Buf>, x: &[u32]) -> View {
    let b = nv.alloc(x.len().max(1) * 4).unwrap();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    nv.upload(b.into(), &bytes).unwrap();
    bufs.push(b);
    b.into()
}

/// `shared`: every sequence's page table points at sequence 0's blocks (a
/// common prefix covering the whole context; the rows still differ in queries).
fn case(nv: &mut NvBackend, seqs: &[(usize, usize)], shared: bool) -> Case {
    let mut rng = Rng(seqs.len() as u64 * 977 + seqs[0].0 as u64);
    let mut bufs = Vec::new();
    let nr: usize = seqs.iter().map(|s| s.1).sum();
    let max_kv = seqs.iter().map(|s| s.0 + s.1).max().unwrap();
    let stride = max_kv.div_ceil(PR);
    let (k_off, v_off, raw_off, pooled_off) = (0, PR * ROW, 2 * PR * ROW, 2 * PR * ROW + PR * IHD * 2);
    let block_bytes = pooled_off + PR / 4 * IHD * 2;
    let n_blocks = seqs.len() * stride;
    let pool = nv.alloc(n_blocks * block_bytes).unwrap();
    // random f16 rows: a random block plus 4,096 values, copied to each block
    // from a different offset (no two blocks' keys alike)
    let one: Vec<f32> = (0..block_bytes / 2 + 4096).map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0).collect();
    let src = nv.alloc_f32(&one).unwrap();
    for b in 0..n_blocks {
        let from = View::from(src).add_f32((b * 997) % 4096);
        nv.store_f16(from, View { buf: pool, off: b * block_bytes }, block_bytes / 2).unwrap();
    }
    nv.free(src).unwrap();
    bufs.push(pool);
    let table: Vec<u32> = (0..n_blocks).map(|i| if shared { i % stride } else { i } as u32).collect();
    let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
    for (s, &(start, n)) in seqs.iter().enumerate() {
        span.extend([pos.len() as u32, n as u32]);
        for i in 0..n {
            pos.push((start + i) as u32);
            seq.push(s as u32);
        }
    }
    let max_seq_rows = seqs.iter().map(|s| s.1).max().unwrap();
    let rows = InkRows { n_rows: nr, n_seqs: seqs.len(), pos: u32s(nv, &mut bufs, &pos), seq: u32s(nv, &mut bufs, &seq), span: u32s(nv, &mut bufs, &span), max_kv, max_seq_rows };
    let kv = KvPages { pool: pool.into(), table: u32s(nv, &mut bufs, &table), table_stride: stride, wrap: 0, page_rows: PR, block_bytes, k_off, v_off };
    let rope = decodrs_gpu::q4::rope_table(max_kv + 1, 64, 1e7);
    let rope_b = nv.alloc_f32(&rope).unwrap();
    bufs.push(rope_b);
    Case {
        rows,
        cache: Q4Pages { kv, raw_off, pooled_off, kv_q4: false },
        qg: f32s(nv, &mut bufs, &mut rng, nr * NH * 2 * HD, 1.0),
        k: f32s(nv, &mut bufs, &mut rng, nr * NKV * HD, 1.0),
        v: f32s(nv, &mut bufs, &mut rng, nr * NKV * HD, 1.0),
        raw: f32s(nv, &mut bufs, &mut rng, nr * IHD, 1.0),
        qraw: f32s(nv, &mut bufs, &mut rng, nr * IH * IHD, 1.0),
        norm: f32s(nv, &mut bufs, &mut rng, HD, 1.0),
        rope: rope_b.into(),
        q: f32s(nv, &mut bufs, &mut rng, nr * NH * HD, 1.5),
        iq: f32s(nv, &mut bufs, &mut rng, nr * IH * IHD, 1.0),
        sel: u32s(nv, &mut bufs, &vec![0; nr * NTOP]),
        out: f32s(nv, &mut bufs, &mut rng, nr * NH * HD, 0.0),
        bufs,
    }
}

fn prep(nv: &mut NvBackend, c: &Case) {
    let idx = Q4IdxPrep { raw: c.raw, q_raw: c.qraw, k_norm: c.norm, q_norm: c.norm, q: c.iq, idx_heads: IH, idx_hd: IHD, ratio: 4 };
    let (rows, n) = (&c.rows, c.norm);
    let a = Q4AttnPrep { rows, qg: c.qg, k: c.k, v: c.v, q_norm: n, k_norm: n, rope: c.rope, q: c.q, idx: Some(idx), cache: c.cache, n_head: NH, n_head_kv: NKV, hd: HD, n_rot: 64, eps: 1e-6 };
    nv.q4_attn_prep(&a).unwrap();
}

fn select(nv: &mut NvBackend, c: &Case) {
    nv.q4_select(&Q4Select { rows: &c.rows, q: c.iq, cache: c.cache, sel: c.sel, idx_heads: IH, idx_hd: IHD, ratio: 4, n_top: NTOP }).unwrap();
}

fn attn(nv: &mut NvBackend, c: &Case) {
    let gate = c.qg.add_f32(HD);
    let a = Q4Attn { rows: &c.rows, q: c.q, gate, gate_stride: 2 * HD, cache: c.cache, sel: Some(c.sel), ratio: 4, n_top: NTOP, out: c.out, n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / 16.0, shared_keys: 0 };
    nv.q4_attention(&a).unwrap();
}

/// (name, sequences as (first position, rows)); names with "shared" share pages
fn cases() -> Vec<(String, Vec<(usize, usize)>)> {
    let mut v = Vec::new();
    for r in [1usize, 4, 16] {
        v.push((format!("dec dense keys 2051 R={r}"), (0..r).map(|_| (2050, 1)).collect()));
    }
    for (ctx, rs) in [(4096usize, &[1usize, 16][..]), (16384, &[1, 4, 16]), (65536, &[1, 4])] {
        for &r in rs {
            v.push((format!("dec sel ctx {}K R={r}", ctx / 1024), (0..r).map(|_| (ctx - 1, 1)).collect()));
        }
    }
    for ctx in [2051usize, 16384, 65536] {
        v.push((format!("shared dec ctx {} R=16", ctx), (0..16).map(|_| (ctx - 1, 1)).collect()));
    }
    v.push(("prompt 256 at 0".into(), vec![(0, 256)]));
    v.push(("prompt 256 at 2048 +3 dec".into(), vec![(2048, 256), (3000, 1), (7000, 1), (9000, 1)]));
    v.push(("prompt 256 at 16384 +3 dec".into(), vec![(16384, 256), (3000, 1), (7000, 1), (9000, 1)]));
    v
}

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>) {
    println!("== Qwen3.8 attention: us per call (launches per call) ==");
    for (name, seqs) in cases() {
        for op in ["q4_attn", "q4_select", "q4_prep"] {
            let full = format!("{op}/{name}");
            if only.is_some_and(|o| !o.split('|').any(|x| full.contains(x))) {
                continue;
            }
            let c = case(nv, &seqs, name.contains("shared"));
            let f = |nv: &mut NvBackend| match op {
                "q4_attn" => attn(nv, &c),
                "q4_select" => select(nv, &c),
                _ => prep(nv, &c),
            };
            select(nv, &c);
            let l0 = nv.launch_count();
            f(nv);
            let launches = nv.launch_count() - l0;
            let t = rep.time(nv, 50, f);
            rep.add(&full, c.rows.n_rows, t);
            println!("{full:<44} rows {:>4}  {:>9.2} us  ({launches} launches)", c.rows.n_rows, t * 1e6);
            nv.sync().unwrap();
            for b in c.bufs {
                nv.free(b).unwrap();
            }
        }
    }
}
