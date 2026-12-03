//! `bench -- ink [--only SUBSTR[|SUBSTR..]] [--json F]`: Inkling-2-Mini's attention ops
//! (`ink_attn_prep`, `ink_attention`) at the serving regimes: decode rows of
//! different sequences on sliding (window 1,024, ring) and full slots
//! (contexts up to 65K), prompt rows of one sequence plus a few decode rows.
//! Every sequence has its own blocks (no two rows read the same keys); the
//! cache holds random f16 rows. Names: `ink_attn/<case>` and
//! `ink_prep/<case>`; `n_tok` = rows of the call.
use super::Report;
use decodrs_gpu::host::Rng;
use decodrs_gpu::ink::{ConvState, InkAttn, InkAttnPrep, InkRows, InklingOps, KvPages};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, View};

const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;
const NREL: usize = 16;
const ROW: usize = NKV * HD * 2;
const PR: usize = 256;

/// One call's rows, cache and inputs on the device.
struct Case {
    rows: InkRows,
    kv: KvPages,
    window: usize,
    shared: usize,
    q: View,
    r: View,
    k: View,
    v: View,
    dynt: View,
    scale: View,
    taps: View,
    sink: View,
    relb: View,
    gate: View,
    out: View,
    conv: View,
    cblk: View,
    bufs: Vec<decodrs_gpu::Buf>,
}

fn f32s(nv: &mut NvBackend, bufs: &mut Vec<decodrs_gpu::Buf>, rng: &mut Rng, n: usize, sc: f32) -> View {
    let x: Vec<f32> = (0..n).map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 * sc - sc).collect();
    let b = nv.alloc_f32(&x).unwrap();
    bufs.push(b);
    b.into()
}

fn u32s(nv: &mut NvBackend, bufs: &mut Vec<decodrs_gpu::Buf>, x: &[u32]) -> View {
    let b = nv.alloc(x.len() * 4).unwrap();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    nv.upload(b.into(), &bytes).unwrap();
    bufs.push(b);
    b.into()
}

/// `seqs`: (first position, rows) per sequence; `window` 0 = full (page
/// table), else a ring of blocks. The first `shared` positions of every
/// sequence are sequence 0's blocks (`InkAttn::shared_keys`).
fn case(nv: &mut NvBackend, seqs: &[(usize, usize)], window: usize, shared: usize) -> Case {
    let mut rng = Rng(seqs.len() as u64 * 977 + window as u64);
    let mut bufs = Vec::new();
    let nr: usize = seqs.iter().map(|s| s.1).sum();
    let max_rows = seqs.iter().map(|s| s.1).max().unwrap();
    let max_kv = seqs.iter().map(|s| s.0 + s.1).max().unwrap();
    let (wrap, stride) = if window > 0 {
        let w = (window + max_rows - 1).div_ceil(PR);
        (w, w)
    } else {
        (0, max_kv.div_ceil(PR))
    };
    let block_bytes = 2 * PR * ROW;
    let n_blocks = seqs.len() * stride;
    let pool = nv.alloc(n_blocks * block_bytes).unwrap();
    // random f16 rows: copy one random block everywhere
    let one: Vec<f32> = (0..block_bytes / 2).map(|_| (rng.next_u64() % 2001) as f32 / 1000.0 - 1.0).collect();
    let src = nv.alloc_f32(&one).unwrap();
    for b in 0..n_blocks {
        nv.store_f16(src.into(), View { buf: pool, off: b * block_bytes }, block_bytes / 2).unwrap();
    }
    nv.free(src).unwrap();
    bufs.push(pool);
    let table: Vec<u32> = (0..n_blocks).map(|i| if i % stride < shared / PR { i % stride } else { i } as u32).collect();
    let (mut pos, mut seq, mut span) = (Vec::new(), Vec::new(), Vec::new());
    for (s, &(start, n)) in seqs.iter().enumerate() {
        span.extend([pos.len() as u32, n as u32]);
        for i in 0..n {
            pos.push((start + i) as u32);
            seq.push(s as u32);
        }
    }
    let rows = InkRows {
        n_rows: nr,
        n_seqs: seqs.len(),
        pos: u32s(nv, &mut bufs, &pos),
        seq: u32s(nv, &mut bufs, &seq),
        span: u32s(nv, &mut bufs, &span),
        max_kv,
        max_seq_rows: max_rows,
    };
    let kv = KvPages { pool: pool.into(), table: u32s(nv, &mut bufs, &table), table_stride: stride, wrap, page_rows: PR, block_bytes, k_off: 0, v_off: PR * ROW };
    let cb = 3 * NKV * HD * 4;
    let cblk: Vec<u32> = (0..2 * seqs.len() as u32).collect();
    Case {
        rows,
        kv,
        window,
        shared,
        q: f32s(nv, &mut bufs, &mut rng, nr * NH * HD, 2.0),
        r: f32s(nv, &mut bufs, &mut rng, nr * NH * NREL, 1.0),
        k: f32s(nv, &mut bufs, &mut rng, nr * NKV * HD, 1.0),
        v: f32s(nv, &mut bufs, &mut rng, nr * NKV * HD, 1.0),
        dynt: f32s(nv, &mut bufs, &mut rng, nr * NKV * 4, 0.3),
        scale: f32s(nv, &mut bufs, &mut rng, NH * HD, 1.0),
        taps: f32s(nv, &mut bufs, &mut rng, NKV * HD * 4, 0.4),
        sink: f32s(nv, &mut bufs, &mut rng, nr * NH, 1.0),
        relb: f32s(nv, &mut bufs, &mut rng, 1024 * NREL, 0.5),
        gate: f32s(nv, &mut bufs, &mut rng, nr * NH * HD, 1.0),
        out: f32s(nv, &mut bufs, &mut rng, nr * NH * HD, 0.0),
        conv: f32s(nv, &mut bufs, &mut rng, 2 * seqs.len() * cb / 4, 1.0),
        cblk: u32s(nv, &mut bufs, &cblk),
        bufs,
    }
}

fn attn(nv: &mut NvBackend, c: &Case) {
    nv.ink_attention(&InkAttn {
        rows: &c.rows,
        q: c.q,
        r: c.r,
        sink: c.sink,
        rel_bias: c.relb,
        extent: 1024,
        window: c.window,
        kv: c.kv,
        gate: Some(c.gate),
        out: c.out,
        n_head: NH,
        n_head_kv: NKV,
        hd: HD,
        n_rel: NREL,
        scale: 1.0 / (HD as f32).sqrt(),
        shared_keys: c.shared,
    })
    .unwrap();
}

fn prep(nv: &mut NvBackend, c: &Case) {
    let full = c.window == 0;
    let st = ConvState { pool: c.conv, blocks: c.cblk, block_bytes: 3 * NKV * HD * 4, off: 0 };
    nv.ink_attn_prep(&InkAttnPrep {
        rows: &c.rows,
        q: c.q,
        r: c.r,
        k: c.k,
        v: c.v,
        k_dyn: if full { Some(c.dynt) } else { None },
        v_dyn: if full { Some(c.dynt) } else { None },
        q_scale: c.scale,
        r_scale: c.scale,
        k_taps: c.taps,
        v_taps: c.taps,
        k_state: st,
        v_state: ConvState { blocks: c.cblk.add_f32(c.rows.n_seqs), ..st },
        kv: c.kv,
        tau: if full { Some((8192, 0.1)) } else { None },
        n_head: NH,
        n_head_kv: NKV,
        hd: HD,
        n_rel: NREL,
        n_conv: 4,
        qk_clip: 22.627417,
        rel_clip: 8.0,
        eps: 1e-6,
    })
    .unwrap();
}

/// (name, sequences as (first position, rows), window, shared positions)
fn cases() -> Vec<(String, Vec<(usize, usize)>, usize, usize)> {
    let mut v = Vec::new();
    for r in [1usize, 4, 16] {
        v.push((format!("slide dec keys 1024 R={r}"), (0..r).map(|i| (5000 + 37 * i, 1)).collect(), 1024, 0));
    }
    v.push(("slide dec keys 300 R=16".into(), (0..16).map(|i| (299 + i % 2, 1)).collect(), 1024, 0));
    for (keys, rs) in [(4096usize, &[1usize, 16][..]), (16384, &[1, 4, 16]), (65536, &[1, 4])] {
        for &r in rs {
            v.push((format!("full dec keys {}K R={r}", keys / 1024), (0..r).map(|_| (keys - 1, 1)).collect(), 0, 0));
        }
    }
    v.push(("slide prompt 256 at 4096 +3 dec".into(), vec![(4096, 256), (3000, 1), (7000, 1), (9000, 1)], 1024, 0));
    v.push(("full prompt 256 at 0".into(), vec![(0, 256)], 0, 0));
    v.push(("full prompt 256 at 8192 +3 dec".into(), vec![(8192, 256), (3000, 1), (7000, 1), (9000, 1)], 0, 0));
    // many sequences on one long prefix (decode): without and with the hint
    for (keys, shared, r) in [(16384usize, 12288usize, 16usize), (65536, 49152, 4)] {
        let seqs: Vec<(usize, usize)> = (0..r).map(|_| (keys - 1, 1)).collect();
        for hint in [0, shared] {
            v.push((format!("shared dec keys {}K R={r} prefix {}K hint {}K", keys / 1024, shared / 1024, hint / 1024), seqs.clone(), 0, hint));
        }
    }
    v
}

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>) {
    println!("== Inkling attention: us per call (launches per call) ==");
    for (name, seqs, window, shared) in cases() {
        for (op, is_attn) in [("ink_attn", true), ("ink_prep", false)] {
            let full = format!("{op}/{name}");
            // `--only A|B`: any of the substrings
            if only.is_some_and(|o| !o.split('|').any(|x| full.contains(x))) {
                continue;
            }
            // the pages are shared in both runs of a pair; only the hint differs
            let c = case(nv, &seqs, window, if name.contains("prefix") { (seqs[0].0 + 1) * 3 / 4 } else { shared });
            let c = Case { shared, ..c };
            let l0 = nv.launch_count();
            if is_attn { attn(nv, &c) } else { prep(nv, &c) }
            let launches = nv.launch_count() - l0;
            let t = rep.time(nv, 50, |nv| if is_attn { attn(nv, &c) } else { prep(nv, &c) });
            rep.add(&full, c.rows.n_rows, t);
            println!("{full:<44} rows {:>4}  {:>9.2} us  ({launches} launches)", c.rows.n_rows, t * 1e6);
            nv.sync().unwrap();
            for b in c.bufs {
                nv.free(b).unwrap();
            }
        }
    }
}
