//! GPU vs CPU parity test for planar Q4_0 K/V cache (`q4_prep_q4`,
//! `q4_attn_q4_g2`, `q4_attn_q4_h4`, `q4_attn_q4_h6`), covering both dense
//! attention and QSA sparse top-k selection.

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q4::{rope_table, InkRows, KvPages, Q4Attn, Q4AttnPrep, Q4IdxPrep, Q4Pages, Q4Select, Qwen4Ops, Q4_KV_HEAD_BYTES};
use decodrs_gpu::View;

fn prng(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e3779b97f4a7c15);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn run_chain<B: Qwen4Ops>(
    be: &mut B,
    n_head: usize,
    n_head_kv: usize,
    seq_len: usize,
    ratio: usize,
    n_top: usize,
) -> (Vec<u8>, Vec<f32>) {
    let hd = 256usize;
    let n_rot = 64usize;
    let ih = 4usize;
    let id = 128usize;
    let page_rows = 16usize;
    let n_pages = seq_len.div_ceil(page_rows);
    let kv_bytes = page_rows * n_head_kv * Q4_KV_HEAD_BYTES;
    let raw_bytes = page_rows * id * 2;
    let pooled_bytes = (page_rows / ratio) * id * 2;
    let block_bytes = (kv_bytes * 2 + raw_bytes + pooled_bytes).next_multiple_of(256);

    let pool = be.alloc(n_pages * block_bytes).unwrap();
    be.zero(pool.into(), n_pages * block_bytes).unwrap();
    let table_host: Vec<u32> = (0..n_pages as u32).rev().collect();
    let table = be.alloc(n_pages * 4).unwrap();
    be.upload(table.into(), &table_host.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();

    let rope = be.alloc(seq_len * n_rot * 4).unwrap();
    be.upload_f32(rope.into(), &rope_table(seq_len, n_rot, 10000.0)).unwrap();

    let q_norm = be.alloc(hd * 4).unwrap();
    let k_norm = be.alloc(hd * 4).unwrap();
    let iq_norm = be.alloc(id * 4).unwrap();
    let ik_norm = be.alloc(id * 4).unwrap();
    be.upload_f32(q_norm.into(), &prng(1, hd, 0.5).into_iter().map(|x| x + 1.0).collect::<Vec<_>>()).unwrap();
    be.upload_f32(k_norm.into(), &prng(2, hd, 0.5).into_iter().map(|x| x + 1.0).collect::<Vec<_>>()).unwrap();
    be.upload_f32(iq_norm.into(), &prng(3, id, 0.5).into_iter().map(|x| x + 1.0).collect::<Vec<_>>()).unwrap();
    be.upload_f32(ik_norm.into(), &prng(4, id, 0.5).into_iter().map(|x| x + 1.0).collect::<Vec<_>>()).unwrap();

    let qg_h = prng(10, seq_len * n_head * 2 * hd, 1.5);
    let k_h = prng(20, seq_len * n_head_kv * hd, 1.5);
    let v_h = prng(30, seq_len * n_head_kv * hd, 1.5);
    let raw_h = prng(40, seq_len * id, 1.0);
    let qraw_h = prng(50, seq_len * ih * id, 1.0);

    let qg = be.alloc(qg_h.len() * 4).unwrap();
    let k = be.alloc(k_h.len() * 4).unwrap();
    let v = be.alloc(v_h.len() * 4).unwrap();
    let raw = be.alloc(raw_h.len() * 4).unwrap();
    let qraw = be.alloc(qraw_h.len() * 4).unwrap();
    be.upload_f32(qg.into(), &qg_h).unwrap();
    be.upload_f32(k.into(), &k_h).unwrap();
    be.upload_f32(v.into(), &v_h).unwrap();
    be.upload_f32(raw.into(), &raw_h).unwrap();
    be.upload_f32(qraw.into(), &qraw_h).unwrap();

    let q_out = be.alloc(seq_len * n_head * hd * 4).unwrap();
    let iq_out = be.alloc(seq_len * ih * id * 4).unwrap();
    let sel = be.alloc(seq_len * n_top * 4).unwrap();
    let out = be.alloc(seq_len * n_head * hd * 4).unwrap();

    let pos_h: Vec<u32> = (0..seq_len as u32).collect();
    let seq_h: Vec<u32> = vec![0; seq_len];
    let span_h: Vec<u32> = vec![0, seq_len as u32];
    let pos = be.alloc(seq_len * 4).unwrap();
    let seq = be.alloc(seq_len * 4).unwrap();
    let span = be.alloc(8).unwrap();
    be.upload(pos.into(), &pos_h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    be.upload(seq.into(), &seq_h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    be.upload(span.into(), &span_h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();

    let rows = InkRows { n_rows: seq_len, n_seqs: 1, pos: pos.into(), seq: seq.into(), span: span.into(), max_kv: seq_len, max_seq_rows: seq_len };
    let cache = Q4Pages {
        kv: KvPages { pool: pool.into(), table: table.into(), table_stride: n_pages, wrap: 0, page_rows, block_bytes, k_off: 0, v_off: kv_bytes },
        raw_off: 2 * kv_bytes,
        pooled_off: 2 * kv_bytes + raw_bytes,
        kv_q4: true,
    };

    be.q4_attn_prep(&Q4AttnPrep {
        rows: &rows,
        qg: qg.into(),
        k: k.into(),
        v: v.into(),
        q_norm: q_norm.into(),
        k_norm: k_norm.into(),
        rope: rope.into(),
        q: q_out.into(),
        idx: Some(Q4IdxPrep { raw: raw.into(), q_raw: qraw.into(), k_norm: ik_norm.into(), q_norm: iq_norm.into(), q: iq_out.into(), idx_heads: ih, idx_hd: id, ratio }),
        cache,
        n_head,
        n_head_kv,
        hd,
        n_rot,
        eps: 1e-6,
    })
    .unwrap();

    let sparse = seq_len / ratio > n_top;
    if sparse {
        be.q4_select(&Q4Select { rows: &rows, q: iq_out.into(), cache, sel: sel.into(), idx_heads: ih, idx_hd: id, ratio, n_top }).unwrap();
    }

    be.q4_attention(&Q4Attn {
        rows: &rows,
        q: q_out.into(),
        gate: View::from(qg).add_f32(hd),
        gate_stride: 2 * hd,
        cache,
        sel: sparse.then_some(sel.into()),
        ratio,
        n_top,
        out: out.into(),
        n_head,
        n_head_kv,
        hd,
        scale: 1.0 / (hd as f32).sqrt(),
        shared_keys: 0,
    })
    .unwrap();

    let mut pool_bytes = vec![0u8; n_pages * block_bytes];
    be.download(pool.into(), &mut pool_bytes).unwrap();
    let out_f32 = be.download_f32(out.into(), seq_len * n_head * hd).unwrap();
    (pool_bytes, out_f32)
}

#[test]
fn q4_kv_q4_matches_cpu_dense_and_sparse() {
    let Ok(mut nv) = NvBackend::new() else {
        eprintln!("skip: no CUDA device");
        return;
    };
    let mut cpu = CpuBackend::new();

    // Test all three Q4_0 group kernels: g2 (group=2), h4 (group=8, Qwen4-35B-A3B), h6 (group=12, Qwen3.8),
    // both dense (seq_len=35, n_top=16) and sparse multi-chunk (seq_len=163, n_top=36 -> 144+3 = 147 keys > 128).
    let cases = [
        ("g2-dense", 4, 2, 35, 4, 16),
        ("h4-sparse", 16, 2, 163, 4, 36),
        ("h6-sparse", 24, 2, 163, 4, 36),
    ];
    for (name, nh, nkv, seq_len, ratio, n_top) in cases {
        let (c_pool, c_out) = run_chain(&mut cpu, nh, nkv, seq_len, ratio, n_top);
        let (g_pool, g_out) = run_chain(&mut nv, nh, nkv, seq_len, ratio, n_top);
        let byte_mismatches = c_pool.iter().zip(&g_pool).filter(|(a, b)| a != b).count();
        assert_eq!(byte_mismatches, 0, "{name}: planar Q4_0 KV cache bytes must match CPU bit-for-bit");
        let max_diff = c_out.iter().zip(&g_out).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("q4_kv_q4 {name}: cache bytes bit-exact, max |gpu - cpu| = {max_diff:.3e}");
        assert!(max_diff < 2e-5, "{name}: attention output diff {max_diff:.3e} too large");
    }
}
