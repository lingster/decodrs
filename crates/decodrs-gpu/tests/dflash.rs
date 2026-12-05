//! Unit tests for the DFlash2 drafter kernels (`kernels/dflash.ptx`) against
//! their `CpuBackend` reference implementations.

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q4::{DFlashAttn, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16, Qwen4Ops};

fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    rng.normals(n, scale)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn dflash_kernels_match_cpu() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(42);

    // 1. dflash_rms_norm (with and without residual)
    let (rows, h, eps) = (8, 2048, 1e-6f32);
    let x = rand_vec(&mut rng, rows * h, 1.0);
    let res = rand_vec(&mut rng, rows * h, 1.0);
    let w = rand_vec(&mut rng, h, 2.0);
    for with_res in [false, true] {
        let run = |be: &mut dyn Qwen4Ops| -> (Vec<f32>, Vec<f32>) {
            let bx = be.alloc_f32(&x).unwrap();
            let br = be.alloc_f32(&res).unwrap();
            let bw = be.alloc_f32(&w).unwrap();
            let bo = be.alloc_f32(&vec![0.0; rows * h]).unwrap();
            be.dflash_rms_norm(&DFlashRmsNorm { x: bx.into(), res: with_res.then_some(br.into()), w: bw.into(), out: bo.into(), rows, h, eps }).unwrap();
            let out = be.download_f32(bo.into(), rows * h).unwrap();
            let r_out = be.download_f32(br.into(), rows * h).unwrap();
            for b in [bx, br, bw, bo] { be.free(b).unwrap(); }
            (out, r_out)
        };
        let (o0, r0) = run(&mut cpu);
        let (o1, r1) = run(&mut nv);
        let d = max_diff(&o0, &o1);
        let dr = max_diff(&r0, &r1);
        assert!(d < 1e-5 && dr < 1e-6, "rms_norm (res={with_res}): out={d}, res={dr}");
    }

    // 2. dflash_grouped_conv (side 0 and 1)
    let (bs, gs) = (8, 16);
    let ng = h / gs;
    let delta = rand_vec(&mut rng, rows * 4 * ng, 0.5);
    let base = rand_vec(&mut rng, 4 * h, 1.0);
    for side in [0, 1] {
        let run = |be: &mut dyn Qwen4Ops| -> Vec<f32> {
            let bx = be.alloc_f32(&x).unwrap();
            let bd = be.alloc_f32(&delta).unwrap();
            let bb = be.alloc_f32(&base).unwrap();
            let bo = be.alloc_f32(&vec![0.0; rows * h]).unwrap();
            be.dflash_grouped_conv(&DFlashConv { x: bx.into(), delta: bd.into(), base: bb.into(), out: bo.into(), rows, h, side, block_size: bs, group_size: gs }).unwrap();
            let out = be.download_f32(bo.into(), rows * h).unwrap();
            for b in [bx, bd, bb, bo] { be.free(b).unwrap(); }
            out
        };
        let d = max_diff(&run(&mut cpu), &run(&mut nv));
        assert!(d < 1e-5, "grouped_conv side={side}: {d}");
    }

    // 3. dflash_kv_write + dflash_qkv_prep + dflash_attn (including wraparound past win!)
    let (nh, nkv, hd, win) = (16, 2, 128, 64);
    let ctx_len = 75usize; // wraps past win=64!
    let invf: Vec<f32> = (0..hd / 2).map(|j| 10_000_000f64.powf(-((2 * j) as f64) / hd as f64) as f32).collect();
    let qn = rand_vec(&mut rng, hd, 1.5);
    let kn = rand_vec(&mut rng, hd, 1.5);
    let ctx_kv = rand_vec(&mut rng, ctx_len * 2 * nkv * hd, 1.0);
    let blk_qkv = rand_vec(&mut rng, bs * (nh + 2 * nkv) * hd, 1.0);
    let run_attn = |be: &mut dyn Qwen4Ops| -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let binvf = be.alloc_f32(&invf).unwrap();
        let bqn = be.alloc_f32(&qn).unwrap();
        let bkn = be.alloc_f32(&kn).unwrap();
        let bckv = be.alloc_f32(&ctx_kv).unwrap();
        let bkc = be.alloc(win * nkv * hd * 2).unwrap();
        let bvc = be.alloc(win * nkv * hd * 2).unwrap();
        be.dflash_kv_write(&DFlashKvWrite { kv: bckv.into(), k_norm: bkn.into(), inv_freq: binvf.into(), k_cache: bkc.into(), v_cache: bvc.into(), rows: ctx_len, pos0: 0, n_kv: nkv, hd, win, eps }).unwrap();
        let bqkv = be.alloc_f32(&blk_qkv).unwrap();
        let bq = be.alloc_f32(&vec![0.0; bs * nh * hd]).unwrap();
        let bkb = be.alloc_f32(&vec![0.0; bs * nkv * hd]).unwrap();
        let bvb = be.alloc_f32(&vec![0.0; bs * nkv * hd]).unwrap();
        let bo = be.alloc_f32(&vec![0.0; bs * nh * hd]).unwrap();
        be.dflash_qkv_prep(&DFlashQkvPrep { qkv: bqkv.into(), q_norm: bqn.into(), k_norm: bkn.into(), inv_freq: binvf.into(), q_out: bq.into(), k_out: bkb.into(), v_out: bvb.into(), rows: bs, pos0: ctx_len, n_head: nh, n_kv: nkv, hd, eps }).unwrap();
        be.dflash_attn(&DFlashAttn { q: bq.into(), k_blk: bkb.into(), v_blk: bvb.into(), k_cache: bkc.into(), v_cache: bvc.into(), out: bo.into(), rows: bs, ctx_len, n_head: nh, n_kv: nkv, hd, win, scale: (hd as f32).powf(-0.5) }).unwrap();
        let mut kc = vec![0u8; win * nkv * hd * 2];
        let mut vc = vec![0u8; win * nkv * hd * 2];
        be.download(bkc.into(), &mut kc).unwrap();
        be.download(bvc.into(), &mut vc).unwrap();
        let qo = be.download_f32(bq.into(), bs * nh * hd).unwrap();
        let ko = be.download_f32(bkb.into(), bs * nkv * hd).unwrap();
        let vo = be.download_f32(bvb.into(), bs * nkv * hd).unwrap();
        let out = be.download_f32(bo.into(), bs * nh * hd).unwrap();
        for b in [binvf, bqn, bkn, bckv, bkc, bvc, bqkv, bq, bkb, bvb, bo] { be.free(b).unwrap(); }
        (kc, vc, qo, ko, vo, out)
    };
    let (kc0, vc0, q0, k0, v0, o0) = run_attn(&mut cpu);
    let (kc1, vc1, q1, k1, v1, o1) = run_attn(&mut nv);
    let f16_diff = |a: &[u8], b: &[u8]| -> f32 {
        a.chunks_exact(2).zip(b.chunks_exact(2))
            .map(|(x, y)| (decodrs_gpu::host::f16_to_f32(u16::from_le_bytes([x[0], x[1]])) - decodrs_gpu::host::f16_to_f32(u16::from_le_bytes([y[0], y[1]]))).abs())
            .fold(0.0f32, f32::max)
    };
    eprintln!("kc={:.3e} vc={:.3e} q={:.3e} k={:.3e} v={:.3e} out={:.3e}", f16_diff(&kc0, &kc1), f16_diff(&vc0, &vc1), max_diff(&q0, &q1), max_diff(&k0, &k1), max_diff(&v0, &v1), max_diff(&o0, &o1));
    let d_attn = max_diff(&o0, &o1);
    assert!(d_attn < 5e-4, "dflash_attn: max_diff={d_attn}");

    // 4. dflash_topk16_part on real vocab size 248320 x 7 rows
    let (trows, vocab, n_ctas) = (7, 248_320, 64);
    let logits = rand_vec(&mut rng, trows * vocab, 20.0);
    let run_tk = |be: &mut dyn Qwen4Ops| -> (Vec<f32>, Vec<u32>) {
        let bl = be.alloc_f32(&logits).unwrap();
        let bv = be.alloc_f32(&vec![0.0; trows * n_ctas * 16]).unwrap();
        let bi = be.alloc(trows * n_ctas * 16 * 4).unwrap();
        be.dflash_topk16_part(&DFlashTopk16 { logits: bl.into(), vals: bv.into(), ids: bi.into(), rows: trows, vocab, n_ctas }).unwrap();
        let v = be.download_f32(bv.into(), trows * n_ctas * 16).unwrap();
        let mut ib = vec![0u8; trows * n_ctas * 16 * 4];
        be.download(bi.into(), &mut ib).unwrap();
        let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        for b in [bl, bv, bi] { be.free(b).unwrap(); }
        (v, ids)
    };
    let (v0, i0) = run_tk(&mut cpu);
    let (v1, i1) = run_tk(&mut nv);
    // Reduce each row to global top-16 and compare exact sets!
    for r in 0..trows {
        let mut g0: Vec<(f32, u32)> = (0..n_ctas * 16).map(|j| (v0[r * n_ctas * 16 + j], i0[r * n_ctas * 16 + j])).collect();
        let mut g1: Vec<(f32, u32)> = (0..n_ctas * 16).map(|j| (v1[r * n_ctas * 16 + j], i1[r * n_ctas * 16 + j])).collect();
        g0.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        g1.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        assert_eq!(&g0[..16], &g1[..16], "topk16 row {r} mismatch");
    }
    println!("dflash kernels OK (attn max_diff={d_attn:.2e}, topk16 exact on 7x248320)");
}
