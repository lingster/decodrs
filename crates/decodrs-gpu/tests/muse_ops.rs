//! Verify Muse-Glimmer primitive GPU kernels (`rope_norm`, `logit_softcap`,
//! `attention_swa`) on `NvBackend` against `CpuBackend`.

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{AttnArgs, Backend};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*seed >> 33) as i32) as f32 / (i32::MAX as f32);
    u * 2.0
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn rope_norm_matches_cpu() {
    let mut cpu = CpuBackend::new();
    let mut nv = NvBackend::new().expect("CUDA GPU required");
    let mut s = 12345u64;
    for &(nt, nh, hd) in &[(1, 32, 128), (17, 2, 128), (5, 7, 64)] {
        let x: Vec<f32> = (0..nt * nh * hd).map(|_| lcg(&mut s)).collect();
        let cs: Vec<f32> = (0..nt * hd).map(|_| lcg(&mut s)).collect();
        let cx = cpu.alloc_f32(&x).unwrap();
        let ccs = cpu.alloc_f32(&cs).unwrap();
        cpu.rope_norm(cx.into(), ccs.into(), nt, nh, hd, hd).unwrap();
        let got_cpu = cpu.download_f32(cx.into(), x.len()).unwrap();

        let gx = nv.alloc_f32(&x).unwrap();
        let gcs = nv.alloc_f32(&cs).unwrap();
        nv.rope_norm(gx.into(), gcs.into(), nt, nh, hd, hd).unwrap();
        let got_nv = nv.download_f32(gx.into(), x.len()).unwrap();

        let d = max_diff(&got_cpu, &got_nv);
        assert!(d < 1e-5, "rope_norm ({nt},{nh},{hd}) diff={d}");
    }
}

#[test]
fn logit_softcap_matches_cpu() {
    let mut cpu = CpuBackend::new();
    let mut nv = NvBackend::new().expect("CUDA GPU required");
    let mut s = 67890u64;
    for &(n, scale, sc) in &[(1025, 0.19611613, 20.0), (202048, 0.19611613, 20.0), (333, 0.5, 0.0)] {
        let x: Vec<f32> = (0..n).map(|_| lcg(&mut s) * 150.0).collect();
        let cx = cpu.alloc_f32(&x).unwrap();
        cpu.logit_softcap(cx.into(), n, scale, sc).unwrap();
        let got_cpu = cpu.download_f32(cx.into(), n).unwrap();

        let gx = nv.alloc_f32(&x).unwrap();
        nv.logit_softcap(gx.into(), n, scale, sc).unwrap();
        let got_nv = nv.download_f32(gx.into(), n).unwrap();

        let d = max_diff(&got_cpu, &got_nv);
        assert!(d < 1e-4, "logit_softcap ({n},{scale},{sc}) diff={d}");
    }
}

#[test]
fn attention_swa_matches_cpu() {
    let mut cpu = CpuBackend::new();
    let mut nv = NvBackend::new().expect("CUDA GPU required");
    let mut s = 99991u64;
    let cases = [
        // (nt, n_kv, nh, nkv, hd, swa)
        (1, 300, 32, 2, 128, 64),     // decode with SWA active
        (17, 300, 32, 2, 128, 64),    // prefill batch with SWA active
        (1, 2500, 32, 2, 128, 2048),  // Muse-Glimmer exact decode shape > SWA
        (19, 2100, 32, 2, 128, 2048), // Muse-Glimmer batch crossing SWA boundary
        (1, 128, 32, 2, 128, 0),      // full attention (NoPE layer)
    ];
    for &(nt, nkv_len, nh, nkv, hd, swa) in &cases {
        let q: Vec<f32> = (0..nt * nh * hd).map(|_| lcg(&mut s) * 0.5).collect();
        let kf: Vec<f32> = (0..nkv_len * nkv * hd).map(|_| lcg(&mut s) * 0.5).collect();
        let vf: Vec<f32> = (0..nkv_len * nkv * hd).map(|_| lcg(&mut s) * 0.5).collect();
        let scale = 1.0 / (hd as f32).sqrt();

        let cq = cpu.alloc_f32(&q).unwrap();
        let ckf = cpu.alloc_f32(&kf).unwrap();
        let cvf = cpu.alloc_f32(&vf).unwrap();
        let ck = cpu.alloc(kf.len() * 2).unwrap();
        let cv = cpu.alloc(vf.len() * 2).unwrap();
        cpu.store_f16(ckf.into(), ck.into(), kf.len()).unwrap();
        cpu.store_f16(cvf.into(), cv.into(), vf.len()).unwrap();
        let co = cpu.alloc(nt * nh * hd * 4).unwrap();
        cpu.attention_swa(&AttnArgs { q: cq.into(), k_cache: ck.into(), v_cache: cv.into(), out: co.into(), n_tok: nt, n_kv: nkv_len, n_head: nh, n_head_kv: nkv, hd, scale }, swa).unwrap();
        let got_cpu = cpu.download_f32(co.into(), nt * nh * hd).unwrap();

        let gq = nv.alloc_f32(&q).unwrap();
        let gkf = nv.alloc_f32(&kf).unwrap();
        let gvf = nv.alloc_f32(&vf).unwrap();
        let gk = nv.alloc(kf.len() * 2).unwrap();
        let gv = nv.alloc(vf.len() * 2).unwrap();
        nv.store_f16(gkf.into(), gk.into(), kf.len()).unwrap();
        nv.store_f16(gvf.into(), gv.into(), vf.len()).unwrap();
        let go = nv.alloc(nt * nh * hd * 4).unwrap();
        nv.attention_swa(&AttnArgs { q: gq.into(), k_cache: gk.into(), v_cache: gv.into(), out: go.into(), n_tok: nt, n_kv: nkv_len, n_head: nh, n_head_kv: nkv, hd, scale }, swa).unwrap();
        let got_nv = nv.download_f32(go.into(), nt * nh * hd).unwrap();

        let d = max_diff(&got_cpu, &got_nv);
        assert!(d < 5e-4, "attention_swa ({nt},{nkv_len},{nh}/{nkv},{hd},swa={swa}) diff={d}");
    }
}

#[test]
fn muse_fused_glue_matches_cpu() {
    let mut cpu = CpuBackend::new();
    let mut nv = NvBackend::new().expect("CUDA GPU required");
    let mut s = 54321u64;

    // 1. muse_attn_prep (with and without RoPE, r=1 and r=13)
    for &(nt, do_rope) in &[(1usize, true), (1, false), (13, true), (13, false)] {
        let (nh, nkv, hd) = (32, 2, 128);
        let q: Vec<f32> = (0..nt * nh * hd).map(|_| lcg(&mut s)).collect();
        let k: Vec<f32> = (0..nt * nkv * hd).map(|_| lcg(&mut s)).collect();
        let v: Vec<f32> = (0..nt * nkv * hd).map(|_| lcg(&mut s)).collect();
        let qn: Vec<f32> = (0..hd).map(|_| 1.0 + 0.1 * lcg(&mut s)).collect();
        let kn: Vec<f32> = (0..hd).map(|_| 1.0 + 0.1 * lcg(&mut s)).collect();
        let cs: Vec<f32> = (0..nt * hd).map(|_| lcg(&mut s)).collect();

        let (cq, ck, cv) = (cpu.alloc_f32(&q).unwrap(), cpu.alloc_f32(&k).unwrap(), cpu.alloc_f32(&v).unwrap());
        let (cqn, ckn, ccs) = (cpu.alloc_f32(&qn).unwrap(), cpu.alloc_f32(&kn).unwrap(), cpu.alloc_f32(&cs).unwrap());
        let (ckd, cvd) = (cpu.alloc(nt * nkv * hd * 2).unwrap(), cpu.alloc(nt * nkv * hd * 2).unwrap());
        cpu.muse_attn_prep(cq.into(), ck.into(), cv.into(), cqn.into(), ckn.into(), ccs.into(), ckd.into(), cvd.into(), nt, nh, nkv, hd, 1e-5, do_rope).unwrap();
        let got_cq = cpu.download_f32(cq.into(), q.len()).unwrap();
        let mut got_ck = vec![0u8; nt * nkv * hd * 2];
        let mut got_cv = vec![0u8; nt * nkv * hd * 2];
        cpu.download(ckd.into(), &mut got_ck).unwrap();
        cpu.download(cvd.into(), &mut got_cv).unwrap();

        let (gq, gk, gv) = (nv.alloc_f32(&q).unwrap(), nv.alloc_f32(&k).unwrap(), nv.alloc_f32(&v).unwrap());
        let (gqn, gkn, gcs) = (nv.alloc_f32(&qn).unwrap(), nv.alloc_f32(&kn).unwrap(), nv.alloc_f32(&cs).unwrap());
        let (gkd, gvd) = (nv.alloc(nt * nkv * hd * 2).unwrap(), nv.alloc(nt * nkv * hd * 2).unwrap());
        nv.muse_attn_prep(gq.into(), gk.into(), gv.into(), gqn.into(), gkn.into(), gcs.into(), gkd.into(), gvd.into(), nt, nh, nkv, hd, 1e-5, do_rope).unwrap();
        let got_gq = nv.download_f32(gq.into(), q.len()).unwrap();
        let mut got_gk = vec![0u8; nt * nkv * hd * 2];
        let mut got_gv = vec![0u8; nt * nkv * hd * 2];
        nv.download(gkd.into(), &mut got_gk).unwrap();
        nv.download(gvd.into(), &mut got_gv).unwrap();

        let dq = max_diff(&got_cq, &got_gq);
        assert!(dq < 1e-5, "muse_attn_prep q ({nt}, rope={do_rope}) diff={dq}");
        assert_eq!(got_cv, got_gv, "muse_attn_prep v f16 bytes differ");
        // Check k f16 values (within 1 ULP of f16)
        let kf = |b: &[u8]| b.chunks_exact(2).map(|c| decodrs_gguf::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect::<Vec<_>>();
        let dk = max_diff(&kf(&got_ck), &kf(&got_gk));
        assert!(dk < 2e-3, "muse_attn_prep k ({nt}, rope={do_rope}) diff={dk}");
    }

    // 2. muse_rms_add (dim = 6656, r=1 and r=17)
    for &nt in &[1usize, 17] {
        let dim = 6656;
        let o: Vec<f32> = (0..nt * dim).map(|_| lcg(&mut s)).collect();
        let w: Vec<f32> = (0..dim).map(|_| 1.0 + 0.1 * lcg(&mut s)).collect();
        let x: Vec<f32> = (0..nt * dim).map(|_| lcg(&mut s)).collect();
        let (co, cw, cx) = (cpu.alloc_f32(&o).unwrap(), cpu.alloc_f32(&w).unwrap(), cpu.alloc_f32(&x).unwrap());
        cpu.muse_rms_add(co.into(), cw.into(), cx.into(), nt, dim, 1e-8).unwrap();
        let got_c = cpu.download_f32(cx.into(), x.len()).unwrap();
        let (go, gw, gx) = (nv.alloc_f32(&o).unwrap(), nv.alloc_f32(&w).unwrap(), nv.alloc_f32(&x).unwrap());
        nv.muse_rms_add(go.into(), gw.into(), gx.into(), nt, dim, 1e-8).unwrap();
        let got_g = nv.download_f32(gx.into(), x.len()).unwrap();
        let d = max_diff(&got_c, &got_g);
        assert!(d < 1e-5, "muse_rms_add ({nt}) diff={d}");
    }

    // 3. attention_swa_gated (decode split-K with attn_merge_gate)
    let (nt, nkv_len, nh, nkv, hd, swa) = (1, 2500, 32, 2, 128, 2048);
    let q: Vec<f32> = (0..nt * nh * hd).map(|_| lcg(&mut s) * 0.5).collect();
    let gate: Vec<f32> = (0..nt * nh * hd).map(|_| lcg(&mut s)).collect();
    let kf: Vec<f32> = (0..nkv_len * nkv * hd).map(|_| lcg(&mut s) * 0.5).collect();
    let vf: Vec<f32> = (0..nkv_len * nkv * hd).map(|_| lcg(&mut s) * 0.5).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    let (cq, cg, ckf, cvf) = (cpu.alloc_f32(&q).unwrap(), cpu.alloc_f32(&gate).unwrap(), cpu.alloc_f32(&kf).unwrap(), cpu.alloc_f32(&vf).unwrap());
    let (ck, cv, co) = (cpu.alloc(kf.len() * 2).unwrap(), cpu.alloc(vf.len() * 2).unwrap(), cpu.alloc(nt * nh * hd * 4).unwrap());
    cpu.store_f16(ckf.into(), ck.into(), kf.len()).unwrap();
    cpu.store_f16(cvf.into(), cv.into(), vf.len()).unwrap();
    cpu.attention_swa_gated(&AttnArgs { q: cq.into(), k_cache: ck.into(), v_cache: cv.into(), out: co.into(), n_tok: nt, n_kv: nkv_len, n_head: nh, n_head_kv: nkv, hd, scale }, swa, Some(cg.into())).unwrap();
    let got_c = cpu.download_f32(co.into(), nt * nh * hd).unwrap();
    let (gq, gg, gkf, gvf) = (nv.alloc_f32(&q).unwrap(), nv.alloc_f32(&gate).unwrap(), nv.alloc_f32(&kf).unwrap(), nv.alloc_f32(&vf).unwrap());
    let (gk, gv, go) = (nv.alloc(kf.len() * 2).unwrap(), nv.alloc(vf.len() * 2).unwrap(), nv.alloc(nt * nh * hd * 4).unwrap());
    nv.store_f16(gkf.into(), gk.into(), kf.len()).unwrap();
    nv.store_f16(gvf.into(), gv.into(), vf.len()).unwrap();
    nv.attention_swa_gated(&AttnArgs { q: gq.into(), k_cache: gk.into(), v_cache: gv.into(), out: go.into(), n_tok: nt, n_kv: nkv_len, n_head: nh, n_head_kv: nkv, hd, scale }, swa, Some(gg.into())).unwrap();
    let got_g = nv.download_f32(go.into(), nt * nh * hd).unwrap();
    let d = max_diff(&got_c, &got_g);
    assert!(d < 5e-4, "attention_swa_gated diff={d}");
}
