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
