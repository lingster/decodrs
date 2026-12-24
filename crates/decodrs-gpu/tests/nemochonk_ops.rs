//! GPU vs CPU oracle tests for all NemoChonk ops.

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::{f32_to_f16, Rng};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, NemoGdpArgs, NemoIdxSelectArgs, NemoMoeRouteArgs, NemoSparseAttnArgs};

fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.uniform() * 2.0 - 1.0) * scale).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn nemochonk_gpu_ops_match_cpu() {
    let Some(mut gpu) = NvBackend::try_new() else {
        eprintln!("no CUDA GPU available; skipping");
        return;
    };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(42);

    // 1. nemo_hc_read_norm + nemo_hc_write
    {
        let (nt, ne, ns, eps) = (5, 3072, 3, 1e-5);
        let streams = rand_vec(&mut rng, nt * ns * ne, 1.0);
        let hc_w = rand_vec(&mut rng, ns, 0.5);
        let norm_w = rand_vec(&mut rng, ne, 1.0);
        let mix = rand_vec(&mut rng, ns * ns, 0.5);
        let write_w = rand_vec(&mut rng, ns, 0.5);
        let u = rand_vec(&mut rng, nt * ne, 1.0);

        let run = |be: &mut dyn Backend| -> (Vec<f32>, Vec<f32>) {
            let bs = be.alloc_f32(&streams).unwrap();
            let bhw = be.alloc_f32(&hc_w).unwrap();
            let bnw = be.alloc_f32(&norm_w).unwrap();
            let bo = be.alloc(nt * ne * 4).unwrap();
            be.nemo_hc_read_norm(bs.into(), bhw.into(), bnw.into(), bo.into(), nt, ne, ns, eps).unwrap();
            let out = be.download_f32(bo.into(), nt * ne).unwrap();
            let bm = be.alloc_f32(&mix).unwrap();
            let bww = be.alloc_f32(&write_w).unwrap();
            let bu = be.alloc_f32(&u).unwrap();
            be.nemo_hc_write(bs.into(), bm.into(), bww.into(), bu.into(), nt, ne, ns).unwrap();
            let s_after = be.download_f32(bs.into(), nt * ns * ne).unwrap();
            (out, s_after)
        };
        let (co, cs) = run(&mut cpu);
        let (go, gs) = run(&mut gpu);
        assert!(max_abs(&co, &go) < 1e-5, "hc_read_norm diff={}", max_abs(&co, &go));
        assert!(max_abs(&cs, &gs) < 1e-5, "hc_write diff={}", max_abs(&cs, &gs));
    }

    // 2. nemo_layer_norm (both dim=128 and dim=3072)
    for &dim in &[128usize, 3072] {
        let nr = 7;
        let x = rand_vec(&mut rng, nr * dim, 2.0);
        let w = rand_vec(&mut rng, dim, 1.0);
        let b = rand_vec(&mut rng, dim, 0.5);
        let run = |be: &mut dyn Backend| -> Vec<f32> {
            let bx = be.alloc_f32(&x).unwrap();
            let bw = be.alloc_f32(&w).unwrap();
            let bb = be.alloc_f32(&b).unwrap();
            let bo = be.alloc(nr * dim * 4).unwrap();
            be.nemo_layer_norm(bx.into(), bw.into(), bb.into(), bo.into(), nr, dim, 1e-5).unwrap();
            be.download_f32(bo.into(), nr * dim).unwrap()
        };
        let c = run(&mut cpu);
        let g = run(&mut gpu);
        assert!(max_abs(&c, &g) < 1e-5, "layer_norm({dim}) diff={}", max_abs(&c, &g));
    }

    // 3. nemo_relu_clamp_sqr
    {
        let n = 4096;
        let x = rand_vec(&mut rng, n, 25.0);
        let run = |be: &mut dyn Backend| -> Vec<f32> {
            let bx = be.alloc_f32(&x).unwrap();
            be.nemo_relu_clamp_sqr(bx.into(), n, 16.0).unwrap();
            be.download_f32(bx.into(), n).unwrap()
        };
        let c = run(&mut cpu);
        let g = run(&mut gpu);
        assert!(max_abs(&c, &g) < 2e-4, "relu_clamp_sqr diff={}", max_abs(&c, &g));
    }

    // 4. nemo_moe_route + nemo_moe_combine (512 experts, k=10, dim=768)
    {
        let (nt, n_exp, k, dim) = (4, 512, 10, 768);
        let logits = rand_vec(&mut rng, nt * n_exp, 3.0);
        let bias = rand_vec(&mut rng, n_exp, 0.2);
        let ey = rand_vec(&mut rng, nt * k * dim, 1.0);
        let run = |be: &mut dyn Backend| -> (Vec<u32>, Vec<f32>, Vec<f32>) {
            let bl = be.alloc_f32(&logits).unwrap();
            let bb = be.alloc_f32(&bias).unwrap();
            let bi = be.alloc(nt * k * 4).unwrap();
            let bw = be.alloc(nt * k * 4).unwrap();
            be.nemo_moe_route(&NemoMoeRouteArgs {
                logits: bl.into(),
                bias: Some(bb.into()),
                ids: bi.into(),
                wts: bw.into(),
                n_tok: nt,
                n_exp,
                k,
                scale: 2.5,
                norm: true,
                bias_on_logits: false,
            })
            .unwrap();
            let mut ib = vec![0u8; nt * k * 4];
            be.download(bi.into(), &mut ib).unwrap();
            let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let wts = be.download_f32(bw.into(), nt * k).unwrap();
            let bey = be.alloc_f32(&ey).unwrap();
            let bo = be.alloc(nt * dim * 4).unwrap();
            be.nemo_moe_combine(bey.into(), bw.into(), bo.into(), nt, k, dim).unwrap();
            let out = be.download_f32(bo.into(), nt * dim).unwrap();
            (ids, wts, out)
        };
        let (ci, cw, co) = run(&mut cpu);
        let (gi, gw, go) = run(&mut gpu);
        assert_eq!(ci, gi, "moe_route ids mismatch");
        assert!(max_abs(&cw, &gw) < 1e-5, "moe_route wts diff={}", max_abs(&cw, &gw));
        assert!(max_abs(&co, &go) < 1e-5, "moe_combine diff={}", max_abs(&co, &go));
    }

    // 5. nemo_gdp (real NemoChonk head dims: h=4, d=128, v=64, r=3, nt=5)
    {
        let (nt, h, d, v, r) = (5, 4, 128, 64, 3);
        let ch = h * d * (1 + r) + h * v * r;
        let qkv = rand_vec(&mut rng, nt * ch, 0.5);
        let gate = rand_vec(&mut rng, nt * h * v, 1.0);
        let alpha = rand_vec(&mut rng, nt * h, 1.0);
        let beta = rand_vec(&mut rng, nt * r * h, 1.0);
        let dt_b = rand_vec(&mut rng, h, 0.2);
        let av = (0..h).map(|_| -0.5 - rng.uniform()).collect::<Vec<_>>();
        let nw = rand_vec(&mut rng, h * v, 1.0);
        let st0 = rand_vec(&mut rng, h * v * d, 0.2);
        let run = |be: &mut dyn Backend| -> (Vec<f32>, Vec<f32>) {
            let bqkv = be.alloc_f32(&qkv).unwrap();
            let bg = be.alloc_f32(&gate).unwrap();
            let ba = be.alloc_f32(&alpha).unwrap();
            let bb = be.alloc_f32(&beta).unwrap();
            let bdt = be.alloc_f32(&dt_b).unwrap();
            let bav = be.alloc_f32(&av).unwrap();
            let bnw = be.alloc_f32(&nw).unwrap();
            let bst = be.alloc_f32(&st0).unwrap();
            let bo = be.alloc(nt * h * v * 4).unwrap();
            be.nemo_gdp(&NemoGdpArgs {
                qkv: bqkv.into(),
                gate: bg.into(),
                alpha: ba.into(),
                beta: bb.into(),
                dt_bias: bdt.into(),
                a: bav.into(),
                norm: bnw.into(),
                state: bst.into(),
                out: bo.into(),
                n_tok: nt,
                h,
                d,
                v,
                r,
                decay_min: -4.0,
                eps_l2: 1e-6,
                eps_norm: 1e-5,
            })
            .unwrap();
            (
                be.download_f32(bo.into(), nt * h * v).unwrap(),
                be.download_f32(bst.into(), h * v * d).unwrap(),
            )
        };
        let (co, cs) = run(&mut cpu);
        let (go, gs) = run(&mut gpu);
        assert!(max_abs(&co, &go) < 5e-5, "nemo_gdp out diff={}", max_abs(&co, &go));
        assert!(max_abs(&cs, &gs) < 5e-5, "nemo_gdp state diff={}", max_abs(&cs, &gs));
    }

    // 6. nemo_idx_select + nemo_mqa_sparse (crossing top_k=64 with n_kv=300, nt=6, hd=256, nh=16)
    {
        let (nt, n_kv, idx_h, idx_d, top_k, nh, hd) = (6, 300, 4, 128, 64, 16, 256);
        let q_idx = rand_vec(&mut rng, nt * idx_h * idx_d, 0.5);
        let k_idx = rand_vec(&mut rng, n_kv * idx_d, 0.5);
        let w_idx = rand_vec(&mut rng, nt * idx_h, 1.0); // includes negative weights!
        let q = rand_vec(&mut rng, nt * nh * hd, 0.3);
        let kf = rand_vec(&mut rng, n_kv * hd, 0.3);
        let vf = rand_vec(&mut rng, n_kv * hd, 0.3);
        let mut kb = Vec::with_capacity(n_kv * hd * 2);
        let mut vb = Vec::with_capacity(n_kv * hd * 2);
        for (&a, &b) in kf.iter().zip(&vf) {
            kb.extend_from_slice(&f32_to_f16(a).to_le_bytes());
            vb.extend_from_slice(&f32_to_f16(b).to_le_bytes());
        }
        let w_scale = 1.0 / ((idx_h * idx_d) as f32).sqrt();
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let run = |be: &mut dyn Backend| -> (Vec<u32>, Vec<f32>) {
            let bqi = be.alloc_f32(&q_idx).unwrap();
            let bki = be.alloc_f32(&k_idx).unwrap();
            let bwi = be.alloc_f32(&w_idx).unwrap();
            let bsel = be.alloc(nt * top_k * 4).unwrap();
            be.nemo_idx_select(&NemoIdxSelectArgs {
                q_idx: bqi.into(),
                k_cache: bki.into(),
                w_idx: bwi.into(),
                sel: bsel.into(),
                n_tok: nt,
                n_kv,
                idx_h,
                idx_d,
                top_k,
                w_scale,
            })
            .unwrap();
            let mut sb = vec![0u8; nt * top_k * 4];
            be.download(bsel.into(), &mut sb).unwrap();
            let sel: Vec<u32> = sb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

            let bq = be.alloc_f32(&q).unwrap();
            let bk = be.alloc(kb.len()).unwrap();
            let bv = be.alloc(vb.len()).unwrap();
            be.upload(bk.into(), &kb).unwrap();
            be.upload(bv.into(), &vb).unwrap();
            let bo = be.alloc(nt * nh * hd * 4).unwrap();
            be.nemo_mqa_sparse(&NemoSparseAttnArgs {
                q: bq.into(),
                k_cache: bk.into(),
                v_cache: bv.into(),
                sel: bsel.into(),
                out: bo.into(),
                n_tok: nt,
                n_kv,
                n_head: nh,
                hd,
                top_k,
                scale: attn_scale,
            })
            .unwrap();
            let out = be.download_f32(bo.into(), nt * nh * hd).unwrap();
            (sel, out)
        };
        let (cs, co) = run(&mut cpu);
        let (gs, go) = run(&mut gpu);
        assert_eq!(cs, gs, "nemo_idx_select indices mismatch");
        assert!(max_abs(&co, &go) < 5e-5, "nemo_mqa_sparse diff={}", max_abs(&co, &go));
    }

    // 7. Fused MoE/mHC glue kernels at real 95B dimensions (ne=3072, ns=3, lat=768, k=10)
    {
        let nt = 5;
        let ne = 3072;
        let ns = 3;
        let lat = 768;
        let k = 10;
        let streams = rng.normals(nt * ns * ne, 0.5);
        let hcw1 = vec![0.3, 0.5, 0.2];
        let hcw2 = vec![0.4, 0.1, 0.5];
        let nw1 = rng.normals(ne, 1.0);
        let nw2 = rng.normals(ne, 1.0);
        let mix = vec![0.8, 0.1, 0.1, 0.2, 0.7, 0.1, 0.1, 0.2, 0.7];
        let ww = vec![0.5, 0.3, 0.2];
        let u = rng.normals(nt * ne, 0.5);
        let add_b = rng.normals(nt * ne, 0.5);
        let exp_y = rng.normals(nt * k * lat, 0.5);
        let wts = rng.normals(nt * k, 0.2);
        let lat_nw = rng.normals(lat, 1.0);

        let run = |be: &mut dyn Backend| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let bs = be.alloc_f32(&streams).unwrap();
            let bh1 = be.alloc_f32(&hcw1).unwrap();
            let bh2 = be.alloc_f32(&hcw2).unwrap();
            let bn1 = be.alloc_f32(&nw1).unwrap();
            let bn2 = be.alloc_f32(&nw2).unwrap();
            let bo1 = be.alloc(nt * ne * 4).unwrap();
            let bo2 = be.alloc(nt * ne * 4).unwrap();
            be.nemo_hc_read_norm_dual(bs.into(), bh1.into(), bn1.into(), bo1.into(), bh2.into(), bn2.into(), bo2.into(), nt, ne, ns, 1e-5).unwrap();
            let o1 = be.download_f32(bo1.into(), nt * ne).unwrap();
            let o2 = be.download_f32(bo2.into(), nt * ne).unwrap();

            let bm = be.alloc_f32(&mix).unwrap();
            let bww = be.alloc_f32(&ww).unwrap();
            let bu = be.alloc_f32(&u).unwrap();
            let bo3 = be.alloc(nt * ne * 4).unwrap();
            be.nemo_hc_write_read_norm(bs.into(), bm.into(), bww.into(), bu.into(), bh2.into(), bn2.into(), bo3.into(), nt, ne, ns, 1e-5).unwrap();
            let s_after_wrn = be.download_f32(bs.into(), nt * ns * ne).unwrap();
            let o3 = be.download_f32(bo3.into(), nt * ne).unwrap();

            let bb = be.alloc_f32(&add_b).unwrap();
            be.nemo_hc_write_add(bs.into(), bm.into(), bww.into(), bu.into(), bb.into(), nt, ne, ns).unwrap();
            let s_after_wa = be.download_f32(bs.into(), nt * ns * ne).unwrap();

            let bey = be.alloc_f32(&exp_y).unwrap();
            let bwts = be.alloc_f32(&wts).unwrap();
            let blnw = be.alloc_f32(&lat_nw).unwrap();
            let blo = be.alloc(nt * lat * 4).unwrap();
            be.nemo_moe_combine_norm(bey.into(), bwts.into(), blnw.into(), blo.into(), nt, k, lat, 1e-5).unwrap();
            let lo = be.download_f32(blo.into(), nt * lat).unwrap();

            (o1, o2, s_after_wrn, o3, s_after_wa, lo)
        };
        let (c1, c2, cs1, c3, cs2, clo) = run(&mut cpu);
        let (g1, g2, gs1, g3, gs2, glo) = run(&mut gpu);
        assert!(max_abs(&c1, &g1) < 1e-5, "dual o1 diff={}", max_abs(&c1, &g1));
        assert!(max_abs(&c2, &g2) < 1e-5, "dual o2 diff={}", max_abs(&c2, &g2));
        assert!(max_abs(&cs1, &gs1) < 1e-5, "wrn streams diff={}", max_abs(&cs1, &gs1));
        assert!(max_abs(&c3, &g3) < 1e-5, "wrn out diff={}", max_abs(&c3, &g3));
        assert!(max_abs(&cs2, &gs2) < 1e-5, "write_add streams diff={}", max_abs(&cs2, &gs2));
        assert!(max_abs(&clo, &glo) < 1e-5, "combine_norm diff={}", max_abs(&clo, &glo));

        // Real 512-expert top-10 single-warp router (nemo_moe_route_512)
        let r_logits = rng.normals(nt * 512, 1.0);
        let r_bias = rng.normals(512, 0.2);
        let run_r = |be: &mut dyn Backend| -> (Vec<u32>, Vec<f32>) {
            let bl = be.alloc_f32(&r_logits).unwrap();
            let bb = be.alloc_f32(&r_bias).unwrap();
            let bi = be.alloc(nt * k * 4).unwrap();
            let bw = be.alloc(nt * k * 4).unwrap();
            be.nemo_moe_route(&NemoMoeRouteArgs {
                logits: bl.into(),
                bias: Some(bb.into()),
                ids: bi.into(),
                wts: bw.into(),
                n_tok: nt,
                n_exp: 512,
                k,
                scale: 3.16,
                norm: true,
                bias_on_logits: false,
            })
            .unwrap();
            let mut ib = vec![0u8; nt * k * 4];
            be.download(bi.into(), &mut ib).unwrap();
            let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let wts = be.download_f32(bw.into(), nt * k).unwrap();
            (ids, wts)
        };
        let (ci, cw) = run_r(&mut cpu);
        let (gi, gw) = run_r(&mut gpu);
        assert_eq!(ci, gi, "nemo_moe_route_512 ids mismatch");
        assert!(max_abs(&cw, &gw) < 1e-5, "nemo_moe_route_512 wts diff={}", max_abs(&cw, &gw));
    }
}
