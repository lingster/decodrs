//! Fused gemma4 glue ops (`kernels/gemma_fused.ptx`): the NVIDIA
//! single-launch kernels against the definition, i.e. the CPU backend
//! running the trait's default bodies (sequences of primitive ops), and
//! against the NVIDIA primitive kernels themselves.
mod common;
use bonsai_gpu::host::{f16_to_f32, f32_to_f16, Rng};
use bonsai_gpu::{AttnPrepArgs, Backend, NormKind};
use common::*;

fn dl_f16(be: &mut dyn Backend, b: bonsai_gpu::Buf, n: usize) -> Vec<f32> {
    let mut raw = vec![0u8; n * 2];
    be.download(b.into(), &mut raw).unwrap();
    raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

#[test]
fn norm_add_norm_matches_definition() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(301);
    // gemma4's residual width at one token and a batch; widths that use the
    // 32-, 256- and 1024-thread blocks; a width that is not a multiple of 32
    for (n_tok, dim) in [(1usize, 3840usize), (5, 3840), (256, 3840), (3, 256), (2, 1280), (2, 100), (1, 5120)] {
        let t = rng.normals(n_tok * dim, 40.0);
        let x = rng.normals(n_tok * dim, 3.0);
        let (w1, w2) = (rng.normals(dim, 1.0), rng.normals(dim, 1.0));
        for (s, with_next) in [(1.0f32, true), (0.37, true), (0.37, false), (1.0, false)] {
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let (bt, bx, b1, b2) = (be.alloc_f32(&t).unwrap(), be.alloc(n_tok * dim * 4 + 8).unwrap(), be.alloc_f32(&w1).unwrap(), be.alloc_f32(&w2).unwrap());
                be.upload_f32(bx.at(4), &x).unwrap();
                let h = be.alloc(n_tok * dim * 4 + 8).unwrap();
                be.norm_add_norm(bt.into(), b1.into(), bx.at(4), s, with_next.then_some((b2.into(), h.at(4))), n_tok, dim, 1e-6).unwrap();
                let r = (be.download_f32(bx.into(), n_tok * dim + 2).unwrap(), be.download_f32(h.into(), n_tok * dim + 2).unwrap());
                for b in [bt, bx, b1, b2, h] {
                    be.free(b).unwrap();
                }
                r
            });
            let what = format!("norm_add_norm n_tok={n_tok} dim={dim} s={s} next={with_next}");
            assert_close(&format!("{what} (x)"), &g.0, &c.0, 1e-5, 1e-5 * rms(&c.0));
            assert_close(&format!("{what} (h)"), &g.1, &c.1, 2e-5, 2e-5 * rms(&c.1));
            if !with_next {
                assert!(g.1.iter().all(|v| *v == 0.0), "{what}: wrote the absent norm output");
            }
            let e = n_tok * dim + 1;
            assert!(g.0[0] == 0.0 && g.0[e] == 0.0 && g.1[0] == 0.0 && g.1[e] == 0.0, "{what}: wrote outside the output");
        }
    }
    // against the primitive kernels on the same device: the same bits
    let (n_tok, dim) = (3usize, 3840usize);
    let (t, x, w1, w2) = (rng.normals(n_tok * dim, 40.0), rng.normals(n_tok * dim, 3.0), rng.normals(dim, 1.0), rng.normals(dim, 1.0));
    let mut run = |fused: bool| {
        let be = &mut nv;
        let (bt, bx, b1, b2) = (be.alloc_f32(&t).unwrap(), be.alloc_f32(&x).unwrap(), be.alloc_f32(&w1).unwrap(), be.alloc_f32(&w2).unwrap());
        let h = be.alloc(n_tok * dim * 4).unwrap();
        if fused {
            be.norm_add_norm(bt.into(), b1.into(), bx.into(), 0.37, Some((b2.into(), h.into())), n_tok, dim, 1e-6).unwrap();
        } else {
            be.norm(NormKind::Rms, bt.into(), dim, bt.into(), n_tok, dim, Some(b1.into()), 1e-6).unwrap();
            be.add(bx.into(), bt.into(), bx.into(), n_tok * dim).unwrap();
            be.scale(bx.into(), bx.into(), n_tok * dim, 0.37).unwrap();
            be.norm(NormKind::Rms, bx.into(), dim, h.into(), n_tok, dim, Some(b2.into()), 1e-6).unwrap();
        }
        (be.download_f32(bx.into(), n_tok * dim).unwrap(), be.download_f32(h.into(), n_tok * dim).unwrap())
    };
    assert_eq!(run(true), run(false), "norm_add_norm: fused and primitive kernels differ in bits");
}

#[test]
fn attn_prep_matches_definition() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(302);
    // (n_tok, n_head, n_head_kv, hd, n_rot, v_from_k): gemma4's sliding-window
    // and full layers at one token and a batch; the synthetic model's
    // shapes; a partial rotation; no rotation; a head that is not a multiple of 32
    for (n_tok, nh, nkv, hd, n_rot, v_from_k) in [
        (1usize, 16usize, 8usize, 256usize, 256usize, false),
        (37, 16, 8, 256, 256, false),
        (1, 16, 1, 512, 512, true),
        (9, 16, 1, 512, 512, true),
        (3, 4, 2, 64, 64, false),
        (3, 4, 1, 128, 128, true),
        (2, 6, 3, 256, 64, false),
        (2, 4, 2, 96, 0, false),
        (2, 3, 3, 40, 24, true),
    ] {
        let (nq, nk) = (n_tok * nh * hd, n_tok * nkv * hd);
        let (q, k, v) = (rng.normals(nq, 7.0), rng.normals(nk, 0.3), rng.normals(nk, 5.0));
        let (qw, kw) = (rng.normals(hd, 1.0), rng.normals(hd, 1.0));
        let cs: Vec<f32> = (0..n_tok * n_rot / 2).flat_map(|i| { let th = i as f32 * 0.37; [th.cos(), th.sin()] }).collect();
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let bq = be.alloc(nq * 4 + 8).unwrap();
            be.upload_f32(bq.at(4), &q).unwrap();
            let (bk, bv, bqw, bkw, bcs) = (be.alloc_f32(&k).unwrap(), be.alloc_f32(&v).unwrap(), be.alloc_f32(&qw).unwrap(), be.alloc_f32(&kw).unwrap(), be.alloc_f32(&cs).unwrap());
            let (kd, vd) = (be.alloc(nk * 2 + 4).unwrap(), be.alloc(nk * 2 + 4).unwrap());
            be.attn_prep(&AttnPrepArgs { q: bq.at(4), k: bk.into(), v: bv.into(), v_from_k, q_norm: bqw.into(), k_norm: bkw.into(), cs: bcs.into(), n_rot, k_dst: kd.at(2), v_dst: vd.at(2), n_tok, n_head: nh, n_head_kv: nkv, hd, eps: 1e-6 }).unwrap();
            let r = (be.download_f32(bq.into(), nq + 2).unwrap(), dl_f16(be, kd, nk + 2), dl_f16(be, vd, nk + 2));
            for b in [bq, bk, bv, bqw, bkw, bcs, kd, vd] {
                be.free(b).unwrap();
            }
            r
        });
        let what = format!("attn_prep n_tok={n_tok} nh={nh} nkv={nkv} hd={hd} n_rot={n_rot} v_from_k={v_from_k}");
        assert_close(&format!("{what} (q)"), &g.0, &c.0, 2e-5, 2e-5 * rms(&c.0));
        // f16: a 1e-7 difference before rounding can land on the next half (1e-3 relative)
        assert_close(&format!("{what} (k)"), &g.1, &c.1, 1.1e-3, 1e-4 * rms(&c.1));
        assert_close(&format!("{what} (v)"), &g.2, &c.2, 1.1e-3, 1e-4 * rms(&c.2));
        assert!(g.0[0] == 0.0 && g.0[nq + 1] == 0.0 && g.1[0] == 0.0 && g.1[nk + 1] == 0.0 && g.2[0] == 0.0 && g.2[nk + 1] == 0.0, "{what}: wrote outside the output");
        assert!(rms(&c.1) > 0.01 && rms(&c.2) > 0.01, "{what}: degenerate case");
    }
    let _ = f32_to_f16;
}

#[test]
fn geglu_rows_matches_definition() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(303);
    for (n_tok, dim) in [(1usize, 15360usize), (3, 15360), (5, 512), (7, 33)] {
        let gu = rng.normals(n_tok * 2 * dim, 3.0);
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let bg = be.alloc_f32(&gu).unwrap();
            let y = be.alloc(n_tok * dim * 4 + 8).unwrap();
            be.geglu_rows(bg.into(), y.at(4), n_tok, dim).unwrap();
            let r = (be.download_f32(y.into(), n_tok * dim + 2).unwrap(), be.download_f32(bg.into(), n_tok * 2 * dim).unwrap());
            be.free(bg).unwrap();
            be.free(y).unwrap();
            r
        });
        let what = format!("geglu_rows n_tok={n_tok} dim={dim}");
        // as gelu_mul: ex2.approx is within 2 ulp
        assert_close(&what, &g.0, &c.0, 1e-5, 1e-6);
        assert_eq!(g.1, gu, "{what}: input modified");
        assert!(g.0[0] == 0.0 && g.0[n_tok * dim + 1] == 0.0, "{what}: wrote outside the output");
    }
}

#[test]
fn round_q8_matches_definition() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(304);
    for (n, block) in [(3840usize, 32usize), (3840, 256), (5 * 15360, 32), (2 * 8192, 256), (64, 64)] {
        // outliers, like the model's activations; one block of zeros; exact ties
        let mut x = rng.normals(n, 1.0);
        for i in (0..n).step_by(97) {
            x[i] *= 300.0;
        }
        if n >= 2 * block {
            x[block..2 * block].iter_mut().for_each(|v| *v = 0.0);
        }
        x[0] = 127.0;
        x[1] = 0.5;
        x[2] = 1.5;
        x[3] = -2.5;
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let b = be.alloc(n * 4 + 8).unwrap();
            be.upload_f32(b.at(4), &x).unwrap();
            be.round_q8(b.at(4), n, block).unwrap();
            let r = be.download_f32(b.into(), n + 2).unwrap();
            be.free(b).unwrap();
            r
        });
        assert_eq!(g, c, "round_q8 n={n} block={block}");
        // at most 255 levels per block, small values gone
        for (b, xb) in c[1..n + 1].chunks(block).zip(x.chunks(block)) {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(b.iter().zip(xb).all(|(r, v)| (r - v).abs() <= amax / 254.0 * 1.001), "round_q8: more than half a step off");
            assert!(b.iter().zip(xb).all(|(r, v)| v.abs() >= amax / 254.0 * 0.999 || *r == 0.0), "round_q8: a value below half a step survived");
        }
    }
}
