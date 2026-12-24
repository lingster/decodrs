//! `bench -- nemochonk [--only SUBSTR] [--rs 1,256] [--json F]`:
//! NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS real kernel shapes on RTX 3090:
//!   - Householder-3 GDP recurrence (`h=24, d=128, v=64, r=3`, 32 layers)
//!   - GDP QKV projection (`16896 x 3072` `Q6_K`, 32 layers — 32.5% of decode bytes)
//!   - Shared expert up/down (`4096 x 3072` & `3072 x 4096` `Q6_K`, 28 layers — 14% of decode)
//!   - Output head (`262144 x 3072` `Q5_K` — 13% of decode)
//!   - Lightning Indexer selection (`idx_h=4, idx_d=128, depth=8192, top_k=2048`, 8 layers)
//!   - MQA dense (`depth=2048`) & sparse (`depth=8192, top_k=2048`) at `nh=16, nkv=1, hd=256`
//!   - 512-expert latent MoE (`768 -> 4096 -> 768`, `k=10`) in `IQ3_XXS`, `MXFP4`, `IQ3_S`, `Q2_K`
//!   - 3-stream mHC (`hc_read_norm` + `hc_write`) and MoE router (`512 -> 10`)
use super::{Rec, Report};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{
    AttnArgs, Backend, NemoGdpArgs, NemoIdxSelectArgs, NemoMoeRouteArgs, NemoSparseAttnArgs,
};

const CEILING: f64 = 828.0;

const NE: usize = 3072;
const NS: usize = 3;
const VOCAB: usize = 262_144;
const SSM_H: usize = 24;
const SSM_D: usize = 128;
const SSM_V: usize = 64;
const SSM_R: usize = 3;
const SSM_CH: usize = SSM_H * SSM_D * (1 + SSM_R) + SSM_H * SSM_V * SSM_R; // 16896
const NH: usize = 16;
const HD: usize = 256;
const IDX_H: usize = 4;
const IDX_D: usize = 128;
const TOP_K: usize = 2048;
const LAT: usize = 768;
const NFF_EXP: usize = 4096;
const N_EXP: usize = 512;
const K_EXP: usize = 10;

fn bench_linear(
    nv: &mut NvBackend,
    rep: &mut Report,
    rng: &mut Rng,
    name: &str,
    fmt: QFmt,
    m: usize,
    k: usize,
    rs: &[usize],
) {
    let max_r = rs.iter().copied().max().unwrap_or(1);
    let x = nv.alloc_f32(&rng.normals(max_r * k, 0.5)).unwrap();
    let y = nv.alloc(max_r * m * 4).unwrap();
    let w = nv
        .load_qmat(fmt, &random_matrix(fmt, rng, m, k, 1), m, k, 1, None)
        .unwrap();
    let bytes = fmt.device_mat_bytes(m, k) as f64;
    for &r in rs {
        let reps = if r <= 4 { 40 } else { 8 };
        let s = rep.time(nv, reps, |nv| nv.linear_q(&w, x.into(), y.into(), r).unwrap());
        let gbs = bytes / s / 1e9;
        println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
        rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
    }
    nv.free(w.buf).unwrap();
    nv.free(x).unwrap();
    nv.free(y).unwrap();
}

fn bench_moe(
    nv: &mut NvBackend,
    rep: &mut Report,
    rng: &mut Rng,
    name: &str,
    up_fmt: QFmt,
    dn_fmt: QFmt,
    rs: &[usize],
) {
    let max_r = rs.iter().copied().max().unwrap_or(1);
    let up = nv
        .load_qmat(
            up_fmt,
            &random_matrix(up_fmt, rng, NFF_EXP, LAT, N_EXP),
            NFF_EXP,
            LAT,
            N_EXP,
            None,
        )
        .unwrap();
    let dn = nv
        .load_qmat(
            dn_fmt,
            &random_matrix(dn_fmt, rng, LAT, NFF_EXP, N_EXP),
            LAT,
            NFF_EXP,
            N_EXP,
            None,
        )
        .unwrap();
    let lat_in = nv.alloc_f32(&rng.normals(max_r * LAT, 0.5)).unwrap();
    let act = nv.alloc(max_r * K_EXP * NFF_EXP * 4).unwrap();
    let ey = nv.alloc(max_r * K_EXP * LAT * 4).unwrap();
    let out = nv.alloc(max_r * LAT * 4).unwrap();
    let mut ids_host = Vec::with_capacity(max_r * K_EXP);
    for t in 0..max_r {
        for j in 0..K_EXP {
            ids_host.push(((t * 17 + j * 43) % N_EXP) as u32);
        }
    }
    let ids = nv.alloc(max_r * K_EXP * 4).unwrap();
    nv.upload(ids.into(), decodrs_gpu::host::u32_bytes(&ids_host))
        .unwrap();
    let wts = nv.alloc_f32(&vec![0.1f32; max_r * K_EXP]).unwrap();
    let one_up = up_fmt.device_mat_bytes(NFF_EXP, LAT) as f64;
    let one_dn = dn_fmt.device_mat_bytes(LAT, NFF_EXP) as f64;
    for &r in rs {
        let reps = if r <= 4 { 40 } else { 8 };
        let s = rep.time(nv, reps, |nv| {
            nv.linear_q_experts(&up, lat_in.into(), false, ids.into(), K_EXP, act.into(), r)
                .unwrap();
            nv.nemo_experts_rcsqr_down(&dn, act.into(), ids.into(), K_EXP, ey.into(), r, 16.0)
                .unwrap();
            nv.nemo_moe_combine(ey.into(), wts.into(), out.into(), r, K_EXP, LAT)
                .unwrap();
        });
        let active = if r == 1 { K_EXP } else { (r * K_EXP).min(N_EXP) };
        let bytes = active as f64 * (one_up + one_dn);
        let gbs = bytes / s / 1e9;
        println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
        rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
    }
    for b in [up.buf, dn.buf, lat_in, act, ey, out, ids, wts] {
        nv.free(b).unwrap();
    }
}

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize]) {
    let want = |name: &str| only.is_none_or(|f| name.contains(f));
    let mut rng = Rng(0x4E45_4D4F_3935_4237);
    let max_r = rs.iter().copied().max().unwrap_or(1);

    println!("{:<36} {:>4} {:>10} {:>8} {:>7}", "kernel", "rows", "us", "GB/s", "%ceil");

    // 1. Householder-3 GDP recurrence (32 layers)
    let name = "nemo/gdp_rec";
    if want(name) {
        let qkv = nv.alloc_f32(&rng.normals(max_r * SSM_CH, 0.3)).unwrap();
        let gate = nv.alloc_f32(&rng.normals(max_r * SSM_H * SSM_V, 0.5)).unwrap();
        let alpha = nv.alloc_f32(&rng.normals(max_r * SSM_H, 0.5)).unwrap();
        let beta = nv.alloc_f32(&rng.normals(max_r * SSM_R * SSM_H, 0.5)).unwrap();
        let dt_b = nv.alloc_f32(&rng.normals(SSM_H, 0.2)).unwrap();
        let av = nv.alloc_f32(&vec![-0.5f32; SSM_H]).unwrap();
        let nw = nv.alloc_f32(&vec![1.0f32; SSM_H * SSM_V]).unwrap();
        let state = nv.alloc_f32(&rng.normals(SSM_H * SSM_V * SSM_D, 0.1)).unwrap();
        let out = nv.alloc(max_r * SSM_H * SSM_V * 4).unwrap();
        let st_bytes = (SSM_H * SSM_V * SSM_D * 4 * 2) as f64;
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 8 };
            let args = NemoGdpArgs {
                qkv: qkv.into(),
                gate: gate.into(),
                alpha: alpha.into(),
                beta: beta.into(),
                dt_bias: dt_b.into(),
                a: av.into(),
                norm: nw.into(),
                state: state.into(),
                out: out.into(),
                n_tok: r,
                h: SSM_H,
                d: SSM_D,
                v: SSM_V,
                r: SSM_R,
                decay_min: -4.0,
                eps_l2: 1e-6,
                eps_norm: 1e-5,
            };
            let s = rep.time(nv, reps, |nv| nv.nemo_gdp(&args).unwrap());
            let bytes = st_bytes + (r * (SSM_CH + 2 * SSM_H * SSM_V) * 4) as f64;
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        for b in [qkv, gate, alpha, beta, dt_b, av, nw, state, out] {
            nv.free(b).unwrap();
        }
    }

    // 2. Real-GGUF dominant dense linear projections (Q6_K = 51.7%, Q5_K = 15.5%, Q8_0 = 11.0% of decode bytes)
    if want("nemo/gdp_qkv_q6k") {
        bench_linear(nv, rep, &mut rng, "nemo/gdp_qkv_q6k", QFmt::Q6K, SSM_CH, NE, rs);
    }
    if want("nemo/shexp_up_q6k") {
        bench_linear(nv, rep, &mut rng, "nemo/shexp_up_q6k", QFmt::Q6K, NFF_EXP, NE, rs);
    }
    if want("nemo/shexp_dn_q6k") {
        bench_linear(nv, rep, &mut rng, "nemo/shexp_dn_q6k", QFmt::Q6K, NE, NFF_EXP, rs);
    }
    if want("nemo/lm_head_q5k") {
        bench_linear(nv, rep, &mut rng, "nemo/lm_head_q5k", QFmt::Q5K, VOCAB, NE, rs);
    }
    if want("nemo/gdp_out_q8") {
        bench_linear(nv, rep, &mut rng, "nemo/gdp_out_q8", QFmt::Q8_0, NE, SSM_H * SSM_V, rs);
    }

    // 3. Lightning Indexer select (depth=8192, top_k=2048, 8 layers)
    let name = "nemo/idx_select_d8k";
    if want(name) {
        let depth = 8192usize;
        let q_idx = nv.alloc_f32(&rng.normals(max_r * IDX_H * IDX_D, 0.5)).unwrap();
        let k_cache = nv.alloc_f32(&rng.normals(depth * IDX_D, 0.5)).unwrap();
        let w_idx = nv.alloc_f32(&rng.normals(max_r * IDX_H, 0.5)).unwrap();
        let sel = nv.alloc(max_r * TOP_K * 4).unwrap();
        let w_scale = 1.0 / ((IDX_H * IDX_D) as f32).sqrt();
        let bytes = (depth * IDX_D * 4) as f64;
        for &r in rs {
            let reps = if r <= 4 { 30 } else { 4 };
            let args = NemoIdxSelectArgs {
                q_idx: q_idx.into(),
                k_cache: k_cache.into(),
                w_idx: w_idx.into(),
                sel: sel.into(),
                n_tok: r,
                n_kv: depth,
                idx_h: IDX_H,
                idx_d: IDX_D,
                top_k: TOP_K,
                w_scale,
            };
            let s = rep.time(nv, reps, |nv| nv.nemo_idx_select(&args).unwrap());
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        for b in [q_idx, k_cache, w_idx, sel] {
            nv.free(b).unwrap();
        }
    }

    // 4. MQA dense (depth=2048) and MQA sparse (depth=8192, top_k=2048) (8 layers)
    let name = "nemo/mqa_dense_d2k";
    if want(name) {
        let depth = 2048usize;
        let q = nv.alloc_f32(&rng.normals(max_r * NH * HD, 0.3)).unwrap();
        let kf = nv.alloc_f32(&rng.normals(depth * HD, 0.3)).unwrap();
        let vf = nv.alloc_f32(&rng.normals(depth * HD, 0.3)).unwrap();
        let kc = nv.alloc(depth * HD * 2).unwrap();
        let vc = nv.alloc(depth * HD * 2).unwrap();
        nv.store_f16(kf.into(), kc.into(), depth * HD).unwrap();
        nv.store_f16(vf.into(), vc.into(), depth * HD).unwrap();
        let out = nv.alloc(max_r * NH * HD * 4).unwrap();
        let bytes = (2 * depth * HD * 2) as f64;
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 8 };
            let args = AttnArgs {
                q: q.into(),
                k_cache: kc.into(),
                v_cache: vc.into(),
                out: out.into(),
                n_tok: r,
                n_kv: depth,
                n_head: NH,
                n_head_kv: 1,
                hd: HD,
                scale: 1.0 / (HD as f32).sqrt(),
            };
            let s = rep.time(nv, reps, |nv| nv.attention(&args).unwrap());
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        for b in [q, kf, vf, kc, vc, out] {
            nv.free(b).unwrap();
        }
    }

    let name = "nemo/mqa_sparse_d8k";
    if want(name) {
        let depth = 8192usize;
        let q = nv.alloc_f32(&rng.normals(max_r * NH * HD, 0.3)).unwrap();
        let kf = nv.alloc_f32(&rng.normals(depth * HD, 0.3)).unwrap();
        let vf = nv.alloc_f32(&rng.normals(depth * HD, 0.3)).unwrap();
        let kc = nv.alloc(depth * HD * 2).unwrap();
        let vc = nv.alloc(depth * HD * 2).unwrap();
        nv.store_f16(kf.into(), kc.into(), depth * HD).unwrap();
        nv.store_f16(vf.into(), vc.into(), depth * HD).unwrap();
        let mut sel_host = Vec::with_capacity(max_r * TOP_K);
        for _ in 0..max_r {
            for k in 0..TOP_K {
                sel_host.push((k * 4) as u32);
            }
        }
        let sel = nv.alloc(max_r * TOP_K * 4).unwrap();
        nv.upload(sel.into(), decodrs_gpu::host::u32_bytes(&sel_host)).unwrap();
        let out = nv.alloc(max_r * NH * HD * 4).unwrap();
        let bytes = (2 * TOP_K * HD * 2) as f64;
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 4 };
            let args = NemoSparseAttnArgs {
                q: q.into(),
                k_cache: kc.into(),
                v_cache: vc.into(),
                sel: sel.into(),
                out: out.into(),
                n_tok: r,
                n_kv: depth,
                n_head: NH,
                hd: HD,
                top_k: TOP_K,
                scale: 1.0 / (HD as f32).sqrt(),
            };
            let s = rep.time(nv, reps, |nv| nv.nemo_mqa_sparse(&args).unwrap());
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        for b in [q, kf, vf, kc, vc, sel, out] {
            nv.free(b).unwrap();
        }
    }

    // 5. Real 512-expert latent MoE (768 -> 4096 -> 768, k=10) in real UD-IQ3_XXS quant pairs
    if want("nemo/moe_iq3xxs") {
        bench_moe(nv, rep, &mut rng, "nemo/moe_iq3xxs", QFmt::Iq3Xxs, QFmt::Iq3Xxs, rs);
    }
    if want("nemo/moe_mxfp4_iq3s") {
        bench_moe(nv, rep, &mut rng, "nemo/moe_mxfp4_iq3s", QFmt::Mxfp4, QFmt::Iq3S, rs);
    }
    if want("nemo/moe_q3k_q2k") {
        bench_moe(nv, rep, &mut rng, "nemo/moe_q3k_q2k", QFmt::Q3K, QFmt::Q2K, rs);
    }

    // 6. mHC read_norm + write & MoE router
    let name = "nemo/hc_rw_and_route";
    if want(name) {
        let streams = nv.alloc_f32(&rng.normals(max_r * NS * NE, 0.5)).unwrap();
        let hcw = nv.alloc_f32(&[0.33, 0.33, 0.34]).unwrap();
        let nw = nv.alloc_f32(&vec![1.0f32; NE]).unwrap();
        let mix = nv.alloc_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        let ww = nv.alloc_f32(&[0.33, 0.33, 0.34]).unwrap();
        let u = nv.alloc_f32(&rng.normals(max_r * NE, 0.5)).unwrap();
        let logits = nv.alloc_f32(&rng.normals(max_r * N_EXP, 1.0)).unwrap();
        let bias = nv.alloc_f32(&rng.normals(N_EXP, 0.1)).unwrap();
        let ids = nv.alloc(max_r * K_EXP * 4).unwrap();
        let wts = nv.alloc(max_r * K_EXP * 4).unwrap();
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 10 };
            let s = rep.time(nv, reps, |nv| {
                nv.nemo_hc_read_norm(streams.into(), hcw.into(), nw.into(), u.into(), r, NE, NS, 1e-5).unwrap();
                nv.nemo_hc_write(streams.into(), mix.into(), ww.into(), u.into(), r, NE, NS).unwrap();
                nv.nemo_moe_route(&NemoMoeRouteArgs {
                    logits: logits.into(),
                    bias: Some(bias.into()),
                    ids: ids.into(),
                    wts: wts.into(),
                    n_tok: r,
                    n_exp: N_EXP,
                    k: K_EXP,
                    scale: 1.0,
                    norm: true,
                    bias_on_logits: false,
                })
                .unwrap();
            });
            println!("{:<36} {:>4} {:>10.1} {:>8} {:>7}", name, r, s * 1e6, "-", "-");
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        for b in [streams, hcw, nw, mix, ww, u, logits, bias, ids, wts] {
            nv.free(b).unwrap();
        }
    }

    // 7. Full MoE layer glue sequence (28 layers/pass):
    //    hc_read_norm(shortcut) + hc_read_norm(attn_x)
    //    + hc_write(mixer) + hc_read_norm(ffn_x)
    //    + moe_route + moe_combine + rms_norm(768) + add(3072) + hc_write(ffn)
    let name = "nemo/layer_glue_moe";
    if want(name) {
        let streams = nv.alloc_f32(&rng.normals(max_r * NS * NE, 0.5)).unwrap();
        let hcw1 = nv.alloc_f32(&[0.33, 0.33, 0.34]).unwrap();
        let hcw2 = nv.alloc_f32(&[0.25, 0.50, 0.25]).unwrap();
        let nw1 = nv.alloc_f32(&vec![1.0f32; NE]).unwrap();
        let nw2 = nv.alloc_f32(&vec![1.0f32; NE]).unwrap();
        let mix = nv.alloc_f32(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        let ww = nv.alloc_f32(&[0.33, 0.33, 0.34]).unwrap();
        let shortcut = nv.alloc(max_r * NE * 4).unwrap();
        let x = nv.alloc(max_r * NE * 4).unwrap();
        let u = nv.alloc_f32(&rng.normals(max_r * NE, 0.5)).unwrap();
        let sh_out = nv.alloc_f32(&rng.normals(max_r * NE, 0.5)).unwrap();
        let logits = nv.alloc_f32(&rng.normals(max_r * N_EXP, 1.0)).unwrap();
        let bias = nv.alloc_f32(&rng.normals(N_EXP, 0.1)).unwrap();
        let ids = nv.alloc(max_r * K_EXP * 4).unwrap();
        let wts = nv.alloc_f32(&vec![0.1f32; max_r * K_EXP]).unwrap();
        let exp_y = nv.alloc_f32(&rng.normals(max_r * K_EXP * LAT, 0.5)).unwrap();
        let lat_out = nv.alloc(max_r * LAT * 4).unwrap();
        let lat_nw = nv.alloc_f32(&vec![1.0f32; LAT]).unwrap();
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 10 };
            let s = rep.time(nv, reps, |nv| {
                nv.nemo_hc_read_norm_dual(
                    streams.into(),
                    hcw1.into(),
                    nw1.into(),
                    shortcut.into(),
                    hcw2.into(),
                    nw2.into(),
                    x.into(),
                    r,
                    NE,
                    NS,
                    1e-5,
                )
                .unwrap();
                nv.nemo_hc_write_read_norm(
                    streams.into(),
                    mix.into(),
                    ww.into(),
                    u.into(),
                    hcw2.into(),
                    nw2.into(),
                    x.into(),
                    r,
                    NE,
                    NS,
                    1e-5,
                )
                .unwrap();
                nv.nemo_moe_route(&NemoMoeRouteArgs {
                    logits: logits.into(),
                    bias: Some(bias.into()),
                    ids: ids.into(),
                    wts: wts.into(),
                    n_tok: r,
                    n_exp: N_EXP,
                    k: K_EXP,
                    scale: 3.16,
                    norm: true,
                    bias_on_logits: false,
                })
                .unwrap();
                nv.nemo_moe_combine_norm(
                    exp_y.into(),
                    wts.into(),
                    lat_nw.into(),
                    lat_out.into(),
                    r,
                    K_EXP,
                    LAT,
                    1e-5,
                )
                .unwrap();
                nv.nemo_hc_write_add(
                    streams.into(),
                    mix.into(),
                    ww.into(),
                    u.into(),
                    sh_out.into(),
                    r,
                    NE,
                    NS,
                )
                .unwrap();
            });
            println!("{:<36} {:>4} {:>10.1} {:>8} {:>7}", name, r, s * 1e6, "-", "-");
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        for b in [streams, hcw1, hcw2, nw1, nw2, mix, ww, shortcut, x, u, sh_out, logits, bias, ids, wts, exp_y, lat_out, lat_nw] {
            nv.free(b).unwrap();
        }
    }
}
