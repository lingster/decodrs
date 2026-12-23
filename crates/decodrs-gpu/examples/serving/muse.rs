//! `bench -- muse [--only SUBSTR] [--rs 1,256] [--json F]`:
//! Muse-Glimmer-1.5-30B-INT4-Q4_K's real shapes (Q4_K linears, grouped-16
//! attention at 2K SWA / 8K full, glue ops, and one full layer).
use super::{Rec, Report};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{AttnArgs, Backend, NormKind, QLinear};

const CEILING: f64 = 828.0;

const NE: usize = 6656;
const NQ: usize = 4096;
const NKV: usize = 256;
const NFF: usize = 19968;
const NVOCAB: usize = 202048;
const NH: usize = 32;
const NKV_H: usize = 2;
const HD: usize = 128;

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize]) {
    let want = |name: &str| only.is_none_or(|f| name.contains(f));
    let mut rng = Rng(0x4D55_5345_3135_3330);
    let max_r = rs.iter().copied().max().unwrap_or(1);

    let x_ne = nv.alloc_f32(&rng.normals(max_r * NE, 0.5)).unwrap();
    let x_nq = nv.alloc_f32(&rng.normals(max_r * NQ, 0.5)).unwrap();
    let x_nff = nv.alloc_f32(&rng.normals(max_r * NFF, 0.5)).unwrap();
    let y_buf = nv.alloc(max_r * (NVOCAB.max(2 * NFF)) * 4).unwrap();
    let y_q = nv.alloc(max_r * NQ * 4).unwrap();
    let y_k = nv.alloc(max_r * NKV * 4).unwrap();
    let y_v = nv.alloc(max_r * NKV * 4).unwrap();
    let y_g = nv.alloc(max_r * NQ * 4).unwrap();

    println!("{:<36} {:>4} {:>10} {:>8} {:>7}", "kernel", "rows", "us", "GB/s", "%ceil");

    // 1. qkv_gate via linear_q_many (4096 + 256 + 256 + 4096 = 8640 x 6656)
    let name = "muse/q4k_qkv_gate";
    if want(name) {
        let wq = nv.load_qmat(QFmt::Q4K, &random_matrix(QFmt::Q4K, &mut rng, NQ, NE, 1), NQ, NE, 1, None).unwrap();
        let wk = nv.load_qmat(QFmt::Q4K, &random_matrix(QFmt::Q4K, &mut rng, NKV, NE, 1), NKV, NE, 1, None).unwrap();
        let wv = nv.load_qmat(QFmt::Q4K, &random_matrix(QFmt::Q4K, &mut rng, NKV, NE, 1), NKV, NE, 1, None).unwrap();
        let wg = nv.load_qmat(QFmt::Q4K, &random_matrix(QFmt::Q4K, &mut rng, NQ, NE, 1), NQ, NE, 1, None).unwrap();
        let bytes = (QFmt::Q4K.device_mat_bytes(NQ, NE) * 2 + QFmt::Q4K.device_mat_bytes(NKV, NE) * 2) as f64;
        let ops = [
            QLinear { w: wq, x: x_ne.into(), y: y_q.into() },
            QLinear { w: wk, x: x_ne.into(), y: y_k.into() },
            QLinear { w: wv, x: x_ne.into(), y: y_v.into() },
            QLinear { w: wg, x: x_ne.into(), y: y_g.into() },
        ];
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 8 };
            let s = rep.time(nv, reps, |nv| nv.linear_q_many(&ops, r).unwrap());
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        for w in [wq, wk, wv, wg] { nv.free(w.buf).unwrap(); }
    }

    // 2. attn_output wo (6656 x 4096)
    let name = "muse/q4k_attn_out";
    if want(name) {
        let wo = nv.load_qmat(QFmt::Q4K, &random_matrix(QFmt::Q4K, &mut rng, NE, NQ, 1), NE, NQ, 1, None).unwrap();
        let bytes = QFmt::Q4K.device_mat_bytes(NE, NQ) as f64;
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 8 };
            let s = rep.time(nv, reps, |nv| nv.linear_q(&wo, x_nq.into(), y_buf.into(), r).unwrap());
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        nv.free(wo.buf).unwrap();
    }

    // 3. ffn_gate_up via linear_q_glu (2 * 19968 x 6656)
    let name = "muse/q4k_ffn_glu";
    if want(name) {
        let g = random_matrix(QFmt::Q4K, &mut rng, NFF, NE, 1);
        let u = random_matrix(QFmt::Q4K, &mut rng, NFF, NE, 1);
        let gu = nv.load_qmat_glu(QFmt::Q4K, &g, &u, NFF, NE, 1).unwrap();
        let bytes = QFmt::Q4K.device_mat_bytes(2 * NFF, NE) as f64;
        for &r in rs {
            let reps = if r <= 4 { 20 } else { 4 };
            let s = rep.time(nv, reps, |nv| nv.linear_q_glu(&gu, x_ne.into(), y_buf.into(), r).unwrap());
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        nv.free(gu.buf).unwrap();
    }

    // 4. ffn_down (6656 x 19968)
    let name = "muse/q4k_ffn_down";
    if want(name) {
        let wd = nv.load_qmat(QFmt::Q4K, &random_matrix(QFmt::Q4K, &mut rng, NE, NFF, 1), NE, NFF, 1, None).unwrap();
        let bytes = QFmt::Q4K.device_mat_bytes(NE, NFF) as f64;
        for &r in rs {
            let reps = if r <= 4 { 30 } else { 6 };
            let s = rep.time(nv, reps, |nv| nv.linear_q(&wd, x_nff.into(), y_buf.into(), r).unwrap());
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        nv.free(wd.buf).unwrap();
    }

    // 5. lm_head (202048 x 6656, r=1 only)
    let name = "muse/q4k_lm_head";
    if want(name) {
        let wh = nv.load_qmat(QFmt::Q4K, &random_matrix(QFmt::Q4K, &mut rng, NVOCAB, NE, 1), NVOCAB, NE, 1, None).unwrap();
        let bytes = QFmt::Q4K.device_mat_bytes(NVOCAB, NE) as f64;
        let s = rep.time(nv, 10, |nv| nv.linear_q(&wh, x_ne.into(), y_buf.into(), 1).unwrap());
        let gbs = bytes / s / 1e9;
        println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", name, 1, s * 1e6, gbs, 100.0 * gbs / CEILING);
        rep.recs.push(Rec { name: format!("{name} r=1"), n_tok: 1, us: s * 1e6 });
        nv.free(wh.buf).unwrap();
    }

    // 6. Attention SWA=2048 at depth=4096 and Full at depth=8192
    for &(label, depth, swa) in &[("muse/attn_swa2k_d4k", 4096usize, 2048usize), ("muse/attn_full_d8k", 8192, 0)] {
        if !want(label) { continue; }
        let kf = nv.alloc_f32(&rng.normals(depth * NKV, 0.5)).unwrap();
        let vf = nv.alloc_f32(&rng.normals(depth * NKV, 0.5)).unwrap();
        let kc = nv.alloc(depth * NKV * 2).unwrap();
        let vc = nv.alloc(depth * NKV * 2).unwrap();
        nv.store_f16(kf.into(), kc.into(), depth * NKV).unwrap();
        nv.store_f16(vf.into(), vc.into(), depth * NKV).unwrap();
        nv.free(kf).unwrap();
        nv.free(vf).unwrap();
        let scale = 1.0 / (HD as f32).sqrt();
        for &r in rs {
            let reps = if r <= 4 { 40 } else { 8 };
            let a = AttnArgs { q: x_nq.into(), k_cache: kc.into(), v_cache: vc.into(), out: y_q.into(), n_tok: r, n_kv: depth, n_head: NH, n_head_kv: NKV_H, hd: HD, scale };
            let s = rep.time(nv, reps, |nv| nv.attention_swa(&a, swa).unwrap());
            let win = if swa > 0 { depth.min(swa) } else { depth };
            let bytes = (2 * win * NKV * 2) as f64;
            let gbs = bytes / s / 1e9;
            println!("{:<36} {:>4} {:>10.1} {:>8.1} {:>6.1}%", label, r, s * 1e6, gbs, 100.0 * gbs / CEILING);
            rep.recs.push(Rec { name: format!("{label} r={r}"), n_tok: r, us: s * 1e6 });
        }
        nv.free(kc).unwrap();
        nv.free(vc).unwrap();
    }

    // 7. Glue ops (rms_norm 6656, rope_norm, sigmoid_mul, logit_softcap)
    let name = "muse/glue_norm_ne";
    if want(name) {
        let wn = nv.alloc_f32(&vec![1.0f32; NE]).unwrap();
        for &r in rs {
            let s = rep.time(nv, 100, |nv| nv.norm(NormKind::Rms, x_ne.into(), NE, y_buf.into(), r, NE, Some(wn.into()), 1e-5).unwrap());
            println!("{:<36} {:>4} {:>10.1}", name, r, s * 1e6);
            rep.recs.push(Rec { name: format!("{name} r={r}"), n_tok: r, us: s * 1e6 });
        }
        nv.free(wn).unwrap();
    }

    for b in [x_ne, x_nq, x_nff, y_buf, y_q, y_k, y_v, y_g] { nv.free(b).unwrap(); }
}
