//! Attention (KV cache) and gated-delta-net ops vs the CPU oracle.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::{AttnArgs, Backend, GdnArgs, NormKind};
use common::*;

/// Fill a KV cache through store_f16 and run attention for the last n_tok rows.
fn run_attn(be: &mut dyn Backend, q: &[f32], k: &[f32], v: &[f32], n_tok: usize, n_kv: usize, nh: usize, nkv: usize, hd: usize) -> Vec<f32> {
    let bq = be.alloc_f32(q).unwrap();
    let bk = be.alloc_f32(k).unwrap();
    let bv = be.alloc_f32(v).unwrap();
    let kc = be.alloc(n_kv * nkv * hd * 2).unwrap();
    let vc = be.alloc(n_kv * nkv * hd * 2).unwrap();
    be.store_f16(bk.into(), kc.into(), n_kv * nkv * hd).unwrap();
    be.store_f16(bv.into(), vc.into(), n_kv * nkv * hd).unwrap();
    let out = be.alloc(n_tok * nh * hd * 4).unwrap();
    be.attention(&AttnArgs { q: bq.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() })
        .unwrap();
    let y = be.download_f32(out.into(), n_tok * nh * hd).unwrap();
    for b in [bq, bk, bv, kc, vc, out] {
        be.free(b).unwrap();
    }
    y
}

#[test]
fn attention_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    // the per-query f32 kernels; the tensor-core kernel has its own test
    nv.options_mut().attn_mma_min_tokens = usize::MAX;
    let mut rng = Rng(41);
    // (n_tok, n_kv, n_head, n_head_kv, hd): decode with short/long past (splits),
    // prefill from empty and with past, odd sizes, the model's 24/4/256 geometry
    for (n_tok, n_kv, nh, nkv, hd) in
        [
            (1usize, 1usize, 24usize, 4usize, 256usize),
            (1, 9, 24, 4, 256),
            (1, 700, 24, 4, 256),
            (1, 2049, 6, 2, 64),
            (33, 33, 24, 4, 256),
            (5, 100, 24, 4, 256),
            (3, 20, 4, 4, 32),
            (2, 17, 6, 3, 96),
            // 8 and 12 query heads per KV head: wider than the K/V-sharing kernel, one CTA per head
            (2, 300, 8, 1, 64),
            (1, 77, 24, 2, 128),
            // 5 heads per KV head (odd group below the unroll width), deep cache
            (4, 3000, 10, 2, 256),
        ]
    {
        // unit-ish q/k so scores are O(1) like after the Q/K norms; large q scale stresses the softmax
        let q = rng.normals(n_tok * nh * hd, 3.0);
        let k = rng.normals(n_kv * nkv * hd, 1.0);
        let v = rng.normals(n_kv * nkv * hd, 2.0);
        let c = run_attn(&mut cpu, &q, &k, &v, n_tok, n_kv, nh, nkv, hd);
        let g = run_attn(&mut nv, &q, &k, &v, n_tok, n_kv, nh, nkv, hd);
        // K/V are the same f16 values on both sides. Differences: f32 dot of
        // 256 terms (1e-6 of |q||k| ~ score error 1e-5 absolute -> 1e-5 relative
        // on each softmax weight), ex2.approx, f32 accumulation over n_kv keys.
        // 2e-4 * rms(out) absolute + 2e-4 relative is ~10x the observed error.
        assert_close(&format!("attn n_tok={} n_kv={} {}/{}/{}", n_tok, n_kv, nh, nkv, hd), &g, &c, 2e-4, 2e-4 * rms(&c));
        // the one-CTA-per-head kernel must stay correct where the K/V-sharing
        // kernel is preferred; both do the same arithmetic per head, in the
        // same order whenever they split the key range identically
        nv.set_attention_ungrouped(true);
        let g1 = run_attn(&mut nv, &q, &k, &v, n_tok, n_kv, nh, nkv, hd);
        nv.set_attention_ungrouped(false);
        assert_close(&format!("attn (per head) n_tok={} n_kv={} {}/{}/{}", n_tok, n_kv, nh, nkv, hd), &g1, &c, 2e-4, 2e-4 * rms(&c));
    }
}

/// The tensor-core kernel (`attn_mma`: many queries, head dim 256).
///
/// It rounds the scaled queries and the softmax weights to f16 (K and V are
/// f16 in the cache on both sides) and accumulates in f32:
/// * a score is a sum of 256 products q_i k_i with relative error 2^-12/sqrt(3)
///   = 1.4e-4 each (uniform f16 rounding of q_i), i.e. an absolute error of
///   1.4e-4 * rms(q) rms(k) * scale * 16 per score. Here rms(q) = 3,
///   rms(k) = 1, scale = 1/16: 4e-4 per score, which is the relative error
///   of each softmax weight;
/// * each weight is rounded to f16: another 1.4e-4 relative.
/// So each weight carries sigma_w = 4.5e-4 relative noise, and an output
/// element sum_j w_j v_j picks up sigma_w * sqrt(sum_j w_j^2 v_j^2), which
/// is sigma_w * rms(V) / sqrt(n) for n comparable keys: at most
/// 4.5e-4 * 2 / sqrt(2) = 6.4e-4 absolute where two keys share a query
/// (one key alone is exact). Measured: rms error 2.4..3.5e-4 * rms(out),
/// largest error of 1.5e6 outputs 4.5e-3 (7 sigma of the two-key case).
/// The check allows 10 sigma, 6.4e-3 absolute, and requires the rms error
/// to be at the 1 sigma level (< 6e-4 * rms(out)).
#[test]
fn attention_tensor_core_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(43);
    for (n_tok, n_kv, nh, nkv, warps) in [
        (33usize, 33usize, 24usize, 4usize, 0usize),
        (16, 16, 24, 4, 0),
        (256, 256, 24, 4, 0),
        (64, 1000, 24, 4, 0),
        (100, 777, 24, 4, 3),
        (17, 300, 10, 2, 0),
        (50, 131, 8, 8, 1),
        (37, 2500, 6, 1, 6),
        (256, 1300, 24, 4, 0),
    ] {
        let hd = 256;
        let q = rng.normals(n_tok * nh * hd, 3.0);
        let k = rng.normals(n_kv * nkv * hd, 1.0);
        let v = rng.normals(n_kv * nkv * hd, 2.0);
        let c = run_attn(&mut cpu, &q, &k, &v, n_tok, n_kv, nh, nkv, hd);
        nv.set_attn_mma_warps(warps);
        let g = run_attn(&mut nv, &q, &k, &v, n_tok, n_kv, nh, nkv, hd);
        let what = format!("attn_mma n_tok={n_tok} n_kv={n_kv} {nh}/{nkv}/{hd} warps={warps}");
        let err: Vec<f32> = c.iter().zip(&g).map(|(a, b)| a - b).collect();
        let (e, s) = (rms(&err), rms(&c));
        println!("{what}: rms error {:.2e} x rms(out), max {:.2e}", e / s, err.iter().fold(0f32, |a, b| a.max(b.abs())) / s);
        assert!(e < 6e-4 * s, "{what}: rms error {e:.3e} vs rms(out) {s:.3e}");
        assert_close(&what, &g, &c, 0.0, 6.4e-3);
    }
    nv.set_attn_mma_warps(0);
}

#[test]
fn attention_is_causal_and_peaked() {
    let Some((_, mut nv)) = backends() else { return };
    // query t equals 30 * key t: softmax collapses on key t even with later keys present
    let (n, nh, hd) = (12usize, 2usize, 64usize);
    let mut rng = Rng(42);
    let k = rng.normals(n * nh * hd, 1.0);
    let q: Vec<f32> = k.iter().map(|x| x * 30.0).collect();
    let v = rng.normals(n * nh * hd, 1.0);
    let y = run_attn(&mut nv, &q, &k, &v, n, n, nh, nh, hd);
    let vh: Vec<f32> = v.iter().map(|x| decodrs_gpu::host::f16_to_f32(decodrs_gpu::host::f32_to_f16(*x))).collect();
    assert_close("peaked", &y, &vh, 1e-3, 1e-3);
}

fn run_gdn(be: &mut dyn Backend, d: &GdnData, chunks: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let (hk, hv, s) = (d.hk, d.hv, d.s);
    let w = 2 * hk * s + hv * s;
    let n_tok = d.qkv.len() / w;
    let bq = be.alloc_f32(&d.qkv).unwrap();
    let ba = be.alloc_f32(&d.alpha).unwrap();
    let bb = be.alloc_f32(&d.beta).unwrap();
    let bd = be.alloc_f32(&d.dt).unwrap();
    let baa = be.alloc_f32(&d.a).unwrap();
    let bs = be.alloc_f32(&d.state).unwrap();
    let bo = be.alloc(n_tok * hv * s * 4).unwrap();
    let mut t0 = 0;
    for &n in chunks {
        be.gdn_delta(&GdnArgs {
            qkv: bq.at_f32(t0 * w),
            alpha: ba.at_f32(t0 * hv),
            beta: bb.at_f32(t0 * hv),
            dt_bias: bd.into(),
            a: baa.into(),
            state: bs.into(),
            out: bo.at_f32(t0 * hv * s),
            n_tok: n,
            hk,
            hv,
            s,
            eps: 1e-6,
        })
        .unwrap();
        t0 += n;
    }
    assert_eq!(t0, n_tok);
    (be.download_f32(bo.into(), n_tok * hv * s).unwrap(), be.download_f32(bs.into(), hv * s * s).unwrap())
}

struct GdnData {
    qkv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    state: Vec<f32>,
    hk: usize,
    hv: usize,
    s: usize,
}

fn gdn_data(rng: &mut Rng, n_tok: usize, hk: usize, hv: usize, s: usize) -> GdnData {
    let w = 2 * hk * s + hv * s;
    let mut alpha = rng.normals(n_tok * hv, 3.0);
    alpha[0] = 25.0; // softplus linear branch (x > 20)
    GdnData {
        qkv: rng.normals(n_tok * w, 1.0),
        alpha,
        beta: rng.normals(n_tok * hv, 2.0),
        dt: rng.normals(hv, 1.0),
        // ssm_a = -exp(A_log): negative, so the gate decays the state
        a: (0..hv).map(|_| -0.05 - 0.3 * rng.uniform()).collect(),
        state: rng.normals(hv * s * s, 0.2),
        hk,
        hv,
        s,
    }
}

#[test]
fn gdn_delta_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(43);
    // 9 tokens and up with head dim 128 run the one-warp-per-row kernels
    // (gdn_prep + gdn_rows), across one and several 16-token refills
    for (n_tok, hk, hv, s) in [(1usize, 16usize, 48usize, 128usize), (9, 16, 48, 128), (4, 2, 6, 64), (3, 1, 1, 32), (16, 16, 48, 128), (50, 16, 48, 128), (33, 3, 7, 128), (256, 16, 48, 128)] {
        let d = gdn_data(&mut rng, n_tok, hk, hv, s);
        let (co, cs) = run_gdn(&mut cpu, &d, &[n_tok]);
        let (go, gs) = run_gdn(&mut nv, &d, &[n_tok]);
        // Recurrence over n_tok steps: per step two 128-term f32 dots against
        // the oracle's f64 dots (~1e-6 relative each), reassociated update
        // (e^g M + d k vs (e^g M) + d k), ex2/lg2.approx gates. The delta rule
        // is contractive (beta in (0,1), |k^| = 1), so errors do not grow:
        // 1e-4 * rms absolute + 1e-4 relative is ~10x the observed error.
        assert_close(&format!("gdn out n_tok={} {}/{}/{}", n_tok, hk, hv, s), &go, &co, 1e-4, 1e-4 * rms(&co));
        assert_close("gdn state", &gs, &cs, 1e-4, 1e-4 * rms(&cs));
    }
}

#[test]
fn gdn_state_carries_across_calls_and_snapshots_restore() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(44);
    let d = gdn_data(&mut rng, 6, 16, 48, 128);
    // one call of 6 tokens == calls of 1 + 2 + 3 tokens (state carried on the device)
    let (o1, s1) = run_gdn(&mut nv, &d, &[6]);
    let (o2, s2) = run_gdn(&mut nv, &d, &[1, 2, 3]);
    assert_eq!(o1, o2);
    assert_eq!(s1, s2);
    let (co, _) = run_gdn(&mut cpu, &d, &[2, 4]);
    assert_close("chunked vs cpu", &o1, &co, 1e-4, 1e-4 * rms(&co));

    // snapshot / restore of recurrent state is a device copy
    let st = nv.alloc_f32(&d.state).unwrap();
    let snap = nv.alloc(d.state.len() * 4).unwrap();
    nv.copy(st.into(), snap.into(), d.state.len() * 4).unwrap();
    nv.norm(NormKind::Rms, st.into(), 128, st.into(), 48 * 128, 128, None, 1e-6).unwrap(); // clobber
    nv.copy(snap.into(), st.into(), d.state.len() * 4).unwrap();
    assert_eq!(nv.download_f32(st.into(), d.state.len()).unwrap(), d.state);
    assert!(nv.copy(st.into(), st.at(4), 64).is_err(), "overlapping copy must be rejected");
}
