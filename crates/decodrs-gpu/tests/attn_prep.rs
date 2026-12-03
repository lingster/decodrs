//! The fused attention prelude (`attn_prep`: head norms, RoPE, K/V append in
//! one launch) against the six ops it replaces, bit for bit.

use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{attn_prep_unfused, AttnPrep, Backend};

fn run(nv: &mut NvBackend, fused: bool, n: usize, nh: usize, nkv: usize, hd: usize, n_rot: usize, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut rng = Rng(seed);
    let (qw, kw) = (n * nh * hd, n * nkv * hd);
    let qf = nv.alloc_f32(&rng.normals(2 * qw, 1.5)).unwrap();
    let k = nv.alloc_f32(&rng.normals(kw, 0.7)).unwrap();
    let v = nv.alloc_f32(&rng.normals(kw, 2.0)).unwrap();
    let wq = nv.alloc_f32(&rng.normals(hd, 1.0)).unwrap();
    let wk = nv.alloc_f32(&rng.normals(hd, 1.0)).unwrap();
    let cs: Vec<f32> = (0..n * n_rot / 2).flat_map(|i| [(i as f32 * 0.37).cos(), (i as f32 * 0.37).sin()]).collect();
    let cs = nv.alloc_f32(&cs).unwrap();
    let (qn, kn) = (nv.alloc(qw * 4).unwrap(), nv.alloc(kw * 4).unwrap());
    let (kc, vc) = (nv.alloc(kw * 2).unwrap(), nv.alloc(kw * 2).unwrap());
    let a = AttnPrep { qf: qf.into(), k: k.into(), v: v.into(), qn: qn.into(), kn: kn.into(), k_row: kc.into(), v_row: vc.into(), q_norm: wq.into(), k_norm: wk.into(), cs: cs.into(), n_tok: n, n_head: nh, n_head_kv: nkv, hd, n_rot, eps: 1e-6 };
    if fused {
        nv.attn_prep(&a).unwrap();
    } else {
        attn_prep_unfused(nv, &a).unwrap();
    }
    let get = |nv: &mut NvBackend, b: decodrs_gpu::Buf, bytes: usize| {
        let mut out = vec![0u8; bytes];
        nv.download(b.into(), &mut out).unwrap();
        out
    };
    let r = (get(nv, qn, qw * 4), get(nv, kc, kw * 2), get(nv, vc, kw * 2));
    for b in [qf, k, v, wq, wk, cs, qn, kn, kc, vc] {
        nv.free(b).unwrap();
    }
    r
}

#[test]
fn fused_prelude_equals_the_six_ops_bitwise() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    // (tokens, query heads, kv heads, head dim, rotated dims): the model's
    // shape, the test model's, a full rotation, a wider head
    for (i, &(n, nh, nkv, hd, n_rot)) in [(1, 24, 4, 256, 64), (2, 24, 4, 256, 64), (2, 4, 2, 64, 64), (1, 3, 3, 256, 256), (2, 2, 1, 512, 128)].iter().enumerate() {
        let want = run(&mut nv, false, n, nh, nkv, hd, n_rot, 7 + i as u64);
        let got = run(&mut nv, true, n, nh, nkv, hd, n_rot, 7 + i as u64);
        if want.0 != got.0 {
            let f = |b: &[u8]| -> Vec<f32> { b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
            let (w, g) = (f(&want.0), f(&got.0));
            let bad: Vec<usize> = (0..w.len()).filter(|&j| w[j].to_bits() != g[j].to_bits()).collect();
            eprintln!("shape {i}: {} of {} differ; first {:?}; e.g. want {} got {}; in-head offsets {:?}", bad.len(), w.len(), &bad[..bad.len().min(8)], w[bad[0]], g[bad[0]], bad.iter().map(|b| b % hd).collect::<std::collections::BTreeSet<_>>().into_iter().take(12).collect::<Vec<_>>());
        }
        assert!(want.0 == got.0, "queries differ for shape {i}");
        assert!(want.1 == got.1, "key rows differ for shape {i}");
        assert!(want.2 == got.2, "value rows differ for shape {i}");
    }
}
