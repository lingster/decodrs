//! The first model's attention results must not move when the attention
//! kernels are extended (windows, the 512-dim tensor-core kernel): 20 cases
//! of `attention` / `attention_pair` at its geometry (24 heads, 4 KV heads,
//! head dim 256, scale 1/16) hashed bit for bit against the values recorded
//! on `port/gemma4` at 8ca6dcd (RTX 3080, precompiled SASS) before the
//! Gemma attention work. A hash that moves means some launch changed its
//! arithmetic or its summation order.
//!
//! `BONSAI_ATTN_BITS_PRINT=1` prints the table instead of checking it.
mod common;
use bonsai_gpu::host::Rng;
use bonsai_gpu::{AttnArgs, Backend};
use common::*;

/// (pair, n_tok, n_kv, FNV-1a of the output's f32 bit patterns)
const GOLDEN: &[(bool, usize, usize, u64)] = &[
    (false, 1, 1, 0x8da549dc49b3ba4d),
    (false, 1, 9, 0x0d8fca6d1c13c1c7),
    (false, 1, 700, 0x4179638376690fff),
    (false, 1, 2049, 0x8f810bf2aa3b4a18),
    (false, 2, 1500, 0xf1891271a7ede79d),
    (false, 5, 100, 0xe3ac756b5d318f79),
    (false, 15, 400, 0x6ba4216f5a67946a),
    (false, 16, 16, 0x05edc0adde570a16),
    (false, 33, 33, 0xa38b2c991b543390),
    (false, 64, 1000, 0x1e7793078a78a055),
    (false, 100, 777, 0xea40626c0ef1dfac),
    (false, 256, 256, 0x0996a2ce5371a92e),
    (false, 256, 1300, 0xc40409dfb7b6aa68),
    (false, 37, 2500, 0xf8db3b5c225a2e86),
    (true, 1, 700, 0xa1895ea24df5210e),
    (true, 2, 700, 0x22451e580dcf71f0),
    (true, 2, 33, 0x36c1c239cedb2c28),
    (true, 2, 2177, 0xa2de3746b834a1b5),
    (true, 1, 4000, 0x70b7feec17df893f),
    (true, 2, 8200, 0x7b9df46ad04edb68),
];

fn fnv(v: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[test]
fn first_model_attention_is_bit_identical() {
    let Some((_, mut nv)) = backends() else { return };
    if !nv.info().precompiled || !nv.info().name.contains("3080") {
        eprintln!("bit-identity check skipped: the hashes were recorded with ptxas-built SASS on an RTX 3080");
        return;
    }
    let print = std::env::var("BONSAI_ATTN_BITS_PRINT").is_ok();
    let (nh, nkv, hd) = (24usize, 4usize, 256usize);
    let mut bad = Vec::new();
    for (i, &(pair, n_tok, n_kv, want)) in GOLDEN.iter().enumerate() {
        let mut rng = Rng(900 + i as u64);
        let q = rng.normals(n_tok * nh * hd, 3.0);
        let k = rng.normals(n_kv * nkv * hd, 1.0);
        let v = rng.normals(n_kv * nkv * hd, 2.0);
        let bq = nv.alloc_f32(&q).unwrap();
        let bk = nv.alloc_f32(&k).unwrap();
        let bv = nv.alloc_f32(&v).unwrap();
        let kc = nv.alloc(k.len() * 2).unwrap();
        let vc = nv.alloc(v.len() * 2).unwrap();
        nv.store_f16(bk.into(), kc.into(), k.len()).unwrap();
        nv.store_f16(bv.into(), vc.into(), v.len()).unwrap();
        let out = nv.alloc(n_tok * nh * hd * 4).unwrap();
        let a = AttnArgs { q: bq.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / 16.0 };
        if pair {
            nv.attention_pair(&a).unwrap();
        } else {
            nv.attention(&a).unwrap();
        }
        let y = nv.download_f32(out.into(), n_tok * nh * hd).unwrap();
        assert!(y.iter().all(|x| x.is_finite()));
        let h = fnv(&y);
        if print {
            println!("    ({pair}, {n_tok}, {n_kv}, {h:#018x}),");
        } else if h != want {
            bad.push(format!("pair={pair} n_tok={n_tok} n_kv={n_kv}: {h:#018x}, recorded {want:#018x}"));
        }
        for b in [bq, bk, bv, kc, vc, out] {
            nv.free(b).unwrap();
        }
    }
    assert!(bad.is_empty(), "attention results moved:\n{}", bad.join("\n"));
}
