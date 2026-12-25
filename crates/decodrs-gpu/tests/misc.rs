//! Embedding gather, dense linear, conv, small glue ops vs the CPU oracle.
mod common;
use decodrs_gpu::host::{self, Rng};
use decodrs_gpu::{ptq, DType};
use common::*;

#[test]
fn embed_matches_cpu_exactly() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(31);
    for (vocab, cols) in [(50usize, 5120usize), (7, 128), (33, 1152)] {
        let table = ptq::random_matrix(&mut rng, vocab, cols, 0.3);
        let ids: Vec<u32> = (0..9).map(|_| (rng.next_u64() % vocab as u64) as u32).chain([0, vocab as u32 - 1]).collect();
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let bt = be.alloc(table.len() + 8).unwrap();
            be.upload(bt.at(4), &table).unwrap();
            let by = be.alloc(ids.len() * cols * 4).unwrap();
            be.embed_ptq1_0(bt.at(4), cols, &ids, by.into()).unwrap();
            be.download_f32(by.into(), ids.len() * cols).unwrap()
        });
        // (trit - 1) * d is a single exact product on both sides
        assert_eq!(c, g, "vocab={} cols={}", vocab, cols);
    }
}

#[test]
fn linear_dense_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(32);
    // n_tok > 1 runs the 8-tokens-per-CTA kernel: partial and several groups
    // 16 tokens and up with cols % 32 == 0 run the tiled kernel (16 rows x 16
    // tokens per CTA, 512-column chunks): partial groups, partial last chunk
    for (rows, cols, n_tok) in [(48usize, 5120usize, 1usize), (48, 5120, 5), (512, 3072, 1), (512, 3072, 2), (96, 3072, 1), (3, 100, 2), (1, 7, 1), (48, 5120, 8), (5, 4100, 19), (7, 300, 33), (48, 5120, 64), (17, 1056, 16), (33, 96, 50), (1, 2048, 17), (4, 128, 21)] {
        let wf = rng.normals(rows * cols, 0.05);
        let x = rng.normals(n_tok * cols, 2.0);
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let wb: Vec<u8> = match dt {
                DType::F32 => host::f32_bytes(&wf).to_vec(),
                DType::F16 => wf.iter().flat_map(|v| host::f32_to_f16(*v).to_le_bytes()).collect(),
                DType::BF16 => wf.iter().flat_map(|v| host::f32_to_bf16(*v).to_le_bytes()).collect(),
            };
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let bw = be.alloc(wb.len()).unwrap();
                be.upload(bw.into(), &wb).unwrap();
                let bx = be.alloc_f32(&x).unwrap();
                let by = be.alloc(n_tok * rows * 4).unwrap();
                be.linear_dense(bw.into(), dt, rows, cols, bx.into(), by.into(), n_tok).unwrap();
                be.download_f32(by.into(), n_tok * rows).unwrap()
            });
            // weights are bit-identical on both sides; f32 FMA accumulation in
            // 128 strided chains vs f64: error ~ sqrt(cols) * 6e-8 * |w||x| scale
            assert_close(&format!("{:?} {}x{} n_tok={}", dt, rows, cols, n_tok), &g, &c, 1e-5, 1e-5 * rms(&c));
        }
    }
}

#[test]
fn conv_silu_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(33);
    // 16 tokens and up run the batch kernels (conv_silu_b + conv_carry)
    for (n_tok, ch, ks) in [(1usize, 10240usize, 4usize), (7, 300, 4), (2, 33, 4), (3, 65, 2), (40, 20, 5), (16, 300, 4), (17, 129, 8), (100, 257, 2), (256, 10240, 4)] {
        let x = rng.normals(n_tok * ch, 1.5);
        let st = rng.normals(ch * (ks - 1), 1.5);
        let k = rng.normals(ch * ks, 0.7);
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let bx = be.alloc_f32(&x).unwrap();
            let bs = be.alloc_f32(&st).unwrap();
            let bk = be.alloc_f32(&k).unwrap();
            let by = be.alloc(n_tok * ch * 4).unwrap();
            be.conv_silu(bx.into(), bs.into(), bk.into(), by.into(), n_tok, ch, ks).unwrap();
            // a second call continues from the carried state
            let y1 = be.download_f32(by.into(), n_tok * ch).unwrap();
            be.conv_silu(bx.into(), bs.into(), bk.into(), by.into(), n_tok, ch, ks).unwrap();
            let y2 = be.download_f32(by.into(), n_tok * ch).unwrap();
            let s = be.download_f32(bs.into(), ch * (ks - 1)).unwrap();
            (y1, y2, s)
        });
        // the conv sum uses the same mul/add order (no FMA) -> identical; silu
        // differs by ex2.approx (2 ulp) and one division: 1e-6 relative
        assert_close("conv y1", &g.0, &c.0, 2e-6, 1e-7);
        assert_close("conv y2", &g.1, &c.1, 2e-6, 1e-7);
        assert_eq!(c.2, g.2, "carried state must be copied exactly");
    }
}

#[test]
fn elementwise_ops_match_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(34);
    let n = 17408 * 2 + 3;
    let mut gate = rng.normals(n, 4.0);
    gate[0] = -60.0;
    gate[1] = 60.0;
    gate[2] = 0.0;
    gate[3] = -200.0; // exp(200) overflows: silu must be -0, sigmoid 0
    let x = rng.normals(n, 3.0);
    let (c, g) = both(&mut cpu, &mut nv, |be| {
        let bg = be.alloc_f32(&gate).unwrap();
        let bx = be.alloc_f32(&x).unwrap();
        let by = be.alloc(n * 4).unwrap();
        be.silu_mul(bg.into(), bx.into(), by.into(), n).unwrap();
        let silu = be.download_f32(by.into(), n).unwrap();
        // attention gate: 5 groups of 256 read out of a stride-512 layout at offset 256
        be.sigmoid_mul(bg.at_f32(256), 512, bx.into(), by.into(), 5, 256).unwrap();
        let sig = be.download_f32(by.into(), 5 * 256).unwrap();
        be.sigmoid_mul(bg.into(), 7, bx.into(), bx.into(), 3, 7).unwrap();
        let sig2 = be.download_f32(bx.into(), 21).unwrap();
        (silu, sig, sig2)
    });
    // exp via ex2.approx (<= 2 ulp) + add + div + mul: a few 1e-7 relative
    assert_close("silu_mul", &g.0, &c.0, 2e-6, 1e-9);
    assert_close("sigmoid_mul", &g.1, &c.1, 2e-6, 1e-9);
    assert_close("sigmoid_mul small", &g.2, &c.2, 2e-6, 1e-9);
}

#[test]
fn rope_store_regroup_match_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(35);
    // rope: qwen35 geometry, 24 heads of 256, 64 rotated dims, sections 11/11/10
    let (n_tok, n_head, hd, n_rot) = (5usize, 24usize, 256usize, 64usize);
    let x = rng.normals(n_tok * n_head * hd, 1.0);
    let pos = host::text_positions(1234, n_tok);
    let cs = host::mrope_table(&pos, n_tok, [11, 11, 10, 0], n_rot, 1.0e7);
    // text positions: identical to plain 1-D rope with theta_i = p * base^(-2i/n_rot)
    for i in 0..n_rot / 2 {
        let theta = 1236.0f64 * (1.0e7f64).powf(-2.0 * i as f64 / n_rot as f64);
        assert!((cs[(2 * 32 + i) * 2] as f64 - theta.cos()).abs() < 2e-3, "cos pair {}", i);
    }
    let v = rng.normals(1000, 300.0);
    let heads = rng.normals(3 * 48 * 128, 1.0);
    let (c, g) = both(&mut cpu, &mut nv, |be| {
        let bx = be.alloc_f32(&x).unwrap();
        let bc = be.alloc_f32(&cs).unwrap();
        be.rope(bx.into(), bc.into(), n_tok, n_head, hd, n_rot).unwrap();
        let r = be.download_f32(bx.into(), x.len()).unwrap();
        let bv = be.alloc_f32(&v).unwrap();
        let bh = be.alloc(2000 + 8).unwrap();
        be.store_f16(bv.into(), bh.at(2), 1000).unwrap();
        let mut hb = vec![0u8; 2008];
        be.download(bh.into(), &mut hb).unwrap();
        let bi = be.alloc_f32(&heads).unwrap();
        let bo = be.alloc(heads.len() * 4).unwrap();
        be.regroup_heads(bi.into(), bo.into(), 3, 128, 16, 3).unwrap();
        let rg = be.download_f32(bo.into(), heads.len()).unwrap();
        (r, hb, rg)
    });
    // rope: 4 products + 2 sums, the GPU may contract to FMA: 1e-6 of the pair magnitude
    assert_close("rope", &g.0, &c.0, 1e-6, 2e-6);
    assert_eq!(&x[64..256], &g.0[64..256], "dims >= n_rot untouched");
    assert_eq!(c.1, g.1, "f16 rounding must be identical (round to nearest even)");
    assert_eq!(c.2, g.2, "regroup is a pure copy");
    // spot-check the permutation: head k + 16 r -> slot 3 k + r
    assert_eq!(g.2[(3 * 5 + 2) * 128 + 7], heads[(2 * 16 + 5) * 128 + 7]);
}
