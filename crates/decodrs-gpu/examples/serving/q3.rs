//! `bench -- q3 [--only SUBSTR[|SUBSTR..]] [--rs 1,8,32,64,128,256] [--json F]`: the
//! Qwen3-0.6B 16-bit linears (`Qwen3Ops::q3_linear`, BF16 weights, random
//! values) on their real shapes, per row count, against the two ceilings:
//! weight bytes at the card's measured 828 GB/s, and the bf16 tensor-core
//! rate (mma m16n8k16 with f32 accumulators, `--peak` TFLOPS, default 71).
use super::Report;
use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q3::{Q3Linear, Q3Mat, Qwen3Ops};
use decodrs_gpu::{Backend, DType};

/// (name, output columns, K, glu, norm, add)
const SHAPES: &[(&str, usize, usize, bool, bool, bool)] = &[
    ("q3/qkv 1024->4096 +norm", 4096, 1024, false, true, false),
    ("q3/attn_out 2048->1024 +add", 1024, 2048, false, false, true),
    ("q3/gate_up 1024->2x3072 +norm,glu", 3072, 1024, true, true, false),
    ("q3/down 3072->1024 +add", 1024, 3072, false, false, true),
    ("q3/head 1024->151936", 151936, 1024, false, false, false),
];

pub fn bench(nv: &mut NvBackend, rep: &mut Report, only: Option<&str>, rs: &[usize], peak_tflops: f64) {
    let ceiling = 828.0;
    println!("== Qwen3 16-bit linears (bf16), ceilings {ceiling} GB/s, {peak_tflops} TFLOPS ==");
    println!("{:<36} {:>5} {:>10} {:>9} {:>8} {:>8} {:>7}", "product", "rows", "us/call", "GB/s", "TFLOPS", "bw us", "tc us");
    for &(name, n, k, glu, norm, add) in SHAPES {
        if only.is_some_and(|o| !o.split('|').any(|p| name.contains(p))) {
            continue;
        }
        let rows = n * (1 + glu as usize);
        let mut rng = Rng(n as u64 * 13 + k as u64);
        let bytes: Vec<u8> = (0..rows * k).flat_map(|_| f32_to_bf16(rng.normal() * 0.05).to_le_bytes()).collect();
        let parts: Vec<&[u8]> = if glu { vec![&bytes[..bytes.len() / 2], &bytes[bytes.len() / 2..]] } else { vec![&bytes] };
        let w = Q3Mat::Half(nv.q3_load_half(DType::BF16, &parts, k, glu).unwrap());
        drop(bytes);
        let nw = nv.alloc_f32(&vec![1.0f32; k]).unwrap();
        for &r in rs {
            let x = nv.alloc_f32(&rng.normals(r * k, 1.0)).unwrap();
            let y = nv.alloc(r * n * 4).unwrap();
            let tmp = nv.alloc(w.tmp_floats(r, norm, add).max(4) * 4).unwrap();
            let a = Q3Linear { w: &w, x: x.into(), n_rows: r, norm: norm.then_some(nw.into()), eps: 1e-6, add, y: y.into(), tmp: tmp.into(), y_carried: false, x_carried: false };
            let secs = rep.time(nv, if n > 100_000 { 20 } else { 200 }, |nv| nv.q3_linear(&a).unwrap());
            rep.add(name, r, secs);
            let wb = (rows * k * 2) as f64;
            let flops = 2.0 * (r * rows * k) as f64;
            let (bw_us, tc_us) = (wb / (ceiling * 1e3), flops / (peak_tflops * 1e6));
            println!("{:<36} {:>5} {:>10.2} {:>9.0} {:>8.2} {:>8.2} {:>7.2}", name, r, secs * 1e6, wb / secs / 1e9, flops / secs / 1e12, bw_us, tc_us);
            for b in [x, y, tmp] {
                nv.free(b).unwrap();
            }
        }
        if let Q3Mat::Half(h) = w {
            nv.free(h.buf).unwrap();
        }
        nv.free(nw).unwrap();
    }
}

