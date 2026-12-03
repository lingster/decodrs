//! `ink_linear_q_many_small` (an attention layer's quantized projections
//! and its small dense products in one call) against `linear_q_many` then
//! `ink_linear_small` on the same device, bit for bit: BF16 and F32 dense
//! weights, row counts on both sides of the glue's small/big variant
//! switch and of the few-row / tensor-core switch.
mod common;
use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::ink::{InkDense, InklingOps};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, DType, QLinear};
use common::qmat::same_bits;

#[test]
fn one_launch_equals_the_two_calls() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(51);
    let cols = 2304;
    let qrows = [3072usize, 3072, 384, 1024, 1024];
    // (rows, cols, dtype): sink, k / v conv taps, an F32 one of other width
    let dense = [(24usize, 2304usize, DType::BF16), (32, 2304, DType::BF16), (40, 260, DType::F32)];
    let qm: Vec<_> = qrows.iter().map(|&r| nv.load_qmat(QFmt::Q8_0, &random_matrix(QFmt::Q8_0, &mut rng, r, cols, 1), r, cols, 1, None).unwrap()).collect();
    let dw: Vec<_> = dense
        .iter()
        .map(|&(r, c, dt)| {
            let v = rng.normals(r * c, 0.05);
            match dt {
                DType::BF16 => {
                    let b: Vec<u8> = v.iter().flat_map(|f| f32_to_bf16(*f).to_le_bytes()).collect();
                    let buf = nv.alloc(b.len()).unwrap();
                    nv.upload(buf.into(), &b).unwrap();
                    buf
                }
                _ => nv.alloc_f32(&v).unwrap(),
            }
        })
        .collect();
    for n in [1usize, 2, 3, 8, 16, 17, 30] {
        let x = nv.alloc_f32(&rng.normals(n * cols, 1.0)).unwrap();
        let x2 = nv.alloc_f32(&rng.normals(n * 260, 1.0)).unwrap();
        let mut outs = Vec::new();
        for pass in 0..2 {
            let ys: Vec<_> = qrows.iter().map(|&r| nv.alloc(n * r * 4).unwrap()).collect();
            let yd: Vec<_> = dense.iter().map(|&(r, _, _)| nv.alloc(n * r * 4).unwrap()).collect();
            let ops: Vec<QLinear> = (0..5).map(|j| QLinear { w: qm[j], x: x.into(), y: ys[j].into() }).collect();
            let small: Vec<InkDense> = (0..3).map(|j| InkDense { w: dw[j].into(), dtype: dense[j].2, rows: dense[j].0, cols: dense[j].1, x: if dense[j].1 == cols { x.into() } else { x2.into() }, y: yd[j].into() }).collect();
            if pass == 0 {
                nv.linear_q_many(&ops, n).unwrap();
                nv.ink_linear_small(&small, n).unwrap();
            } else {
                nv.ink_linear_q_many_small(&ops, &small, n).unwrap();
            }
            let mut o = Vec::new();
            for (b, &r) in ys.iter().zip(&qrows).chain(yd.iter().zip(dense.iter().map(|d| &d.0))) {
                o.push(nv.download_f32((*b).into(), n * r).unwrap());
                nv.free(*b).unwrap();
            }
            outs.push(o);
        }
        for j in 0..outs[0].len() {
            same_bits(&format!("n={n} product {j}"), &outs[1][j], &outs[0][j]);
        }
        nv.free(x).unwrap();
        nv.free(x2).unwrap();
    }
}
