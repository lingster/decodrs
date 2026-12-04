//! The two host decoders of every quantized format agree bit for bit:
//! decodrs-gpu's `qmat::dequantize_row` (the definition the kernels
//! implement) and decodrs-gguf's `dequant::dequantize` (the CPU model's), on
//! random blocks of every format and on the ggml fixture.
use decodrs_gpu::host::Rng;
use decodrs_gpu::qmat::{dequantize_row, random_matrix, ALL};

fn agree(fmt: decodrs_gpu::qmat::QFmt, bytes: &[u8], n: usize, what: &str) {
    let (mut a, mut b) = (vec![0f32; n], vec![1f32; n]);
    dequantize_row(fmt, bytes, &mut a);
    assert!(decodrs_gguf::dequant::dequantize(fmt.ggml_type(), bytes, &mut b), "{fmt:?}: decodrs-gguf has no dequantiser");
    for i in 0..n {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "{what} {fmt:?} weight {i}: {} vs {}", a[i], b[i]);
    }
}

#[test]
fn random_blocks_of_every_format() {
    let mut rng = Rng(81);
    for fmt in ALL {
        let cols = 1024;
        let w = random_matrix(fmt, &mut rng, 16, cols, 1);
        agree(fmt, &w, 16 * cols, "random");
    }
}

#[test]
fn ggml_fixture() {
    let b: &[u8] = include_bytes!("data/ggml_dequant.bin");
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
    let mut o = 0;
    while o < b.len() {
        let (t, n, nb) = (u(o) as u32, u(o + 4), u(o + 8));
        let fmt = decodrs_gpu::qmat::QFmt::from_ggml(t).unwrap();
        agree(fmt, &b[o + 12..o + 12 + nb], n, "fixture");
        o += 12 + nb + 4 * n;
    }
}
