//! The two-device backend's own machinery: which device an op runs on, and
//! that buffer contents follow the ops across devices. (That its results
//! equal the single-device backend bit for bit on a whole model is tested in
//! `decodrs-model/tests/gpu_draft.rs`.) Skipped without two NVIDIA devices.

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv2::{Nv2Backend, Nv2Options};
use decodrs_gpu::ptq::mat_bytes;
use decodrs_gpu::{Backend, PtqMat};

fn rnd(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 33
}

fn floats(n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n).map(|_| (rnd(seed) % 2001) as f32 / 1000.0 - 1.0).collect()
}

/// A random PTQ1_0 matrix on both backends (valid blocks: any bytes whose
/// trit bytes are below 243 decode; the scale is a positive f16).
fn mats(nv: &mut Nv2Backend, cpu: &mut CpuBackend, rows: usize, cols: usize, seed: &mut u64) -> (PtqMat, PtqMat) {
    let mut data = vec![0u8; mat_bytes(rows, cols)];
    for blk in data.chunks_exact_mut(28) {
        for b in blk[..26].iter_mut() {
            *b = (rnd(seed) % 243) as u8;
        }
        blk[26..28].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
    }
    (nv.load_ptq1_0(&data, rows, cols).unwrap(), cpu.load_ptq1_0(&data, rows, cols).unwrap())
}

#[test]
fn contents_follow_the_ops_across_devices() {
    let Some(mut nv) = Nv2Backend::try_new() else { return };
    let mut cpu = CpuBackend::new();
    let mut seed = 9u64;
    let (rows, cols) = (384, 256);
    // first matrix on device 0, second on device 1
    nv.place_hint(0, 2).unwrap();
    let (w0, c0) = mats(&mut nv, &mut cpu, rows, cols, &mut seed);
    nv.place_hint(1, 2).unwrap();
    let (w1, c1) = mats(&mut nv, &mut cpu, cols, rows, &mut seed);

    let x = floats(2 * cols, &mut seed);
    let (xn, xc) = (nv.alloc_f32(&x).unwrap(), cpu.alloc_f32(&x).unwrap());
    let (yn, yc) = (nv.alloc(2 * rows * 4).unwrap(), cpu.alloc(2 * rows * 4).unwrap());
    let (zn, zc) = (nv.alloc(2 * cols * 4).unwrap(), cpu.alloc(2 * cols * 4).unwrap());
    nv.take_stats();
    // device 0, then device 1 (y crosses), then an op without a matrix that
    // must run where its input is (device 1), then device 0 again (z crosses)
    for round in 0..3 {
        nv.linear_ptq1_0(&w0, xn.into(), yn.into(), 2).unwrap();
        cpu.linear_ptq1_0(&c0, xc.into(), yc.into(), 2).unwrap();
        nv.linear_ptq1_0(&w1, yn.into(), zn.into(), 2).unwrap();
        cpu.linear_ptq1_0(&c1, yc.into(), zc.into(), 2).unwrap();
        nv.silu_mul(zn.into(), zn.into(), zn.into(), 2 * cols).unwrap();
        cpu.silu_mul(zc.into(), zc.into(), zc.into(), 2 * cols).unwrap();
        nv.add(zn.into(), xn.into(), xn.into(), 2 * cols).unwrap();
        cpu.add(zc.into(), xc.into(), xc.into(), 2 * cols).unwrap();
        let (a, b) = (nv.download_f32(xn.into(), 2 * cols).unwrap(), cpu.download_f32(xc.into(), 2 * cols).unwrap());
        let err = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        let scale = b.iter().map(|q| q.abs()).fold(0f32, f32::max);
        assert!(err <= 1e-4 * scale.max(1.0), "round {round}: max error {err} (scale {scale})");
    }
    let st = nv.take_stats();
    // y goes to device 1 every round; x goes there once for the first add
    // (afterwards both hold what the add reads) and comes back to device 0
    // for the next round's first linear
    assert_eq!(st.peer_copies, 3 + 1 + 2, "cross-device copies: {st:?}");

    // copy / zero / download over a buffer whose halves live on different
    // devices: exactly the bytes of its sources, wherever each half is
    let n = 2 * cols;
    let mut want = nv.download_f32(xn.into(), n).unwrap();
    want.extend(nv.download_f32(zn.into(), n).unwrap());
    let mn = nv.alloc(2 * n * 4).unwrap();
    nv.copy(xn.into(), mn.into(), n * 4).unwrap(); // x: where the add left it (device 1)
    nv.linear_ptq1_0(&w0, xn.into(), yn.into(), 2).unwrap(); // device 0 becomes current
    nv.copy(zn.into(), mn.at_f32(n), n * 4).unwrap(); // z: device 1 only
    nv.upload_f32(mn.at_f32(4), &want[4..12]).unwrap(); // and a piece uploaded to device 0
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&nv.download_f32(mn.at_f32(n / 2), n).unwrap()), bits(&want[n / 2..n / 2 + n]));
    let sn = nv.alloc(2 * n * 4).unwrap();
    nv.copy(mn.into(), sn.into(), 2 * n * 4).unwrap();
    nv.zero(sn.at_f32(n - 8), 16 * 4).unwrap();
    want[n - 8..n + 8].fill(0.0);
    assert_eq!(bits(&nv.download_f32(sn.into(), 2 * n).unwrap()), bits(&want));
    // a buffer no op ever touched reads back as zeros without existing on a device
    let fresh = nv.alloc(64).unwrap();
    assert_eq!(nv.download_f32(fresh.into(), 16).unwrap(), vec![0f32; 16]);
    let before = nv.allocated_bytes();
    for b in [xn, yn, zn, mn, sn, fresh, w0.buf, w1.buf] {
        nv.free(b).unwrap();
    }
    // both devices gave their copies back (what remains is the kernels' own scratch)
    let after = nv.allocated_bytes();
    assert!(after[0] + 5 * n * 4 <= before[0] && after[1] + 5 * n * 4 <= before[1], "{before:?} -> {after:?}");
}

#[test]
fn weights_are_placed_by_the_split() {
    for (split, want) in [(0.0f32, [1, 1, 1, 1]), (0.5, [0, 0, 1, 1]), (1.0, [0, 0, 0, 0])] {
        let Some(mut nv) = Nv2Backend::try_with_options(Nv2Options { split, ..Default::default() }) else { return };
        let mut cpu = CpuBackend::new();
        let mut seed = 3u64;
        for (part, dev) in want.into_iter().enumerate() {
            nv.place_hint(part, 4).unwrap();
            let before = nv.allocated_bytes();
            let (m, _) = mats(&mut nv, &mut cpu, 256, 128, &mut seed);
            let after = nv.allocated_bytes();
            // small matrices share a slab per device, so the home device's own count
            // need not grow; the other device must not have been touched
            assert_eq!(nv.weight_device(m.buf), Some(dev), "split {split}: part {part} must be on device {dev}");
            assert!(after[dev] >= before[dev] && after[1 - dev] == before[1 - dev], "split {split}: part {part} allocated on device {}: {before:?} -> {after:?}", 1 - dev);
        }
    }
}
