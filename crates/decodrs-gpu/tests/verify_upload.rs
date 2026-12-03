//! Verified uploads (decodrs_gpu::verify): a byte corrupted on the device
//! after an upload is found, logged, re-uploaded and the data ends right;
//! corruption that persists through every re-upload fails the load. On the
//! NVIDIA backend (load_qmat's device image) and the CPU backend.
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{arith, random_matrix, QFmt};
use decodrs_gpu::{verify, Backend};

fn check(be: &mut dyn Backend) {
    let mut rng = Rng(71);
    // plain verified upload, one bad transfer: repaired
    let data: Vec<u8> = (0..(5 << 20) + 13).map(|_| rng.next_u64() as u8).collect();
    let b = be.alloc(data.len()).unwrap();
    let m0 = verify::mismatches();
    verify::inject_faults(1);
    be.upload_verified(b.into(), &data, "test buffer").unwrap();
    assert_eq!(verify::mismatches(), m0 + 1, "the corrupted chunk was found");
    let mut back = vec![0u8; data.len()];
    be.download(b.into(), &mut back).unwrap();
    assert!(back == data, "repaired");
    // corruption on every attempt: the upload fails after the retries
    verify::inject_faults(1 + verify::RETRIES);
    let e = be.upload_verified(b.into(), &data, "test buffer").unwrap_err();
    assert!(e.to_string().contains("still differ"), "{e}");
    verify::inject_faults(0);
    be.free(b).unwrap();
}

#[test]
fn corrupted_uploads_are_found_and_repaired() {
    check(&mut CpuBackend::new());
    let Some(mut nv) = NvBackend::try_new() else { return };
    check(&mut nv);
    // load_qmat's device image with verification on: one bad transfer
    let mut rng = Rng(72);
    let (rows, cols) = (256usize, 2304usize);
    let w = random_matrix(QFmt::Nvfp4, &mut rng, rows, cols, 1);
    nv.set_verify_uploads(true);
    nv.set_upload_label("test.nvfp4");
    let m0 = verify::mismatches();
    verify::inject_faults(1);
    let m = nv.load_qmat(QFmt::Nvfp4, &w, rows, cols, 1, None).unwrap();
    nv.set_verify_uploads(false);
    assert_eq!(verify::mismatches(), m0 + 1);
    let x = rng.normals(cols, 1.0);
    let bx = nv.alloc_f32(&x).unwrap();
    let by = nv.alloc(rows * 4).unwrap();
    nv.linear_q(&m, bx.into(), by.into(), 1).unwrap();
    let got = nv.download_f32(by.into(), rows).unwrap();
    let want = arith::reference(QFmt::Nvfp4, &w, rows, cols, None, &x, &[(0, 0)]);
    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "the repaired matrix computes the right bits");
    // off: nothing is checked, the fault stays
    verify::inject_faults(1);
    let m1 = nv.load_qmat(QFmt::Nvfp4, &w, rows, cols, 1, None).unwrap();
    assert_eq!(verify::inject_faults_left(), 1, "no verified upload ran");
    verify::inject_faults(0);
    let _ = m1;
}
