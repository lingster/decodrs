//! The resident-weight check on the device: a weight uploaded with
//! verification is re-read unchanged, and a bit flipped on the device after
//! the upload check is found, located and described.

use decodrs_gpu::{Backend, View};

#[test]
fn a_bit_flipped_after_upload_is_found() {
    // the switch is read once per process: set it before the first upload
    std::env::set_var("DECODRS_VERIFY_RESIDENT", "1");
    let Some(mut nv) = decodrs_gpu::nv::NvBackend::try_new() else { return };
    let data: Vec<u8> = (0..(40usize << 20) + 123).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let buf = nv.alloc(data.len()).unwrap();
    nv.upload_verified(buf.into(), &data, "test weight").unwrap();
    let (bytes, bad) = nv.verify_resident().unwrap();
    assert_eq!((bytes, bad.len()), (data.len(), 0), "{bad:?}");
    // past the first 32 MiB download chunk, in the last partial block
    let at = (40usize << 20) + 100;
    nv.upload(View { buf, off: at }, &[data[at] ^ 0x40]).unwrap();
    let (_, bad) = nv.verify_resident().unwrap();
    assert_eq!(bad.len(), 1, "{bad:?}");
    let want = format!("ONE BIT: byte +{at} bit 6: {:02x} at upload, {:02x} now", data[at], data[at] ^ 0x40);
    assert!(bad[0].starts_with("GPU 0: test weight") && bad[0].ends_with(&want), "{}", bad[0]);
    // a freed weight is no longer checked
    nv.free(buf).unwrap();
    assert_eq!(nv.verify_resident().unwrap(), (0, Vec::new()));
}
