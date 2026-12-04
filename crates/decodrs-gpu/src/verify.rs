//! Verified uploads: after a weight buffer is uploaded, read it back in
//! chunks and compare with the host bytes; a chunk that differs is logged
//! (buffer name, offset, the differing bytes), uploaded again and checked
//! again, up to [`RETRIES`] times, and the load fails if it still differs.
//!
//! Why: on a card without ECC a weight that arrives (or stays) wrong makes
//! a server wrong for its whole lifetime. Opt-in per backend
//! ([`crate::Backend::set_verify_uploads`]); the Inkling loader turns it on
//! unless `DECODRS_VERIFY_UPLOAD=0`.

use crate::{Backend, Error, Result, View};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Re-uploads of a differing chunk before the load fails.
pub const RETRIES: usize = 3;
/// Bytes compared per download.
const CHUNK: usize = 32 << 20;

static MISMATCHES: AtomicUsize = AtomicUsize::new(0);
static FAULTS: AtomicUsize = AtomicUsize::new(0);

/// Chunks found differing since the process started (each re-check counts).
pub fn mismatches() -> usize {
    MISMATCHES.load(Ordering::Relaxed)
}

/// Test hook: corrupt one byte on the device after each of the next `n`
/// uploads a verified upload makes (the first attempt and re-uploads),
/// before it is checked, as a bad transfer would.
pub fn inject_faults(n: usize) {
    FAULTS.store(n, Ordering::Relaxed);
}

/// Faults still armed (tests).
pub fn inject_faults_left() -> usize {
    FAULTS.load(Ordering::Relaxed)
}

fn fault<B: Backend + ?Sized>(be: &mut B, dst: View, data: &[u8]) -> Result<()> {
    if data.is_empty() || FAULTS.load(Ordering::Relaxed) == 0 {
        return Ok(());
    }
    FAULTS.fetch_sub(1, Ordering::Relaxed);
    let at = data.len() / 2;
    be.upload(View { buf: dst.buf, off: dst.off + at }, &[!data[at]])
}

/// `upload(dst, data)`, then compare and repair as described above.
pub fn upload_verified<B: Backend + ?Sized>(be: &mut B, dst: View, data: &[u8], what: &str) -> Result<()> {
    be.upload(dst, data)?;
    fault(be, dst, data)?;
    let mut back = vec![0u8; CHUNK.min(data.len())];
    for (ci, chunk) in data.chunks(CHUNK).enumerate() {
        let off = ci * CHUNK;
        let v = View { buf: dst.buf, off: dst.off + off };
        let got = &mut back[..chunk.len()];
        let mut tries = 0;
        loop {
            be.download(v, got)?;
            if *got == *chunk {
                break;
            }
            let diff: Vec<usize> = got.iter().zip(chunk).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
            if diff.is_empty() {
                break;
            }
            MISMATCHES.fetch_add(1, Ordering::Relaxed);
            let show: Vec<String> = diff.iter().take(8).map(|&i| format!("+{}: host {:02x} device {:02x}", off + i, chunk[i], got[i])).collect();
            eprintln!(
                "decodrs-gpu: upload mismatch in {what} ({} bytes), chunk at {off}: {} bytes differ (attempt {}): {}",
                data.len(),
                diff.len(),
                tries + 1,
                show.join(", ")
            );
            if tries == RETRIES {
                return Err(Error::Device(format!("{what}: {} bytes still differ after {RETRIES} re-uploads (chunk at {off})", diff.len())));
            }
            tries += 1;
            be.upload(v, chunk)?;
            fault(be, v, chunk)?;
        }
    }
    be.note_resident(dst, data, what);
    Ok(())
}
