//! [`crate::Backend::verify_resident`] of the NVIDIA backend: re-read the
//! weights noted at upload ([`crate::resident`]) and compare their sums.

use super::NvBackend;
use crate::{Backend, Result, View};

/// Bytes downloaded per read (a multiple of [`crate::resident::BLOCK`]).
const CHUNK: usize = 32 << 20;

impl NvBackend {
    pub(crate) fn verify_resident_impl(&mut self) -> Result<(usize, Vec<String>)> {
        let card = format!("GPU {}", self.opts.device);
        let list = std::mem::take(&mut self.resident);
        let (mut bytes, mut bad) = (0, Vec::new());
        let mut back = vec![0u8; CHUNK];
        let mut r = Ok(());
        'all: for w in &list {
            for off in (0..w.len).step_by(CHUNK) {
                let got = &mut back[..CHUNK.min(w.len - off)];
                r = self.download(View { buf: w.view.buf, off: w.view.off + off }, got);
                if r.is_err() {
                    break 'all;
                }
                w.compare(&card, off, got, &mut bad);
                bytes += got.len();
            }
        }
        self.resident = list;
        r.map(|_| (bytes, bad))
    }
}
