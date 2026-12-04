//! Resident-weight check (`DECODRS_VERIFY_RESIDENT=1`): every weight a
//! verified upload ([`crate::verify`]) put on a device is summed in
//! [`BLOCK`]-byte blocks as it is uploaded; [`crate::Backend::verify_resident`]
//! later downloads the buffers again and reports each block whose sums
//! changed: the card, the weight's name, the byte offset, and for a single
//! flipped bit the byte's value at upload and now.
//!
//! Why: a card without ECC can alter a weight after the upload check passed;
//! everything computed from then on is silently wrong (seen twice on the
//! dual-3090 host). The sums cost 24 bytes per 4 KiB (0.6 %) of host memory
//! and a download of all weights per check, so it is opt-in.

use crate::View;

/// Bytes summed together.
pub const BLOCK: usize = 4096;

/// `DECODRS_VERIFY_RESIDENT=1`.
pub fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_VERIFY_RESIDENT").is_ok_and(|v| v == "1"))
}

/// Sums of one block's little-endian 64-bit words `w_i` (the tail zero
/// padded): their xor (the flipped bits, if one word changed), the sum of
/// `(i + 1) w_i` (which word), and a mixing hash (any other change).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sum {
    xor: u64,
    wsum: u64,
    hash: u64,
}

fn words(block: &[u8]) -> impl Iterator<Item = u64> + '_ {
    block.chunks(8).map(|c| {
        let mut b = [0u8; 8];
        b[..c.len()].copy_from_slice(c);
        u64::from_le_bytes(b)
    })
}

pub fn sum(block: &[u8]) -> Sum {
    let mut s = Sum { xor: 0, wsum: 0, hash: 0xcbf2_9ce4_8422_2325 };
    for (i, w) in words(block).enumerate() {
        s.xor ^= w;
        s.wsum = s.wsum.wrapping_add((i as u64 + 1).wrapping_mul(w));
        s.hash = (s.hash ^ w).wrapping_mul(0x100_0000_01b3).rotate_left(29);
    }
    s
}

/// One uploaded weight (or piece of one): where it is and its block sums.
#[derive(Clone, Debug)]
pub struct Resident {
    pub view: View,
    pub len: usize,
    pub what: String,
    sums: Vec<Sum>,
}

impl Resident {
    pub fn new(view: View, data: &[u8], what: &str) -> Resident {
        Resident { view, len: data.len(), what: what.to_string(), sums: data.chunks(BLOCK).map(sum).collect() }
    }

    /// Compare `got`, the bytes now at `off` (a multiple of [`BLOCK`]) of
    /// this weight, with the sums taken at upload; one line per differing block.
    pub fn compare(&self, card: &str, off: usize, got: &[u8], out: &mut Vec<String>) {
        for (bi, block) in got.chunks(BLOCK).enumerate() {
            let (old, new) = (self.sums[off / BLOCK + bi], sum(block));
            if old != new {
                let at = off + bi * BLOCK;
                out.push(format!("{card}: {} ({} bytes): block at +{at} changed since upload: {}", self.what, self.len, describe(old, new, block, at)));
            }
        }
    }
}

/// What changed in a block, as far as its sums tell.
fn describe(old: Sum, new: Sum, block: &[u8], at: usize) -> String {
    let mask = old.xor ^ new.xor;
    if mask.count_ones() == 1 {
        let bit = mask.trailing_zeros() as usize;
        let delta = new.wsum.wrapping_sub(old.wsum);
        // the word whose bit `bit` flipped: (i + 1) * (+-2^bit) == delta, sign from the bit's value now
        for (i, w) in words(block).enumerate() {
            let step = (i as u64 + 1).wrapping_mul(1u64 << bit);
            let want = if w & mask != 0 { step } else { step.wrapping_neg() };
            if want == delta && sum_with(block, i, w ^ mask) == old {
                let byte = i * 8 + bit / 8;
                let now = block[byte];
                return format!("ONE BIT: byte +{} bit {}: {:02x} at upload, {:02x} now", at + byte, bit % 8, now ^ (1 << (bit % 8)), now);
            }
        }
    }
    format!("more than one bit, or more than one word (xor of the block's words changed by {mask:016x}); bytes now begin {:02x?}", &block[..block.len().min(16)])
}

/// The block's sums with word `i` replaced by `w`.
fn sum_with(block: &[u8], i: usize, w: u64) -> Sum {
    let mut b = block.to_vec();
    let n = (b.len() - i * 8).min(8);
    b[i * 8..i * 8 + n].copy_from_slice(&w.to_le_bytes()[..n]);
    sum(&b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> Vec<u8> {
        (0..3 * BLOCK + 100).map(|i| (i * 31 % 251) as u8).collect()
    }

    #[test]
    fn unchanged_data_reports_nothing() {
        let d = data();
        let r = Resident::new(View { buf: crate::Buf(1), off: 0 }, &d, "w");
        let mut out = Vec::new();
        r.compare("GPU 0", 0, &d, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn one_flipped_bit_is_located_with_both_values() {
        let d = data();
        let r = Resident::new(View { buf: crate::Buf(1), off: 0 }, &d, "w");
        for at in [5usize, BLOCK + 4095, 3 * BLOCK + 99] {
            let mut bad = d.clone();
            bad[at] ^= 0x10;
            let mut out = Vec::new();
            // compared in two pieces, as a chunked download does
            r.compare("GPU 1", 0, &bad[..2 * BLOCK], &mut out);
            r.compare("GPU 1", 2 * BLOCK, &bad[2 * BLOCK..], &mut out);
            assert_eq!(out.len(), 1, "{out:?}");
            let want = format!("ONE BIT: byte +{at} bit 4: {:02x} at upload, {:02x} now", d[at], bad[at]);
            assert!(out[0].starts_with("GPU 1: w") && out[0].ends_with(&want), "{}", out[0]);
        }
    }

    #[test]
    fn a_larger_change_is_reported_as_such() {
        let d = data();
        let r = Resident::new(View { buf: crate::Buf(1), off: 0 }, &d, "w");
        let mut bad = d.clone();
        bad[10] ^= 1;
        bad[2000] ^= 1;
        let mut out = Vec::new();
        r.compare("GPU 0", 0, &bad, &mut out);
        assert_eq!(out.len(), 1);
        assert!(out[0].contains("more than one bit"), "{}", out[0]);
    }
}
