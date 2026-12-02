//! Which device holds the current bytes of each range of a mirrored buffer.

/// Bit `d` set: device `d` holds the current contents of the range.
pub(crate) type Mask = u8;
pub(crate) const BOTH: Mask = 3;

/// A partition of `[0, size)` into runs with one [`Mask`] each
/// (sorted by start, neighbours with equal masks merged).
#[derive(Clone, Debug)]
pub(crate) struct RangeMap {
    /// `(start, mask)`; a run ends where the next one starts (the last at `size`).
    runs: Vec<(usize, Mask)>,
    size: usize,
}

impl RangeMap {
    pub fn new(size: usize, mask: Mask) -> Self {
        RangeMap { runs: vec![(0, mask)], size }
    }

    /// Index of the run containing `pos` (`pos < size`).
    fn find(&self, pos: usize) -> usize {
        self.runs.partition_point(|r| r.0 <= pos) - 1
    }

    /// Mask at `pos`.
    pub fn at(&self, pos: usize) -> Mask {
        self.runs[self.find(pos.min(self.size.saturating_sub(1)))].1
    }

    /// The sub-ranges `(start, end, mask)` of `[lo, hi)` in order.
    pub fn query(&self, lo: usize, hi: usize, out: &mut Vec<(usize, usize, Mask)>) {
        out.clear();
        let hi = hi.min(self.size);
        if lo >= hi {
            return;
        }
        let mut i = self.find(lo);
        while i < self.runs.len() && self.runs[i].0 < hi {
            let end = self.runs.get(i + 1).map_or(self.size, |r| r.0);
            out.push((self.runs[i].0.max(lo), end.min(hi), self.runs[i].1));
            i += 1;
        }
    }

    /// `true` when every byte of `[lo, hi)` has bit `d` set (the common case, checked first).
    pub fn all_on(&self, lo: usize, hi: usize, d: usize) -> bool {
        let hi = hi.min(self.size);
        if lo >= hi {
            return true;
        }
        let mut i = self.find(lo);
        while i < self.runs.len() && self.runs[i].0 < hi {
            if self.runs[i].1 & (1 << d) == 0 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Set `[lo, hi)` to `mask`.
    pub fn set(&mut self, lo: usize, hi: usize, mask: Mask) {
        let hi = hi.min(self.size);
        if lo >= hi {
            return;
        }
        let first = self.find(lo);
        let last = self.find(hi - 1);
        if first == last && self.runs[first].1 == mask {
            return;
        }
        let after = self.runs[last].1;
        let last_end = self.runs.get(last + 1).map_or(self.size, |r| r.0);
        let mut new: Vec<(usize, Mask)> = Vec::with_capacity(3);
        if self.runs[first].0 < lo {
            new.push(self.runs[first]);
        }
        new.push((lo, mask));
        if hi < last_end {
            new.push((hi, after));
        }
        self.runs.splice(first..=last, new);
        // merge equal neighbours around the edit
        let from = first.saturating_sub(1);
        let mut i = from;
        while i + 1 < self.runs.len() && i <= from + 4 {
            if self.runs[i].1 == self.runs[i + 1].1 {
                self.runs.remove(i + 1);
            } else {
                i += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random edits against a plain per-byte array.
    #[test]
    fn matches_a_byte_array() {
        let size = 257;
        let mut m = RangeMap::new(size, BOTH);
        let mut r = vec![BOTH; size];
        let mut seed = 12345u64;
        let mut rnd = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut q = Vec::new();
        for _ in 0..20000 {
            let lo = rnd(size);
            let hi = lo + 1 + rnd(size - lo);
            let mask = 1 + rnd(3) as Mask;
            m.set(lo, hi, mask);
            r[lo..hi].fill(mask);
            let (a, b) = (rnd(size), rnd(size + 1));
            let (a, b) = (a.min(b), a.max(b));
            m.query(a, b, &mut q);
            let mut pos = a;
            for &(s, e, k) in &q {
                assert_eq!(s, pos);
                assert!(e > s && r[s..e].iter().all(|x| *x == k));
                pos = e;
            }
            assert_eq!(pos, if a < b { b } else { a });
            for d in 0..2 {
                assert_eq!(m.all_on(a, b, d), r[a..b].iter().all(|x| x & (1 << d) != 0));
            }
            assert!(m.runs.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 != w[1].1), "{:?}", m.runs);
            assert_eq!(m.at(a), r[a]);
        }
    }
}
