//! Host models of the indexer arithmetic: the device's (f32 fma chains in
//! dim order, `kernels/q4_score.ptx`) and the CPU definition's (f64 dots),
//! and the top-`n_top` selection both feed (ties to the lower pool index).

use super::*;
use decodrs_gpu::host::f16_to_f32;

/// The pooled key of pool `j` of sequence `s` in `pool`.
pub fn pooled(h: &Host, pool: &[u8], s: usize, j: usize) -> Vec<f32> {
    let at = h.pooled_at(s, j);
    (0..IHD).map(|i| f16_to_f32(u16::from_le_bytes([pool[at + 2 * i], pool[at + 2 * i + 1]]))).collect()
}

fn inv() -> f32 {
    1.0 / (IHD as f32).sqrt()
}

/// The device's score of row `t` against `key`.
pub fn score_dev(iq: &[f32], t: usize, key: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for h in 0..IH {
        let q = &iq[(t * IH + h) * IHD..][..IHD];
        let d = q.iter().zip(key).fold(0.0f32, |acc, (&q, &k)| q.mul_add(k, acc));
        s += d.max(0.0);
    }
    s * inv()
}

/// The CPU definition's score (f64 dots).
pub fn score_cpu(iq: &[f32], t: usize, key: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for h in 0..IH {
        let q = &iq[(t * IH + h) * IHD..][..IHD];
        let d = q.iter().zip(key).map(|(&q, &k)| q as f64 * k as f64).sum::<f64>() as f32;
        s += d.max(0.0);
    }
    s * inv()
}

/// The `n_top` highest of `sc`, ties to the lower index, ascending.
pub fn top(sc: &[f32], n_top: usize) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..sc.len() as u32).collect();
    idx.sort_by(|&x, &y| sc[y as usize].total_cmp(&sc[x as usize]).then(x.cmp(&y)));
    idx.truncate(n_top);
    idx.sort_unstable();
    idx
}

/// Per row: (device scores, CPU scores) over its visible pools, or `None`
/// when it has no more than `n_top` of them.
pub fn scores(h: &Host, pool: &[u8], iq: &[f32]) -> Vec<Option<(Vec<f32>, Vec<f32>)>> {
    (0..h.n_rows)
        .map(|t| {
            let n_vis = (h.pos[t] as usize + 1) / RATIO;
            (n_vis > h.cfg.n_top).then(|| {
                let keys: Vec<Vec<f32>> = (0..n_vis).map(|j| pooled(h, pool, h.seq[t] as usize, j)).collect();
                (keys.iter().map(|k| score_dev(iq, t, k)).collect(), keys.iter().map(|k| score_cpu(iq, t, k)).collect())
            })
        })
        .collect()
}
