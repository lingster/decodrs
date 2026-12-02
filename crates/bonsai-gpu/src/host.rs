//! Host-side helpers shared by all backends (byte casts, f16/bf16, RoPE
//! tables). Plain Rust, no device access.

/// View an f32 slice as bytes (little endian hosts only, like the GGUF).
pub fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
/// Mutable byte view of an f32 slice.
pub fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}
/// View a u32 slice as bytes.
pub fn u32_bytes(v: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
/// View a u16 slice as bytes.
pub fn u16_bytes(v: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}

/// IEEE binary16 -> f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> IEEE binary16, round to nearest even (matches `cvt.rn.f16.f32`).
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1u32 << (shift - 1);
        let r = if rem > mid || (rem == mid && (half & 1) == 1) { half + 1 } else { half };
        return sign | r as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    let r = if rem > 0x1000 || (rem == 0x1000 && (half & 1) == 1) { half + 1 } else { half };
    sign | r as u16
}

/// bfloat16 -> f32 (exact).
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// f32 -> bfloat16, round to nearest even (ggml's `ggml_compute_fp32_to_bf16`
/// without its NaN quieting / subnormal flush, which do not occur in tests).
pub fn f32_to_bf16(f: f32) -> u16 {
    let x = f.to_bits();
    ((x.wrapping_add(0x7fff + ((x >> 16) & 1))) >> 16) as u16
}

/// `(cos, sin)` table for [`crate::Backend::rope`], mirroring ggml's
/// `ggml_mrope_cache_init` for non-interleaved MROPE (qwen35):
/// `pos` is ggml's position tensor `[4, n_tok]` flattened as
/// `pos[d*n_tok + t]` (`d` = t/h/w/e section), `sections` are the
/// `rope.dimension_sections`, `n_rot` = `rope.dimension_count`.
///
/// Pair `i` (`i < n_rot/2`) uses `theta = p_sec(i) * freq_base^(-2i/n_rot)`
/// where `sec(i)` is the section containing `i % sum(sections)`. All
/// arithmetic is f32 with the running product `theta *= theta_scale`, like
/// ggml. Returns `[n_tok, n_rot/2, 2]`.
pub fn mrope_table(pos: &[i32], n_tok: usize, sections: [usize; 4], n_rot: usize, freq_base: f32) -> Vec<f32> {
    assert!(pos.len() >= 4 * n_tok);
    let half = n_rot / 2;
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let sect_dims = sections.iter().sum::<usize>().max(1);
    let sec_w = sections[0] + sections[1];
    let sec_e = sec_w + sections[2];
    let mut out = vec![0f32; n_tok * half * 2];
    for t in 0..n_tok {
        let mut th = [pos[t] as f32, pos[n_tok + t] as f32, pos[2 * n_tok + t] as f32, pos[3 * n_tok + t] as f32];
        for i in 0..half {
            let sector = i % sect_dims;
            let which = if sector < sections[0] {
                0
            } else if sector < sec_w {
                1
            } else if sector < sec_e {
                2
            } else {
                3
            };
            let theta = th[which];
            out[(t * half + i) * 2] = theta.cos();
            out[(t * half + i) * 2 + 1] = theta.sin();
            for v in th.iter_mut() {
                *v *= theta_scale;
            }
        }
    }
    out
}

/// `(cos, sin)` table for [`crate::Backend::rope`] for plain (NEOX-paired)
/// RoPE as ggml's `ggml_rope_ext` computes it without YaRN (gemma4: both the
/// sliding-window layers, `freq_base_swa` over `n_rot` = head dim 256, and
/// the full-attention layers, `freq_base` over 512 with the
/// `rope_freqs.weight` factors): pair `i < n_rot/2` of position `p` rotates
/// by `theta_i = p * freq_base^(-2i/n_rot) / freq_factors[i]`, with the f32
/// running product `theta *= theta_scale` of `ggml_rope_cache_init`.
/// Returns `[pos.len(), n_rot/2, 2]`.
pub fn rope_table(pos: &[i32], n_rot: usize, freq_base: f32, freq_factors: Option<&[f32]>) -> Vec<f32> {
    let half = n_rot / 2;
    if let Some(ff) = freq_factors {
        assert!(ff.len() >= half);
    }
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut out = vec![0f32; pos.len() * half * 2];
    for (t, p) in pos.iter().enumerate() {
        let mut theta = *p as f32;
        for i in 0..half {
            let th = theta / freq_factors.map(|f| f[i]).unwrap_or(1.0);
            out[(t * half + i) * 2] = th.cos();
            out[(t * half + i) * 2 + 1] = th.sin();
            theta *= theta_scale;
        }
    }
    out
}

/// ggml's tanh-approximated GELU (`ggml_cuda_op_gelu_single`),
/// `0.5 x (1 + tanh(z))` with `z = sqrt(2/pi) x (1 + 0.044715 x^2)`,
/// evaluated in f64 in the algebraically identical form `x / (1 + exp(-2z))`.
/// The literal form cancels in `1 + tanh(z)` at very negative `z` (the f32
/// reference is off by up to `|x| * 2^-24` there, where the value itself is
/// below 1e-4); this is the function it approximates.
pub fn gelu(x: f32) -> f32 {
    let x = x as f64;
    let z = 0.797_884_560_802_865_4 * x * (1.0 + 0.044715 * x * x);
    (x / (1.0 + (-2.0 * z).exp())) as f32
}

/// Gemma's final logit soft-cap `cap * tanh(x / cap)` (host side: it is
/// monotonic, so it can be applied to the few candidates a sampler reads
/// back with `top_candidates` instead of to the whole row on the device).
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// Text-only convenience: ggml fills sections t/h/w with the token position
/// and e with 0.
pub fn text_positions(first: i32, n_tok: usize) -> Vec<i32> {
    let mut p = vec![0i32; 4 * n_tok];
    for t in 0..n_tok {
        for d in 0..3 {
            p[d * n_tok + t] = first + t as i32;
        }
    }
    p
}

/// In-place unnormalised fast Walsh-Hadamard transform (Sylvester order).
pub fn fwht(v: &mut [f32]) {
    let n = v.len();
    assert!(n.is_power_of_two());
    let mut h = 1;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
}

/// Tiny deterministic RNG for tests and benches (xorshift64*).
pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Approximately standard normal (sum of 4 uniforms, variance-corrected).
    pub fn normal(&mut self) -> f32 {
        let s = self.uniform() + self.uniform() + self.uniform() + self.uniform();
        (s - 2.0) * 1.732_050_8
    }
    pub fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * scale).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn f16_roundtrip_all() {
        for h in 0..=0xffffu16 {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "h={:#x} f={}", h, f);
        }
    }
    #[test]
    fn f16_rounding() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(1e6), 0x7c00);
        // halfway between 1.0 and next: ties to even
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
    }
    #[test]
    fn fwht_involution() {
        let mut r = Rng(7);
        let x = r.normals(64, 1.0);
        let mut y = x.clone();
        fwht(&mut y);
        fwht(&mut y);
        for i in 0..64 {
            assert!((y[i] / 64.0 - x[i]).abs() < 1e-5);
        }
    }
}

/// The `k` best of `v` as `(index, value)`, where "better" is: larger value,
/// then lower index; NaN counts as -inf. `k >= v.len()` returns everything.
/// (The reference behaviour of `Backend::top_candidates`.)
pub fn top_candidates(v: &[f32], k: usize) -> crate::Result<Vec<(u32, f32)>> {
    let clean = |x: f32| if x.is_nan() { f32::NEG_INFINITY } else { x };
    let mut c: Vec<(u32, f32)> = v.iter().enumerate().map(|(i, x)| (i as u32, clean(*x))).collect();
    if k < c.len() {
        let better = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        c.select_nth_unstable_by(k, better);
        c.truncate(k);
    }
    Ok(c)
}
