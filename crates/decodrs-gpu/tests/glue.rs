//! Elementwise / glue ops: NVIDIA kernels vs the scalar CPU oracle.
mod common;
use decodrs_gpu::host::Rng;
#[allow(unused_imports)]
use decodrs_gpu::{Backend, NormKind};
use common::*;

#[test]
fn add_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(11);
    for n in [1usize, 31, 256, 5120, 70001] {
        let a = rng.normals(n, 3.0);
        let b = rng.normals(n, 3.0);
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let ba = be.alloc_f32(&a).unwrap();
            let bb = be.alloc_f32(&b).unwrap();
            let by = be.alloc(n * 4 + 8).unwrap();
            be.add(ba.into(), bb.into(), by.at(4), n).unwrap();
            // in place too
            be.add(ba.into(), bb.into(), ba.into(), n).unwrap();
            let y = be.download_f32(by.into(), n + 2).unwrap();
            let y2 = be.download_f32(ba.into(), n).unwrap();
            (y, y2)
        });
        // IEEE add is exact-rounded on both sides: bitwise equal
        assert_eq!(c.0, g.0, "n={}", n);
        assert_eq!(c.1, g.1);
        assert_eq!(g.0[0], 0.0);
        assert_eq!(g.0[n + 1], 0.0, "wrote past the end");
    }
}

#[test]
fn norm_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(12);
    // (n_groups, dim, x_stride, with weight)
    for (ng, dim, xs, hw) in [(1usize, 5120usize, 5120usize, true), (3, 5120, 5120, true), (24 * 3, 256, 512, true), (48 * 2, 128, 128, true), (7, 100, 131, false), (5, 33, 33, false)] {
        for kind in [NormKind::Rms, NormKind::L2] {
            let x = rng.normals((ng - 1) * xs + dim, 4.0);
            let w = rng.normals(dim, 1.0);
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let bx = be.alloc_f32(&x).unwrap();
                let bw = be.alloc_f32(&w).unwrap();
                let by = be.alloc(ng * dim * 4).unwrap();
                be.norm(kind, bx.into(), xs, by.into(), ng, dim, if hw { Some(bw.into()) } else { None }, 1e-6).unwrap();
                let y = be.download_f32(by.into(), ng * dim).unwrap();
                // in place when contiguous
                let mut y2 = Vec::new();
                if xs == dim {
                    be.norm(kind, bx.into(), xs, bx.into(), ng, dim, if hw { Some(bw.into()) } else { None }, 1e-6).unwrap();
                    y2 = be.download_f32(bx.into(), ng * dim).unwrap();
                }
                (y, y2)
            });
            // sum of squares: f32 pairwise-ish on GPU vs f64 on CPU -> relative
            // 1e-6 on the scale; products add 2 more roundings. 1e-5 is ~10x margin.
            assert_close(&format!("{:?} ng={} dim={}", kind, ng, dim), &g.0, &c.0, 1e-5, 1e-7);
            assert_close("in place", &g.1, &c.1, 1e-5, 1e-7);
        }
    }
    // eps matters: all-zero group must give zeros, tiny group is damped
    let x = vec![0f32; 256];
    let (c, g) = both(&mut cpu, &mut nv, |be| {
        let bx = be.alloc_f32(&x).unwrap();
        be.norm(NormKind::Rms, bx.into(), 256, bx.into(), 1, 256, None, 1e-6).unwrap();
        be.download_f32(bx.into(), 256).unwrap()
    });
    assert_eq!(c, g);
}

#[test]
fn hadamard_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(13);
    for (n_tok, width, block) in [(1usize, 5120usize, 1024usize), (3, 17408, 1024), (2, 6144, 1024), (5, 96, 32), (2, 8, 2)] {
        let x = rng.normals(n_tok * width, 2.0);
        let signs: Vec<f32> = (0..width).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
        for (use_signs, after) in [(false, false), (true, false), (true, true)] {
            let (c, g) = both(&mut cpu, &mut nv, |be| {
                let bx = be.alloc_f32(&x).unwrap();
                let bs = be.alloc_f32(&signs).unwrap();
                let by = be.alloc(n_tok * width * 4).unwrap();
                let s = if use_signs { Some(bs.into()) } else { None };
                be.hadamard(bx.into(), by.into(), n_tok, width, block, s, after).unwrap();
                let y = be.download_f32(by.into(), n_tok * width).unwrap();
                be.hadamard(bx.into(), bx.into(), n_tok, width, block, s, after).unwrap();
                let y2 = be.download_f32(bx.into(), n_tok * width).unwrap();
                (y, y2)
            });
            // same butterfly network on both sides (adds/subs are exactly
            // rounded) and one multiply: bitwise equal
            assert_eq!(c.0, g.0, "n_tok={} width={} block={} signs={} after={}", n_tok, width, block, use_signs, after);
            assert_eq!(c.1, g.1, "in place");
        }
    }
}

#[test]
fn zero_clears_exactly_the_range() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(19);
    // the default (upload in 1 MiB pieces) and the device memset must agree,
    // including a range longer than one piece and odd offsets
    for (n, off, len) in [(100usize, 4usize, 40usize), (700_000, 12, 2_500_000), (64, 0, 256), (16, 8, 0)] {
        let x = rng.normals(n, 1.0);
        let (c, g) = both(&mut cpu, &mut nv, |be| {
            let b = be.alloc_f32(&x).unwrap();
            be.zero(b.at(off), len).unwrap();
            let y = be.download_f32(b.into(), n).unwrap();
            be.free(b).unwrap();
            y
        });
        assert_eq!(c, g, "n={n} off={off} len={len}");
        for (i, v) in g.iter().enumerate() {
            let inside = i * 4 >= off && i * 4 < off + len;
            assert_eq!(*v == 0.0, inside || x[i] == 0.0, "element {i} (n={n} off={off} len={len})");
        }
    }
}
