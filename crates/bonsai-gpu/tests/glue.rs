//! Elementwise / glue ops: NVIDIA kernels vs the scalar CPU oracle.
mod common;
use bonsai_gpu::host::Rng;
use bonsai_gpu::Backend;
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
