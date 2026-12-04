//! `bench -- qw --only moe`: a MoE layer's routed and shared experts, the
//! three calls the model made (`linear_q_moe_unfused`: four launches at a
//! few rows) against `linear_q_moe` (the shared expert riding in the routed
//! launches: two), on the real shapes of the general build and of
//! Qwen4-35B-A3B, random weights in their formats, random routes.
use super::super::{Rec, Report};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{linear_q_moe_unfused, Backend, QMoe};

/// (name, routed gate/up, routed down, shared gate / up / down, cols,
/// routed nff, shared nff, experts, per row)
type Shape = (&'static str, QFmt, QFmt, [QFmt; 3], usize, usize, usize, usize, usize);

const SHAPES: &[Shape] = &[
    ("moe/q2 shared Q3K+Q2_0->Q4_0", QFmt::Q2_0, QFmt::Q2_0, [QFmt::Q3K, QFmt::Q2_0, QFmt::Q4_0], 2560, 640, 640, 512, 10),
    ("moe/q2 shared Q2_0+Q3K->IQ4_NL", QFmt::Q2_0, QFmt::Q2_0, [QFmt::Q2_0, QFmt::Q3K, QFmt::Iq4Nl], 2560, 640, 640, 512, 10),
    ("moe/35b iq4xs+q4k shared Q8_0", QFmt::Iq4Xs, QFmt::Q4K, [QFmt::Q8_0, QFmt::Q8_0, QFmt::Q8_0], 2048, 512, 512, 256, 8),
];

pub fn bench(nv: &mut NvBackend, rep: &mut Report, rs: &[usize]) {
    println!("{:<44} {:>5} {:>10}", "moe layer (routed + shared)", "rows", "us/call");
    for &(name, fg, fd, sh, cols, nff, nsh, n_mat, k) in SHAPES {
        let mut rng = Rng(cols as u64 + n_mat as u64);
        let glu = nv.load_qmat_glu(fg, &random_matrix(fg, &mut rng, nff, cols, n_mat), &random_matrix(fg, &mut rng, nff, cols, n_mat), nff, cols, n_mat).unwrap();
        let down = nv.load_qmat(fd, &random_matrix(fd, &mut rng, cols, nff, n_mat), cols, nff, n_mat, None).unwrap();
        let dims = [(nsh, cols), (nsh, cols), (cols, nsh)];
        let [sg, su, sd] = [0, 1, 2].map(|i| nv.load_qmat(sh[i], &random_matrix(sh[i], &mut rng, dims[i].0, dims[i].1, 1), dims[i].0, dims[i].1, 1, None).unwrap());
        for &r in rs {
            let mut ids = Vec::new();
            for _ in 0..r {
                let mut row: Vec<u32> = Vec::new();
                while row.len() < k {
                    let e = (rng.next_u64() % n_mat as u64) as u32;
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                ids.extend(row);
            }
            let bi = nv.alloc(ids.len() * 4).unwrap();
            nv.upload(bi.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let x = nv.alloc_f32(&rng.normals(r * cols, 1.0)).unwrap();
            let b = [r * k * nff, r * k * cols, 2 * r * nsh, r * cols].map(|n| nv.alloc(n * 4).unwrap());
            let m = QMoe { glu, down, sh_gate: sg, sh_up: su, sh_down: sd, x: x.into(), ids: bi.into(), k, act: b[0].into(), y: b[1].into(), sh_gu: b[2].into(), sh_y: b[3].into(), n_rows: r };
            for (kind, fused) in [("3 calls", false), ("linear_q_moe", true)] {
                let label = format!("{name} {kind}");
                let secs = rep.time(nv, 100, |nv| if fused { nv.linear_q_moe(&m).unwrap() } else { linear_q_moe_unfused(nv, &m).unwrap() });
                println!("{:<44} {:>5} {:>10.1}", label, r, secs * 1e6);
                rep.recs.push(Rec { name: format!("{label}/r{r}"), n_tok: r, us: secs * 1e6 });
            }
            for buf in b.into_iter().chain([x, bi]) {
                nv.free(buf).unwrap();
            }
        }
        for w in [glu, down, sg, su, sd] {
            nv.free(w.buf).unwrap();
        }
    }
}
