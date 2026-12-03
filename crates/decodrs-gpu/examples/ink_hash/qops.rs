//! The Q8_0 / NVFP4 ops for `ink_hash`: linear_q (attn_q, head),
//! linear_q_many (an attention layer's five projections),
//! linear_q_experts (NVFP4 and Q8_0 gate+up and per-slot down),
//! ink_experts_situ, ink_linear_q_many_small and embed_q, on the model's
//! shapes with random weights (cached on disk, generated once).
use super::{Bufs, Out, ROWS};
use decodrs_gpu::host::{f32_to_bf16, Rng};
use decodrs_gpu::ink::{InkDense, InklingOps};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, DType, QLinear, QMat};

const N: usize = 2304;
const K: usize = 8;
const VOCAB: usize = 201_024;
const PROJ: [usize; 5] = [3072, 3072, 384, 1024, 1024];

pub struct Weights {
    head: QMat,
    proj: Vec<QMat>,
    fp4_gu: QMat,
    fp4_down: QMat,
    q8_gu: QMat,
    q8_down: QMat,
}

/// Load (or generate) a matrix; hash the bytes the device should hold
/// (`load/host`) and what it holds right after the upload (`load/device`).
fn load(nv: &mut NvBackend, out: &Out, name: &str, fmt: QFmt, rows: usize, cols: usize, n_mat: usize) -> QMat {
    let dir = std::env::var("INK_HASH_DATA").unwrap_or_else(|_| "/data/cache/bonsai/ink-hash-data".into());
    std::fs::create_dir_all(&dir).unwrap();
    let path = format!("{dir}/{name}.bin");
    let mut rng = Rng(super::fnv(name.as_bytes()) | 1);
    let data = match std::fs::read(&path) {
        Ok(d) if d.len() == fmt.mat_bytes(rows, cols, n_mat.max(1)) => d,
        _ => {
            let d = random_matrix(fmt, &mut rng, rows, cols, n_mat.max(1));
            std::fs::write(&path, &d).unwrap();
            d
        }
    };
    let scale: Vec<f32> = (0..n_mat).map(|i| 0.5 + (i % 7) as f32 / 7.0).collect();
    let m = nv.load_qmat(fmt, &data, rows, cols, n_mat.max(1), (n_mat > 0).then_some(&scale[..])).unwrap();
    if out.wanted(&format!("load/{name}")) {
        out.put_host(&format!("load/host/{name}"), &decodrs_gpu::qmat::to_device(fmt, &data, rows, cols, n_mat.max(1)));
        let bytes = fmt.device_mat_bytes(rows, cols) * n_mat.max(1);
        out.put(nv, &format!("load/device/{name}"), m.buf.into(), bytes);
    }
    m
}

impl Weights {
    pub fn load(nv: &mut NvBackend, out: &Out) -> Weights {
        Weights {
            head: load(nv, out, "q8_head", QFmt::Q8_0, VOCAB, N, 0),
            proj: PROJ.iter().enumerate().map(|(j, &r)| load(nv, out, &format!("q8_proj{j}"), QFmt::Q8_0, r, N, 0)).collect(),
            fp4_gu: load(nv, out, "fp4_gu", QFmt::Nvfp4, 2 * 1152, N, 128),
            fp4_down: load(nv, out, "fp4_down", QFmt::Nvfp4, N, 1152, 128),
            q8_gu: load(nv, out, "q8_gu", QFmt::Q8_0, 2 * 1152, N, 128),
            q8_down: load(nv, out, "q8_down", QFmt::Q8_0, N, 1152, 128),
        }
    }
    /// The weights as the device holds them now (after the ops): a change
    /// here is memory or transfer corruption, not an op.
    pub fn hash(&self, nv: &mut NvBackend, out: &Out) {
        let named = [("head", &self.head), ("fp4_gu", &self.fp4_gu), ("fp4_down", &self.fp4_down), ("q8_gu", &self.q8_gu), ("q8_down", &self.q8_down)];
        const PN: [&str; 5] = ["proj0", "proj1", "proj2", "proj3", "proj4"];
        for (n, m) in named.into_iter().chain(self.proj.iter().enumerate().map(|(j, m)| (PN[j], m))) {
            let name = format!("weights/{n}/{}x{}", m.rows, m.n_mat);
            if out.wanted(&name) {
                let bytes = nv.size_of(m.buf).unwrap();
                out.put(nv, &name, m.buf.into(), bytes);
            }
        }
    }
    pub fn free(self, nv: &mut NvBackend) {
        let all = [self.head, self.fp4_gu, self.fp4_down, self.q8_gu, self.q8_down].into_iter().chain(self.proj);
        for m in all {
            nv.free(m.buf).unwrap();
            if let Some(s) = m.scale {
                nv.free(s).unwrap();
            }
        }
    }
}

fn route(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut ids = Vec::new();
    for _ in 0..n {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < K {
            let e = (rng.next_u64() % 128) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    ids
}

pub fn run(nv: &mut NvBackend, w: &mut Weights, out: &Out) {
    for r in ROWS {
        let tag = |op: &str| format!("{op}/r{r}");
        let mut rng = Rng(super::fnv(format!("qops{r}").as_bytes()) | 1);
        let mut b = Bufs(Vec::new());
        let xs: Vec<_> = (0..3).map(|_| b.f32(nv, &rng.normals(r * N, 1.0))).collect();
        if out.wanted(&tag("linear_q/attn_q")) {
            let y = b.f32(nv, &vec![0.0; r * 3072]);
            nv.linear_q(&w.proj[0], xs[0], y, r).unwrap();
            out.put(nv, &format!("{}/y", tag("linear_q/attn_q")), y, r * 3072 * 4);
        }
        if out.wanted(&tag("linear_q/head")) {
            let y = b.f32(nv, &vec![0.0; r * VOCAB]);
            nv.linear_q(&w.head, xs[1], y, r).unwrap();
            out.put(nv, &format!("{}/y", tag("linear_q/head")), y, r * VOCAB * 4);
        }
        let which = [0usize, 0, 0, 1, 2];
        if out.wanted(&tag("linear_q_many")) || out.wanted(&tag("many_small")) {
            for fused in [false, true] {
                let op = if fused { "many_small" } else { "linear_q_many" };
                if !out.wanted(&tag(op)) {
                    continue;
                }
                let ys: Vec<_> = PROJ.iter().map(|&m| b.f32(nv, &vec![0.0; r * m])).collect();
                let ops: Vec<QLinear> = (0..5).map(|j| QLinear { w: w.proj[j], x: xs[which[j]], y: ys[j] }).collect();
                let mut drng = Rng(5);
                let small: Vec<InkDense> = [24usize, 32, 32]
                    .iter()
                    .enumerate()
                    .map(|(j, &rows)| {
                        let wb: Vec<u8> = drng.normals(rows * N, 0.05).iter().flat_map(|f| f32_to_bf16(*f).to_le_bytes()).collect();
                        InkDense { w: b.bytes(nv, &wb), dtype: DType::BF16, rows, cols: N, x: xs[j], y: b.f32(nv, &vec![0.0; r * rows]) }
                    })
                    .collect();
                if fused {
                    nv.ink_linear_q_many_small(&ops, &small, r).unwrap();
                } else {
                    nv.linear_q_many(&ops, r).unwrap();
                }
                for (j, y) in ys.iter().enumerate() {
                    out.put(nv, &format!("{}/y{j}", tag(op)), *y, r * PROJ[j] * 4);
                }
                if fused {
                    for (j, d) in small.iter().enumerate() {
                        out.put(nv, &format!("{}/small{j}", tag(op)), d.y, r * d.rows * 4);
                    }
                }
            }
        }
        let ids = route(&mut rng, r);
        let idv = b.u32(nv, &ids);
        let xslot = b.f32(nv, &rng.normals(r * K * 1152, 1.0));
        for (fmtn, gu, down) in [("fp4", w.fp4_gu, w.fp4_down), ("q8", w.q8_gu, w.q8_down)] {
            let n = format!("experts/{fmtn}/gate_up");
            if out.wanted(&tag(&n)) {
                let y = b.f32(nv, &vec![0.0; r * K * 2304]);
                nv.linear_q_experts(&gu, xs[0], false, idv, K, y, r).unwrap();
                out.put(nv, &format!("{}/y", tag(&n)), y, r * K * 2304 * 4);
            }
            let n = format!("experts/{fmtn}/down");
            if out.wanted(&tag(&n)) {
                let y = b.f32(nv, &vec![0.0; r * K * N]);
                nv.linear_q_experts(&down, xslot, true, idv, K, y, r).unwrap();
                out.put(nv, &format!("{}/y", tag(&n)), y, r * K * N * 4);
            }
            let n = format!("experts_situ/{fmtn}");
            if out.wanted(&tag(&n)) {
                let act = b.f32(nv, &vec![0.0; r * K * 1152]);
                nv.ink_experts_situ(&gu, xs[0], idv, K, act, r, 4.0, 25.0).unwrap();
                out.put(nv, &format!("{}/act", tag(&n)), act, r * K * 1152 * 4);
            }
        }
        if out.wanted(&tag("embed_q")) {
            let toks: Vec<u32> = (0..r).map(|_| (rng.next_u64() % VOCAB as u64) as u32).collect();
            let y = b.f32(nv, &vec![0.0; r * N]);
            nv.embed_q(&w.head, &toks, y).unwrap();
            out.put(nv, &format!("{}/y", tag("embed_q")), y, r * N * 4);
        }
        b.free(nv);
    }
}
