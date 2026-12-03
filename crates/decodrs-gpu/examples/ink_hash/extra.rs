//! The other backend ops the Inkling pass calls for `ink_hash`: `norm`
//! (RMS with weight, the token-embedding and attention-input norms) and
//! `top_candidates` (the sampler's logits, k = 40). `top_candidates`
//! returns an unordered superset: `sorted` hashes its pairs in the
//! sampler's order (larger value, then lower index), `raw` in the order
//! returned, `len` its size.
use super::{Bufs, Out, ROWS};
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, NormKind};

const N: usize = 2304;
const VOCAB: usize = 200_058;

pub fn run(nv: &mut NvBackend, out: &Out) {
    for r in ROWS {
        let name = format!("norm/r{r}");
        if out.wanted(&name) {
            let mut rng = Rng(super::fnv(name.as_bytes()) | 1);
            let mut b = Bufs(Vec::new());
            let (x, w, y) = (b.f32(nv, &rng.normals(r * N, 1.0)), b.f32(nv, &rng.normals(N, 1.0)), b.f32(nv, &vec![0.0; r * N]));
            nv.norm(NormKind::Rms, x, N, y, r, N, Some(w), 1e-6).unwrap();
            out.put(nv, &format!("{name}/y"), y, r * N * 4);
            b.free(nv);
        }
    }
    for t in 0..4 {
        let name = format!("top_candidates/t{t}");
        if !out.wanted(&name) {
            continue;
        }
        let mut rng = Rng(super::fnv(name.as_bytes()) | 1);
        let mut b = Bufs(Vec::new());
        let x = b.f32(nv, &rng.normals(VOCAB, 3.0));
        let raw = nv.top_candidates(x, VOCAB, 40).unwrap();
        let mut sorted = raw.clone();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let bytes = |v: &[(u32, f32)]| -> Vec<u8> { v.iter().flat_map(|(i, f)| i.to_le_bytes().into_iter().chain(f.to_le_bytes())).collect() };
        out.put_host(&format!("{name}/top40"), &bytes(&sorted[..40]));
        out.put_host(&format!("{name}/sorted"), &bytes(&sorted));
        out.put_host(&format!("{name}/raw"), &bytes(&raw));
        out.put_host(&format!("{name}/len"), &(raw.len() as u32).to_le_bytes());
        b.free(nv);
    }
}
