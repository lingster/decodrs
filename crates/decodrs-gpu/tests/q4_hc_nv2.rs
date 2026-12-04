//! The quantized mixer (`q4_mix_q` with the device glue ops) through the
//! two-card backend: weights and gamma placed on card 1 and then card 0
//! (`place_hint`), activations written on the host; the ops run on the card
//! of their inputs. Both cards (same architecture) must give the same bits,
//! close to `CpuBackend`. Skipped without two NVIDIA devices.
#[path = "q4_common/mod.rs"]
mod q4;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv2::Nv2Backend;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, View};
use q4::hc::{run_mix_q, MixQW, HC};
use q4::{assert_rel, bits, Bufs, OutIn, Q4Be};

impl Q4Be for Nv2Backend {
    fn param_f32(&mut self, b: &mut Bufs, v: &[f32]) -> View {
        self.param_bytes(b, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    fn param_bytes(&mut self, b: &mut Bufs, v: &[u8]) -> View {
        let buf = self.q4_load_dense(v).unwrap();
        b.0.push(buf);
        buf.into()
    }
}

#[test]
fn q4_mix_q_on_either_card() {
    let Some(mut nv) = Nv2Backend::try_new() else {
        eprintln!("two NVIDIA devices needed: skipped");
        return;
    };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(701);
    let (n, rank, r, k) = (2048usize, 256usize, 5usize, 8usize);
    let w = HC * n;
    let (down, inject, up) = (random_matrix(QFmt::Q8_0, &mut rng, rank, w, 1), random_matrix(QFmt::Q8_0, &mut rng, HC, w, 1), random_matrix(QFmt::Q6K, &mut rng, w, rank, 1));
    let wq = MixQW { n, rank, down: (QFmt::Q8_0, &down), inject: Some((QFmt::Q8_0, &inject)), up: (QFmt::Q6K, &up) };
    let res = rng.normals(r * w, 1.0);
    let norm: Vec<f32> = rng.normals(w, 0.2).iter().map(|v| 0.02 * (1.0 + v)).collect();
    let (src, wts, shared, sgate, inj) = (rng.normals(r * k * n, 0.5), rng.normals(r * k, 0.1), rng.normals(r * n, 0.5), rng.normals(r, 0.3), rng.normals(r * HC, 1.0));
    let add = Some((OutIn::Moe { src: &src, wts: &wts, k, shared: &shared, sgate: &sgate }, &inj[..]));
    let want = run_mix_q(&mut cpu, &wq, r, &res, add.as_ref(), &norm, false);
    let mut got = Vec::new();
    for card in [1usize, 0] {
        nv.place_hint(card, 2).unwrap();
        got.push(run_mix_q(&mut nv, &wq, r, &res, add.as_ref(), &norm, false));
    }
    for (i, g) in got.iter().enumerate() {
        let what = format!("nv2 card {} mix_q", 1 - i);
        assert_rel(&format!("{what} res"), &g.0, &want.0, 1e-6);
        assert_rel(&format!("{what} cur"), &g.1, &want.1, 5e-2);
        assert_rel(&format!("{what} inj"), &g.2, &want.2, 5e-2);
    }
    let (a, b) = (&got[0], &got[1]);
    assert_eq!(bits(&a.0), bits(&b.0), "mix_q res: cards differ");
    assert_eq!(bits(&a.1), bits(&b.1), "mix_q cur: cards differ");
    assert_eq!(bits(&a.2), bits(&b.2), "mix_q inj: cards differ");
}
