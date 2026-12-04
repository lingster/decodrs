//! A GLU product handed to the next linear already rounded
//! (`Q3Linear::y_carried` / `x_carried`: the feed-forward's activation,
//! read by `down` alone): the pair gives the bits of the same two calls
//! without the carry, at every tile variant's row counts, for bf16 and f16
//! matrices; the CPU backend ignores the flags; a carried product that the
//! next call does not take is an error, not a silent loss.

mod common;

use common::backends;
use decodrs_gpu::host::{f32_to_bf16, f32_to_f16, Rng};
use decodrs_gpu::q3::{Q3Linear, Q3Mat, Qwen3Ops};
use decodrs_gpu::{Backend, DType};

const N_EMBD: usize = 1024;
const N_FF: usize = 3072;

fn half_bytes(rng: &mut Rng, n: usize, dt: DType) -> Vec<u8> {
    rng.normals(n, 0.05).iter().flat_map(|&v| if dt == DType::BF16 { f32_to_bf16(v) } else { f32_to_f16(v) }.to_le_bytes()).collect()
}

/// gate_up (norm, GLU) then down (+ residual) on `n` rows; returns the residual stream.
fn ffn<B: Qwen3Ops>(be: &mut B, dt: DType, n: usize, carry: bool) -> Vec<f32> {
    let mut rng = Rng(91);
    let (gate, up, down) = (half_bytes(&mut rng, N_FF * N_EMBD, dt), half_bytes(&mut rng, N_FF * N_EMBD, dt), half_bytes(&mut rng, N_EMBD * N_FF, dt));
    let nw: Vec<f32> = rng.normals(N_EMBD, 0.3).iter().map(|v| 1.0 + v).collect();
    let x = rng.normals(n * N_EMBD, 2.0);
    let wg = Q3Mat::Half(be.q3_load_half(dt, &[&gate, &up], N_EMBD, true).unwrap());
    let wd = Q3Mat::Half(be.q3_load_half(dt, &[&down], N_FF, false).unwrap());
    let (bx, bn) = (be.alloc_f32(&x).unwrap(), be.alloc_f32(&nw).unwrap());
    let act = be.alloc_f32(&vec![f32::NAN; n * N_FF]).unwrap();
    let tmp = be.alloc(wg.tmp_floats(n, true, false).max(wd.tmp_floats(n, false, true)).max(4) * 4).unwrap();
    let a = Q3Linear { w: &wg, x: bx.into(), n_rows: n, norm: Some(bn.into()), eps: 1e-6, add: false, y: act.into(), tmp: tmp.into(), y_carried: carry, x_carried: false };
    be.q3_linear(&a).unwrap();
    let b = Q3Linear { w: &wd, x: act.into(), n_rows: n, norm: None, eps: 1e-6, add: true, y: bx.into(), tmp: tmp.into(), y_carried: false, x_carried: carry };
    be.q3_linear(&b).unwrap();
    let out = be.download_f32(bx.into(), n * N_EMBD).unwrap();
    for buf in [bx, bn, act, tmp] {
        be.free(buf).unwrap();
    }
    out
}

#[test]
fn carried_activation_gives_the_bits_of_two_plain_calls() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    for dt in [DType::BF16, DType::F16] {
        for n in [1usize, 5, 16, 17, 40, 64, 65, 128, 129, 300] {
            let plain = ffn(&mut nv, dt, n, false);
            assert!(plain.iter().all(|v| v.is_finite()), "{dt:?} rows {n}: non-finite output");
            assert!(ffn(&mut nv, dt, n, true) == plain, "{dt:?} rows {n}: the carried pair differs from two plain calls");
        }
        // the CPU backend ignores the flags
        assert!(ffn(&mut cpu, dt, 5, true) == ffn(&mut cpu, dt, 5, false), "{dt:?}: cpu");
    }
}

#[test]
fn a_carried_product_must_be_taken_by_the_next_call() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(92);
    let dt = DType::BF16;
    let (gate, up) = (half_bytes(&mut rng, 64 * 128, dt), half_bytes(&mut rng, 64 * 128, dt));
    let wg = Q3Mat::Half(nv.q3_load_half(dt, &[&gate, &up], 128, true).unwrap());
    let x = nv.alloc_f32(&rng.normals(2 * 128, 1.0)).unwrap();
    let y = nv.alloc(2 * 64 * 4).unwrap();
    let tmp = nv.alloc(wg.tmp_floats(2, false, false).max(4) * 4).unwrap();
    let a = Q3Linear { w: &wg, x: x.into(), n_rows: 2, norm: None, eps: 1e-6, add: false, y: y.into(), tmp: tmp.into(), y_carried: true, x_carried: false };
    nv.q3_linear(&a).unwrap();
    // the same product again does not read the carried one
    let again = Q3Linear { y_carried: false, ..a };
    assert!(nv.q3_linear(&again).is_err(), "a carried product was dropped silently");
    // and after the error the backend is usable
    nv.q3_linear(&again).unwrap();
    assert!(nv.download_f32(y.into(), 2 * 64).unwrap().iter().all(|v| v.is_finite()));
}
