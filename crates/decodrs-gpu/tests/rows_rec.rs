//! Multi-sequence serving: the batched recurrent ops (`conv_silu_rows`,
//! `gdn_delta_rows`, `kernels/rows_rec.ptx`).
//!
//! One launch serves one token of each of R sequences, every row with its
//! own state. The rule (docs/agentic-serving.md): a row's result must not
//! depend on what else is in the pass. So outputs AND updated states must
//! equal, bit for bit, a one-token `conv_silu` / `gdn_delta` per sequence,
//! for any subset and order of sequences; and agree with the CPU oracle.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, GdnArgs, View};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

struct Data {
    hk: usize,
    hv: usize,
    s: usize,
    n_seq: usize,
    qkv: Vec<f32>,
    gates: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    state: Vec<f32>,
}

fn data(rng: &mut Rng, hk: usize, hv: usize, s: usize, n_seq: usize, rows: usize) -> Data {
    let w = 2 * hk * s + hv * s;
    Data {
        hk,
        hv,
        s,
        n_seq,
        qkv: rng.normals(rows * w, 1.0),
        gates: rng.normals(rows * 2 * hv, 1.0),
        dt: rng.normals(hv, 0.5),
        a: rng.normals(hv, 0.3).iter().map(|v| -v.abs() - 0.05).collect(),
        // a gap between the sequences' states, as a pass's state buffer has
        state: rng.normals(n_seq * (hv * s * s + 64), 0.05),
    }
}

/// One token of the sequences `seqs` (row r = sequence seqs[r]); `batched`:
/// one `gdn_delta_rows`, else one `gdn_delta` per row. Returns (out, states).
fn run_gdn(be: &mut dyn Backend, d: &Data, seqs: &[usize], stacked: bool, batched: bool) -> (Vec<f32>, Vec<f32>) {
    let (hk, hv, s) = (d.hk, d.hv, d.s);
    let n = seqs.len();
    let w = 2 * hk * s + hv * s;
    let slen = hv * s * s + 64;
    // gates: stacked = row r holds [alpha | beta]; else alpha rows then beta rows
    let (gate_stride, beta_off) = if stacked { (2 * hv, hv) } else { (hv, n * hv) };
    let mut gates = vec![0f32; n * 2 * hv];
    for r in 0..n {
        gates[r * gate_stride..][..hv].copy_from_slice(&d.gates[r * 2 * hv..][..hv]);
        gates[r * gate_stride + beta_off..][..hv].copy_from_slice(&d.gates[r * 2 * hv + hv..][..hv]);
    }
    let qkv = be.alloc_f32(&d.qkv[..n * w]).unwrap();
    let gb = be.alloc_f32(&gates).unwrap();
    let dt = be.alloc_f32(&d.dt).unwrap();
    let a = be.alloc_f32(&d.a).unwrap();
    let state = be.alloc_f32(&d.state).unwrap();
    let out = be.alloc(n * hv * s * 4).unwrap();
    let states: Vec<View> = seqs.iter().map(|q| state.at_f32(q * slen + 32)).collect();
    let args = GdnArgs { qkv: qkv.into(), alpha: gb.into(), beta: gb.at_f32(beta_off), dt_bias: dt.into(), a: a.into(), state: states[0], out: out.into(), n_tok: 1, hk, hv, s, eps: 1e-6 };
    if batched {
        be.gdn_delta_rows(&args, gate_stride, &states).unwrap();
    } else {
        for r in 0..n {
            let one = GdnArgs { qkv: qkv.at_f32(r * w), alpha: gb.at_f32(r * gate_stride), beta: gb.at_f32(r * gate_stride + beta_off), state: states[r], out: out.at_f32(r * hv * s), ..args };
            be.gdn_delta(&one).unwrap();
        }
    }
    let o = be.download_f32(out.into(), n * hv * s).unwrap();
    let st = be.download_f32(state.into(), d.n_seq * slen).unwrap();
    for b in [qkv, gb, dt, a, state, out] {
        be.free(b).unwrap();
    }
    (o, st)
}

#[test]
fn gdn_rows_equal_one_call_per_sequence_bitwise() {
    let Some((mut cpu, mut nv)) = common::backends() else { return };
    let mut rng = Rng(11);
    for (hk, hv, s, n_seq) in [(16usize, 48usize, 128usize, 16usize), (2, 6, 64, 5), (1, 3, 32, 4)] {
        let d = data(&mut rng, hk, hv, s, n_seq, n_seq);
        let all: Vec<usize> = (0..n_seq).collect();
        let rev: Vec<usize> = (0..n_seq).rev().step_by(2).collect();
        for seqs in [&all[..1], &all[..2], &all[..], &rev[..], &[n_seq - 1, 0, 2][..]] {
            for stacked in [true, false] {
                let what = format!("hk {hk} hv {hv} s {s}, sequences {seqs:?}, stacked {stacked}");
                let (o1, s1) = run_gdn(&mut nv, &d, seqs, stacked, false);
                let (o2, s2) = run_gdn(&mut nv, &d, seqs, stacked, true);
                assert_eq!(bits(&o2), bits(&o1), "{what}: outputs");
                assert_eq!(bits(&s2), bits(&s1), "{what}: states");
                // sequences not in the pass are untouched
                let slen = hv * s * s + 64;
                for q in (0..n_seq).filter(|q| !seqs.contains(q)) {
                    assert_eq!(bits(&s2[q * slen..(q + 1) * slen]), bits(&d.state[q * slen..(q + 1) * slen]), "{what}: sequence {q} was not in the pass");
                }
                let (oc, sc) = run_gdn(&mut cpu, &d, seqs, stacked, true);
                common::assert_close(&format!("{what}: out vs cpu"), &o2, &oc, 2e-4, 2e-4 * common::rms(&oc));
                common::assert_close(&format!("{what}: state vs cpu"), &s2, &sc, 2e-4, 2e-4 * common::rms(&sc));
            }
        }
    }
}

fn run_conv(be: &mut dyn Backend, x: &[f32], state: &[f32], kernel: &[f32], seqs: &[usize], ch: usize, ks: usize, batched: bool) -> (Vec<f32>, Vec<f32>) {
    let n = seqs.len();
    let slen = ch * (ks - 1) + 8;
    let bx = be.alloc_f32(&x[..n * ch]).unwrap();
    let bs = be.alloc_f32(state).unwrap();
    let bk = be.alloc_f32(kernel).unwrap();
    let by = be.alloc(n * ch * 4).unwrap();
    let states: Vec<View> = seqs.iter().map(|q| bs.at_f32(q * slen + 4)).collect();
    if batched {
        be.conv_silu_rows(bx.into(), &states, bk.into(), by.into(), ch, ks).unwrap();
    } else {
        for r in 0..n {
            be.conv_silu(bx.at_f32(r * ch), states[r], bk.into(), by.at_f32(r * ch), 1, ch, ks).unwrap();
        }
    }
    let y = be.download_f32(by.into(), n * ch).unwrap();
    let st = be.download_f32(bs.into(), state.len()).unwrap();
    for b in [bx, bs, bk, by] {
        be.free(b).unwrap();
    }
    (y, st)
}

#[test]
fn conv_rows_equal_one_call_per_sequence_bitwise() {
    let Some((mut cpu, mut nv)) = common::backends() else { return };
    let mut rng = Rng(23);
    for (ch, ks, n_seq) in [(10240usize, 4usize, 16usize), (300, 2, 3), (129, 8, 7)] {
        let slen = ch * (ks - 1) + 8;
        let x = rng.normals(n_seq * ch, 1.0);
        let state = rng.normals(n_seq * slen, 1.0);
        let kernel = rng.normals(ch * ks, 0.5);
        let all: Vec<usize> = (0..n_seq).collect();
        let odd: Vec<usize> = (0..n_seq).rev().step_by(2).collect();
        for seqs in [&all[..1], &all[..], &odd[..]] {
            let what = format!("ch {ch} ks {ks}, sequences {seqs:?}");
            let (y1, s1) = run_conv(&mut nv, &x, &state, &kernel, seqs, ch, ks, false);
            let (y2, s2) = run_conv(&mut nv, &x, &state, &kernel, seqs, ch, ks, true);
            assert_eq!(bits(&y2), bits(&y1), "{what}: outputs");
            assert_eq!(bits(&s2), bits(&s1), "{what}: states");
            let (yc, sc) = run_conv(&mut cpu, &x, &state, &kernel, seqs, ch, ks, true);
            common::assert_close(&format!("{what}: y vs cpu"), &y2, &yc, 1e-5, 1e-5);
            common::assert_close(&format!("{what}: state vs cpu"), &s2, &sc, 0.0, 0.0);
        }
    }
}

/// Two passes with different sets of sequences in a row: the cached offset
/// table must follow.
#[test]
fn rows_offset_table_follows_the_pass() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(5);
    let d = data(&mut rng, 2, 6, 64, 6, 6);
    for seqs in [&[0usize, 1, 2][..], &[5, 3][..], &[0, 1, 2][..], &[2, 1, 0, 4][..]] {
        let (o1, s1) = run_gdn(&mut nv, &d, seqs, true, false);
        let (o2, s2) = run_gdn(&mut nv, &d, seqs, true, true);
        assert_eq!(bits(&o2), bits(&o1), "sequences {seqs:?}: outputs");
        assert_eq!(bits(&s2), bits(&s1), "sequences {seqs:?}: states");
    }
}

/// The key/value append of a pass: each row to its own destination.
#[test]
fn store_f16_rows_equal_one_call_per_row() {
    let Some((mut cpu, mut nv)) = common::backends() else { return };
    let mut rng = Rng(31);
    let (n, n_seq) = (1024usize, 9usize);
    let x = rng.normals(n_seq * n, 3.0);
    let slen = 3 * n * 2 + 6;
    let go = |be: &mut dyn Backend, seqs: &[usize], batched: bool| {
        let bx = be.alloc_f32(&x[..seqs.len() * n]).unwrap();
        let bd = be.alloc(n_seq * slen).unwrap();
        be.zero(bd.into(), n_seq * slen).unwrap();
        // sequence q appends at its own position q % 3
        let dsts: Vec<View> = seqs.iter().map(|q| bd.at(q * slen + (q % 3) * n * 2)).collect();
        if batched {
            be.store_f16_rows(bx.into(), &dsts, n).unwrap();
        } else {
            for (r, d) in dsts.iter().enumerate() {
                be.store_f16(bx.at_f32(r * n), *d, n).unwrap();
            }
        }
        let mut out = vec![0u8; n_seq * slen];
        be.download(bd.into(), &mut out).unwrap();
        be.free(bx).unwrap();
        be.free(bd).unwrap();
        out
    };
    for seqs in [&[0usize][..], &[0, 1, 2, 3, 4, 5, 6, 7, 8][..], &[7, 2, 5][..], &[8, 0][..]] {
        let one = go(&mut nv, seqs, false);
        assert_eq!(go(&mut nv, seqs, true), one, "sequences {seqs:?}");
        assert_eq!(go(&mut cpu, seqs, true), one, "sequences {seqs:?} vs cpu");
    }
}
