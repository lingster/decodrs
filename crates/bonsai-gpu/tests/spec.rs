//! Draft-and-verify decode ops and the MTP head's 6-bit linear.
//!
//! The speculative recurrent ops must reproduce, **bit for bit**, what the
//! plain ops give when the same tokens are evaluated one call at a time:
//! a draft pass followed by a replay must leave exactly the state (and have
//! produced exactly the outputs) of ordinary token-by-token decoding.
mod common;
use bonsai_gpu::cpu::CpuBackend;
use bonsai_gpu::host::Rng;
use bonsai_gpu::nv::NvBackend;
use bonsai_gpu::{q6, Backend, DType, GdnArgs, GdnSpecArgs};
use common::*;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

struct Conv {
    ch: usize,
    ks: usize,
    kernel: Vec<f32>,
    state0: Vec<f32>,
}

/// conv_silu_spec over `[pre] ++ x`; returns (y, state after).
fn conv_spec(be: &mut dyn Backend, c: &Conv, pre: Option<&[f32]>, x: &[f32], n_keep: usize) -> (Vec<f32>, Vec<f32>) {
    let n_tok = x.len() / c.ch;
    let rows = n_tok + pre.is_some() as usize;
    let bx = be.alloc_f32(x).unwrap();
    let bp = pre.map(|p| be.alloc_f32(p).unwrap());
    let bs = be.alloc_f32(&c.state0).unwrap();
    let bk = be.alloc_f32(&c.kernel).unwrap();
    let by = be.alloc(rows * c.ch * 4).unwrap();
    be.conv_silu_spec(bp.map(Into::into), bx.into(), bs.into(), bk.into(), by.into(), n_tok, c.ch, c.ks, n_keep).unwrap();
    let y = be.download_f32(by.into(), rows * c.ch).unwrap();
    let st = be.download_f32(bs.into(), c.state0.len()).unwrap();
    for b in [bx, bs, bk, by].into_iter().chain(bp) {
        be.free(b).unwrap();
    }
    (y, st)
}

/// Plain conv_silu one row per call; returns (y rows, state after each row).
fn conv_steps(be: &mut dyn Backend, c: &Conv, rows: &[f32]) -> (Vec<f32>, Vec<Vec<f32>>) {
    let n = rows.len() / c.ch;
    let bx = be.alloc_f32(rows).unwrap();
    let bs = be.alloc_f32(&c.state0).unwrap();
    let bk = be.alloc_f32(&c.kernel).unwrap();
    let by = be.alloc(n * c.ch * 4).unwrap();
    let mut states = Vec::new();
    for t in 0..n {
        be.conv_silu(bx.at_f32(t * c.ch), bs.into(), bk.into(), by.at_f32(t * c.ch), 1, c.ch, c.ks).unwrap();
        states.push(be.download_f32(bs.into(), c.state0.len()).unwrap());
    }
    let y = be.download_f32(by.into(), n * c.ch).unwrap();
    for b in [bx, bs, bk, by] {
        be.free(b).unwrap();
    }
    (y, states)
}

#[test]
fn conv_spec_equals_stepwise_conv_bitwise() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(11);
    for (ch, ks) in [(10240usize, 4usize), (130, 4), (64, 2), (300, 5)] {
        let c = Conv { ch, ks, kernel: rng.normals(ch * ks, 0.5), state0: rng.normals(ch * (ks - 1), 1.0) };
        let rows = rng.normals(3 * ch, 1.0);
        let (y_ref, st_ref) = conv_steps(&mut nv, &c, &rows);
        // (pre-roll?, tokens, n_keep): the passes draft decoding issues
        for (npre, n_tok, n_keep) in [(0usize, 1usize, 1usize), (0, 2, 1), (0, 2, 2), (1, 2, 2), (1, 2, 3), (1, 0, 1), (1, 1, 2), (1, 1, 1), (0, 3, 3), (0, 3, 0)] {
            let n = npre + n_tok;
            let pre = (npre == 1).then(|| &rows[..ch]);
            let (y, st) = conv_spec(&mut nv, &c, pre, &rows[npre * ch..n * ch], n_keep);
            let what = format!("ch {ch} ks {ks} pre {npre} n_tok {n_tok} keep {n_keep}");
            assert_eq!(bits(&y), bits(&y_ref[..n * ch]), "{what}: outputs");
            let want = if n_keep == 0 { &c.state0 } else { &st_ref[n_keep - 1] };
            assert_eq!(bits(&st), bits(want), "{what}: carried state");
            // and the generic (default) implementation agrees
            let (yc, sc) = conv_spec(&mut cpu, &c, pre, &rows[npre * ch..n * ch], n_keep);
            assert_close(&format!("{what}: cpu y"), &y, &yc, 1e-5, 1e-6);
            assert_close(&format!("{what}: cpu state"), &st, &sc, 1e-6, 1e-7);
        }
    }
}

struct Gdn {
    hk: usize,
    hv: usize,
    s: usize,
    dt: Vec<f32>,
    a: Vec<f32>,
    state0: Vec<f32>,
}

impl Gdn {
    fn w(&self) -> usize {
        (2 * self.hk + self.hv) * self.s
    }
}

/// gdn_delta_spec; gates of the non-pre-roll tokens are laid out with
/// `stride` floats per token as [alpha | beta | junk]. Returns (out, state).
#[allow(clippy::too_many_arguments)]
fn gdn_spec(be: &mut dyn Backend, g: &Gdn, qkv: &[f32], alpha: &[f32], beta: &[f32], npre: usize, spec: bool, stride: usize) -> (Vec<f32>, Vec<f32>) {
    let n = qkv.len() / g.w();
    let hv = g.hv;
    let mut gates = vec![7.7f32; (n - npre).max(1) * stride];
    for t in npre..n {
        gates[(t - npre) * stride..][..hv].copy_from_slice(&alpha[t * hv..(t + 1) * hv]);
        gates[(t - npre) * stride + hv..][..hv].copy_from_slice(&beta[t * hv..(t + 1) * hv]);
    }
    let bq = be.alloc_f32(qkv).unwrap();
    let bg = be.alloc_f32(&gates).unwrap();
    let bpre = be.alloc_f32(&[&alpha[..hv], &beta[..hv]].concat()).unwrap();
    let bdt = be.alloc_f32(&g.dt).unwrap();
    let ba = be.alloc_f32(&g.a).unwrap();
    let bs = be.alloc_f32(&g.state0).unwrap();
    let bo = be.alloc(n * hv * g.s * 4).unwrap();
    let gdn = GdnArgs { qkv: bq.into(), alpha: bg.into(), beta: bg.at_f32(hv), dt_bias: bdt.into(), a: ba.into(), state: bs.into(), out: bo.into(), n_tok: n, hk: g.hk, hv, s: g.s, eps: 1e-6 };
    be.gdn_delta_spec(&GdnSpecArgs { gdn, gate_stride: stride, pre: (npre == 1).then(|| (bpre.into(), bpre.at_f32(hv))), spec }).unwrap();
    let out = be.download_f32(bo.into(), n * hv * g.s).unwrap();
    let st = be.download_f32(bs.into(), g.state0.len()).unwrap();
    for b in [bq, bg, bpre, bdt, ba, bs, bo] {
        be.free(b).unwrap();
    }
    (out, st)
}

/// Plain gdn_delta one token per call: (out rows, state after each token).
fn gdn_steps(be: &mut dyn Backend, g: &Gdn, qkv: &[f32], alpha: &[f32], beta: &[f32]) -> (Vec<f32>, Vec<Vec<f32>>) {
    let n = qkv.len() / g.w();
    let hv = g.hv;
    let bq = be.alloc_f32(qkv).unwrap();
    let bal = be.alloc_f32(alpha).unwrap();
    let bbe = be.alloc_f32(beta).unwrap();
    let bdt = be.alloc_f32(&g.dt).unwrap();
    let ba = be.alloc_f32(&g.a).unwrap();
    let bs = be.alloc_f32(&g.state0).unwrap();
    let bo = be.alloc(n * hv * g.s * 4).unwrap();
    let mut states = Vec::new();
    for t in 0..n {
        be.gdn_delta(&GdnArgs {
            qkv: bq.at_f32(t * g.w()),
            alpha: bal.at_f32(t * hv),
            beta: bbe.at_f32(t * hv),
            dt_bias: bdt.into(),
            a: ba.into(),
            state: bs.into(),
            out: bo.at_f32(t * hv * g.s),
            n_tok: 1,
            hk: g.hk,
            hv,
            s: g.s,
            eps: 1e-6,
        })
        .unwrap();
        states.push(be.download_f32(bs.into(), g.state0.len()).unwrap());
    }
    let out = be.download_f32(bo.into(), n * hv * g.s).unwrap();
    for b in [bq, bal, bbe, bdt, ba, bs, bo] {
        be.free(b).unwrap();
    }
    (out, states)
}

#[test]
fn gdn_spec_equals_stepwise_gdn_bitwise() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(12);
    for (hk, hv, s) in [(16usize, 48usize, 128usize), (2, 6, 64), (3, 3, 32)] {
        let g = Gdn { hk, hv, s, dt: rng.normals(hv, 0.5), a: rng.normals(hv, 0.3).iter().map(|v| -v.abs() - 0.05).collect(), state0: rng.normals(hv * s * s, 0.2) };
        let qkv = rng.normals(3 * g.w(), 1.0);
        let alpha = rng.normals(3 * hv, 1.0);
        let beta = rng.normals(3 * hv, 1.0);
        let (o_ref, st_ref) = gdn_steps(&mut nv, &g, &qkv, &alpha, &beta);
        for (npre, n, spec, stride) in [(0usize, 1usize, false, hv), (0, 2, true, 2 * hv), (0, 2, false, 2 * hv), (1, 3, true, 2 * hv), (1, 3, false, 2 * hv + 5), (1, 1, false, 2 * hv), (1, 2, true, 2 * hv), (0, 1, true, 2 * hv), (0, 3, false, 2 * hv)] {
            if stride < 2 * hv && n - npre > 1 {
                continue;
            }
            let what = format!("{hk}/{hv}/{s} pre {npre} n {n} spec {spec}");
            let (o, st) = gdn_spec(&mut nv, &g, &qkv[..n * g.w()], &alpha[..n * hv], &beta[..n * hv], npre, spec, stride.max(2 * hv));
            assert_eq!(bits(&o), bits(&o_ref[..n * hv * s]), "{what}: outputs");
            let kept = n - spec as usize;
            let want = if kept == 0 { &g.state0 } else { &st_ref[kept - 1] };
            assert_eq!(bits(&st), bits(want), "{what}: carried state");
            let (oc, sc) = gdn_spec(&mut cpu, &g, &qkv[..n * g.w()], &alpha[..n * hv], &beta[..n * hv], npre, spec, stride.max(2 * hv));
            assert_close(&format!("{what}: cpu out"), &o, &oc, 2e-3, 2e-3 * rms(&oc));
            assert_close(&format!("{what}: cpu state"), &st, &sc, 2e-3, 2e-3 * rms(&sc));
        }
    }
}

/// The dense linear below the batch threshold: each token bit-identical to
/// evaluating it alone (alpha/beta stacked rows, BF16 like the model).
#[test]
fn dense_two_tokens_equal_two_launches_bitwise() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(13);
    for (rows, cols, dt) in [(96usize, 5120usize, DType::BF16), (48, 5120, DType::F16), (7, 300, DType::F32), (2048, 5120, DType::F16)] {
        let w: Vec<f32> = rng.normals(rows * cols, 0.05);
        let wb: Vec<u8> = match dt {
            DType::F32 => bonsai_gpu::host::f32_bytes(&w).to_vec(),
            DType::F16 => w.iter().flat_map(|v| bonsai_gpu::host::f32_to_f16(*v).to_le_bytes()).collect(),
            DType::BF16 => w.iter().flat_map(|v| bonsai_gpu::host::f32_to_bf16(*v).to_le_bytes()).collect(),
        };
        let bw = nv.alloc(wb.len()).unwrap();
        nv.upload(bw.into(), &wb).unwrap();
        let x = rng.normals(3 * cols, 1.0);
        let bx = nv.alloc_f32(&x).unwrap();
        let by = nv.alloc(3 * rows * 4).unwrap();
        for n in [2usize, 3] {
            nv.linear_dense(bw.into(), dt, rows, cols, bx.into(), by.into(), n).unwrap();
            let y = nv.download_f32(by.into(), n * rows).unwrap();
            for t in 0..n {
                nv.linear_dense(bw.into(), dt, rows, cols, bx.at_f32(t * cols), by.into(), 1).unwrap();
                let y1 = nv.download_f32(by.into(), rows).unwrap();
                assert_eq!(bits(&y[t * rows..(t + 1) * rows]), bits(&y1), "{rows}x{cols} {dt:?} n {n} token {t}");
            }
        }
        for b in [bw, bx, by] {
            nv.free(b).unwrap();
        }
    }
}

fn q6_linear(be: &mut dyn Backend, data: &[u8], rows: usize, cols: usize, x: &[f32], n_tok: usize, segs: &[usize], add: Option<&[f32]>) -> Vec<f32> {
    let w = be.load_q6k(data, rows, cols).unwrap();
    let bx = be.alloc_f32(x).unwrap();
    let bys: Vec<_> = segs.iter().map(|r| be.alloc(n_tok * r * 4).unwrap()).collect();
    let outs: Vec<_> = segs.iter().zip(&bys).map(|(r, b)| (*r, (*b).into())).collect();
    let addv = add.map(|a| {
        be.upload_f32(bys[0].into(), a).unwrap();
        bys[0].into()
    });
    be.linear_q6k(&w, bx.into(), &outs, n_tok, addv).unwrap();
    let mut y = Vec::new();
    for (r, b) in segs.iter().zip(&bys) {
        y.extend(be.download_f32((*b).into(), n_tok * r).unwrap());
    }
    be.free(w.buf).unwrap();
    be.free(bx).unwrap();
    for b in bys {
        be.free(b).unwrap();
    }
    y
}

/// Every weight is an exact f32, so the only difference between the kernel
/// and the oracle (which sums in f64) is f32 summation rounding over `cols`
/// FMA terms: bounded by ~cols * 2^-24 * rms; 2e-5 relative to rms(y) is
/// ~10x what is observed for the widest matrix.
#[test]
fn q6_linear_matches_cpu() {
    let Some((mut cpu, mut nv)) = backends() else { return };
    let mut rng = Rng(14);
    for (i, (rows, cols, n_tok)) in [(32usize, 256usize, 1usize), (1, 256, 1), (33, 512, 2), (300, 768, 3), (1000, 1024, 8), (257, 512, 11), (5120, 5120, 2), (700, 17408, 1), (2048, 5120, 17)].into_iter().enumerate() {
        let data = q6::random_matrix(&mut rng, rows, cols);
        let x = rng.normals(n_tok * cols, 1.5);
        let c = q6_linear(&mut cpu, &data, rows, cols, &x, n_tok, &[rows], None);
        let g = q6_linear(&mut nv, &data, rows, cols, &x, n_tok, &[rows], None);
        assert_close(&format!("q6 {rows}x{cols} n_tok {n_tok}"), &g, &c, 2e-5, 2e-5 * rms(&c));
        if i % 2 == 1 {
            let res = rng.normals(n_tok * rows, 1.0);
            let c = q6_linear(&mut cpu, &data, rows, cols, &x, n_tok, &[rows], Some(&res));
            let g = q6_linear(&mut nv, &data, rows, cols, &x, n_tok, &[rows], Some(&res));
            assert_close(&format!("q6 {rows}x{cols} n_tok {n_tok} +res"), &g, &c, 2e-5, 2e-5 * rms(&c));
        }
        if rows >= 33 {
            let segs = [rows / 2, rows - rows / 2 - 5, 5];
            let c = q6_linear(&mut cpu, &data, rows, cols, &x, n_tok, &segs, None);
            let g = q6_linear(&mut nv, &data, rows, cols, &x, n_tok, &segs, None);
            assert_close(&format!("q6 {rows}x{cols} n_tok {n_tok} split"), &g, &c, 2e-5, 2e-5 * rms(&c));
        }
    }
    // every k-chunking gives the same answer up to rounding
    let (rows, cols) = (640usize, 2560usize);
    let data = q6::random_matrix(&mut rng, rows, cols);
    let x = rng.normals(2 * cols, 1.0);
    let c = q6_linear(&mut cpu, &data, rows, cols, &x, 2, &[rows], None);
    for kc in [1u32, 3, 10] {
        nv.set_q6_kc(kc);
        let g = q6_linear(&mut nv, &data, rows, cols, &x, 2, &[rows], None);
        assert_close(&format!("q6 kc {kc}"), &g, &c, 2e-5, 2e-5 * rms(&c));
    }
}

#[test]
fn argmax_picks_the_first_maximum() {
    let Some((_, mut nv)) = backends() else { return };
    let mut cpu = CpuBackend::new();
    let mut rng = Rng(15);
    for n in [1usize, 7, 255, 256, 8191, 8193, 248320, 300001] {
        let mut v = rng.normals(n, 3.0);
        for round in 0..3 {
            if round == 1 && n > 4 {
                // a tie between two far-apart positions: the lower index wins
                let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) + 1.0;
                v[n / 3] = m;
                v[n - 1] = m;
            }
            if round == 2 {
                v[0] = 1e9;
            }
            let run = |be: &mut dyn Backend| {
                let b = be.alloc_f32(&v).unwrap();
                let i = be.argmax(b.into(), n).unwrap();
                be.free(b).unwrap();
                i
            };
            let (a, b) = (run(&mut cpu), run(&mut nv as &mut NvBackend));
            assert_eq!(a, b, "n {n} round {round}");
        }
    }
}
