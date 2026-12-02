//! Benchmark of the NVIDIA backend on the model's real shapes.
//!
//! ```text
//! cargo run --release -p bonsai-gpu --example bench                      # full report
//! cargo run --release -p bonsai-gpu --example bench -- --json out.json   # + machine-readable timings
//! cargo run --release -p bonsai-gpu --example bench -- --baseline base.json [--tolerance 0.25]
//!                                   # exit status 2 if any kernel is slower than baseline*(1+tol) + 1 us
//! cargo run --release -p bonsai-gpu --example bench -- sweep [row]       # mat-vec geometry sweep
//! cargo run --release -p bonsai-gpu --example bench -- sweep2 [full]     # two-column mat-vec vs one column
//! cargo run --release -p bonsai-gpu --example bench -- ceiling           # raw DRAM read ceiling
//! cargo run --release -p bonsai-gpu --example bench -- attn              # attention kernels vs cache depth
//! cargo run --release -p bonsai-gpu --example bench -- --only kq4_matvec # only entries whose name contains the text
//! cargo run --release -p bonsai-gpu --example bench -- kqsweep [SUBSTR]  # K-quant mat-vec geometry sweep
//! cargo run --release -p bonsai-gpu --example bench -- kqcross [SUBSTR]  # K-quant exact vs tensor-core path by batch size
//! cargo run --release -p bonsai-gpu --example bench -- kqi8 [SUBSTR] [N_TOK..]  # integer batch kernel by CTA geometry
//! cargo run --release -p bonsai-gpu --example bench -- kqi8cross [SUBSTR]  # rounded products by batch size: exact, f16, integer
//! ```
//!
//! `--only SUBSTR` (repeatable; an entry runs if it matches any) skips every
//! section and entry that cannot match, so one kernel's entries take seconds:
//! the tuning loop (`kloop.py --bench '... --only X --json {json}'`).
//!
//! The report has three parts: every PTQ1_0 matrix shape in both regimes
//! (µs per mat-vec at n_tok = 1, ms per 256-token batch), every other kernel
//! at its real sizes, and one full gated-delta-net layer and one full
//! attention layer run as the op sequence of `bonsai_model::GpuModel`
//! (fused ops; random weights, real shapes), from which a 64-layer token is
//! extrapolated.

use std::time::Instant;

use bonsai_gpu::host::{self, Rng};
use bonsai_gpu::nv::linear::MatvecTune;
use bonsai_gpu::nv::{NvBackend, NvOptions, PtqLayout};
use bonsai_gpu::{kq, ptq, AttnArgs, Backend, Buf, DType, GdnArgs, NormKind, PtqMat};

const N_EMBD: usize = 5120;
const N_FF: usize = 17408;
const N_GDN: usize = 48;
const N_ATTN: usize = 16;
const NB: usize = 256;

/// (name, rows, cols)
const SHAPES: &[(&str, usize, usize)] = &[
    ("ffn_up+gate 5120->34816", 2 * N_FF, N_EMBD),
    ("ffn_down 17408->5120", N_EMBD, N_FF),
    ("gdn qkv+gate 5120->16384", 16384, N_EMBD),
    ("ssm_out/attn_out 6144->5120", N_EMBD, 6144),
    ("attn q+k+v 5120->14336", 14336, N_EMBD),
    ("ffn_up 5120->17408", N_FF, N_EMBD),
    ("attn_k 5120->1024", 1024, N_EMBD),
    ("lm_head 5120->248320", 248320, N_EMBD),
];

struct Rec {
    name: String,
    n_tok: usize,
    us: f64,
}

struct Report {
    recs: Vec<Rec>,
    quick: bool,
    /// `--only` filters: an entry is measured if its name contains any of them
    only: Vec<String>,
}

impl Report {
    /// Time `f` (which queues ops, no sync): warm the card up, then best of 5
    /// batches of `reps` back-to-back calls with one sync each. Seconds/call.
    fn time(&self, nv: &mut NvBackend, reps: usize, mut f: impl FnMut(&mut NvBackend)) -> f64 {
        let reps = if self.quick { reps.div_ceil(4) } else { reps };
        let warm = Instant::now();
        while warm.elapsed().as_secs_f64() < if self.quick { 0.05 } else { 0.2 } {
            for _ in 0..4 {
                f(nv);
            }
            nv.sync().unwrap();
        }
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            for _ in 0..reps {
                f(nv);
            }
            nv.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64() / reps as f64);
        }
        best
    }
    /// Whether an entry of this name is wanted (`--only`).
    fn wants(&self, name: &str) -> bool {
        self.only.is_empty() || self.only.iter().any(|o| name.contains(o.as_str()))
    }
    /// Whether a section whose entry names all contain one of `tags` can
    /// hold a wanted entry.
    fn section(&self, tags: &[&str]) -> bool {
        self.only.is_empty() || self.only.iter().any(|o| tags.iter().any(|t| t.contains(o.as_str()) || o.contains(t)))
    }
    fn add(&mut self, name: &str, n_tok: usize, secs: f64) -> f64 {
        self.recs.push(Rec { name: name.to_string(), n_tok, us: secs * 1e6 });
        secs
    }
}

fn rand_mat(nv: &mut NvBackend, rows: usize, cols: usize) -> (PtqMat, usize) {
    let mut rng = Rng(rows as u64 * 31 + cols as u64);
    let data = ptq::random_matrix_fast(&mut rng, rows, cols);
    (nv.load_ptq1_0(&data, rows, cols).unwrap(), data.len())
}

fn rand_buf(nv: &mut NvBackend, rng: &mut Rng, n: usize, scale: f32) -> Buf {
    let v = rng.normals(n, scale);
    nv.alloc_f32(&v).unwrap()
}

fn signs(nv: &mut NvBackend, rng: &mut Rng, n: usize) -> Buf {
    let v: Vec<f32> = (0..n).map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    nv.alloc_f32(&v).unwrap()
}

// ------------------------------------------------------------ linears

fn bench_linears(nv: &mut NvBackend, rep: &mut Report) {
    println!("{:<30} {:>8} {:>10} {:>7} {:>11} {:>10} {:>8}", "PTQ1_0 matrix", "MB", "us/matvec", "GB/s", "plan TxJxK", "ms/256tok", "TMAC/s");
    for &(name, rows, cols) in SHAPES {
        if !rep.wants(&format!("ptq_matvec/{}", name)) && !rep.wants(&format!("ptq_mma/{}", name)) {
            continue;
        }
        let head = rows > 100000;
        let nb = if head { 1 } else { NB };
        let (w, bytes) = rand_mat(nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(nv, &mut rng, nb * cols, 1.0);
        let y = nv.alloc(nb * rows * 4).unwrap();
        let s = rep.time(nv, if head { 20 } else { 200 }, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        rep.add(&format!("ptq_matvec/{}", name), 1, s);
        let plan = nv.plan_matvec(rows, cols / 128);
        let (bs, tmac) = if nb > 1 {
            let bs = rep.time(nv, 3, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), nb).unwrap());
            rep.add(&format!("ptq_mma/{}", name), nb, bs);
            (format!("{:.2}", bs * 1e3), format!("{:.1}", (rows * cols * nb) as f64 / bs / 1e12))
        } else {
            ("-".into(), "-".into())
        };
        println!(
            "{:<30} {:>8.1} {:>10.1} {:>7.0} {:>11} {:>10} {:>8}",
            name,
            bytes as f64 / 1e6,
            s * 1e6,
            bytes as f64 / s / 1e9,
            format!("{}x{}x{}", plan.threads, plan.nj, plan.kc),
            bs,
            tmac
        );
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

// --------------------------------------------------------- one layer

/// Buffers and weights of one synthetic layer of each kind (random data,
/// real shapes), plus the op sequences of the qwen35 forward.
struct Layer {
    n_tok: usize,
    n_past: usize,
    // weights
    w_qkvz: PtqMat,
    w_ssm_out: PtqMat,
    w_upgate: PtqMat,
    w_down: PtqMat,
    w_attn_qkv: PtqMat,
    w_attn_out: PtqMat,
    w_head: Option<PtqMat>,
    alpha: Buf,
    beta: Buf,
    norm_w: Buf,
    hnorm_w: Buf,
    snorm_w: Buf,
    s5: Buf,
    s6: Buf,
    s17: Buf,
    conv_k: Buf,
    conv_state: Buf,
    dt: Buf,
    a: Buf,
    state: Buf,
    cs: Buf,
    kc: Buf,
    vc: Buf,
    // activations
    h: Buf,
    t1: Buf,
    xh: Buf,
    qkv: Buf,
    z: Buf,
    al: Buf,
    be: Buf,
    cv: Buf,
    go: Buf,
    rg: Buf,
    up: Buf,
    gate: Buf,
    qf: Buf,
    k: Buf,
    v: Buf,
    qn: Buf,
    kn: Buf,
    ao: Buf,
    logits: Buf,
}

impl Layer {
    fn new(nv: &mut NvBackend, n_tok: usize, n_past: usize, with_head: bool) -> Layer {
        let mut rng = Rng(99);
        let n_kv = n_past + n_tok;
        let dense: Vec<u8> = (0..48 * N_EMBD).flat_map(|_| host::f32_to_bf16(rng.normal() * 0.02).to_le_bytes()).collect();
        // alpha rows directly followed by beta rows (as the model loads them)
        let alpha = nv.alloc(2 * dense.len()).unwrap();
        nv.upload(alpha.into(), &dense).unwrap();
        nv.upload(alpha.at(dense.len()), &dense).unwrap();
        let beta = nv.alloc(dense.len()).unwrap();
        nv.upload(beta.into(), &dense).unwrap();
        let pos = host::text_positions(n_past as i32, n_tok);
        let cs_v = host::mrope_table(&pos, n_tok, [11, 11, 10, 0], 64, 1.0e7);
        let a_v: Vec<f32> = (0..48).map(|_| -0.1 - 0.2 * rng.uniform()).collect();
        let l = Layer {
            n_tok,
            n_past,
            w_qkvz: rand_mat(nv, 16384, N_EMBD).0,
            w_ssm_out: rand_mat(nv, N_EMBD, 6144).0,
            w_upgate: rand_mat(nv, 2 * N_FF, N_EMBD).0,
            w_down: rand_mat(nv, N_EMBD, N_FF).0,
            w_attn_qkv: rand_mat(nv, 14336, N_EMBD).0,
            w_attn_out: rand_mat(nv, N_EMBD, 6144).0,
            w_head: if with_head { Some(rand_mat(nv, 248320, N_EMBD).0) } else { None },
            alpha,
            beta,
            norm_w: rand_buf(nv, &mut rng, N_EMBD, 1.0),
            hnorm_w: rand_buf(nv, &mut rng, 256, 1.0),
            snorm_w: rand_buf(nv, &mut rng, 128, 1.0),
            s5: signs(nv, &mut rng, N_EMBD),
            s6: signs(nv, &mut rng, 6144),
            s17: signs(nv, &mut rng, N_FF),
            conv_k: rand_buf(nv, &mut rng, 10240 * 4, 0.5),
            conv_state: rand_buf(nv, &mut rng, 10240 * 3, 1.0),
            dt: rand_buf(nv, &mut rng, 48, 1.0),
            a: nv.alloc_f32(&a_v).unwrap(),
            state: rand_buf(nv, &mut rng, 48 * 128 * 128, 0.1),
            cs: nv.alloc_f32(&cs_v).unwrap(),
            kc: nv.alloc(n_kv * 1024 * 2).unwrap(),
            vc: nv.alloc(n_kv * 1024 * 2).unwrap(),
            h: rand_buf(nv, &mut rng, n_tok * N_EMBD, 1.0),
            t1: nv.alloc(n_tok * N_EMBD * 4).unwrap(),
            xh: nv.alloc(n_tok * N_EMBD * 4).unwrap(),
            qkv: nv.alloc(n_tok * 10240 * 4).unwrap(),
            z: nv.alloc(n_tok * 6144 * 4).unwrap(),
            al: nv.alloc(n_tok * 96 * 4).unwrap(),
            be: nv.alloc(n_tok * 48 * 4).unwrap(),
            cv: nv.alloc(n_tok * 10240 * 4).unwrap(),
            go: nv.alloc(n_tok * 6144 * 4).unwrap(),
            rg: nv.alloc(n_tok * 6144 * 4).unwrap(),
            up: nv.alloc(n_tok * N_FF * 4).unwrap(),
            gate: nv.alloc(n_tok * N_FF * 4).unwrap(),
            qf: nv.alloc(n_tok * 12288 * 4).unwrap(),
            k: nv.alloc(n_tok * 1024 * 4).unwrap(),
            v: nv.alloc(n_tok * 1024 * 4).unwrap(),
            qn: nv.alloc(n_tok * 6144 * 4).unwrap(),
            kn: nv.alloc(n_tok * 1024 * 4).unwrap(),
            ao: nv.alloc(n_tok * 6144 * 4).unwrap(),
            logits: nv.alloc(if with_head { 248320 * 4 } else { 4 }).unwrap(),
        };
        // a plausible past in the KV cache
        if n_past > 0 {
            let kv = rand_buf(nv, &mut rng, n_past * 1024, 1.0);
            nv.store_f16(kv.into(), l.kc.into(), n_past * 1024).unwrap();
            nv.store_f16(kv.into(), l.vc.into(), n_past * 1024).unwrap();
            nv.free(kv).unwrap();
        }
        l
    }

    fn free(self, nv: &mut NvBackend) {
        for b in [
            self.w_qkvz.buf, self.w_ssm_out.buf, self.w_upgate.buf, self.w_down.buf, self.w_attn_qkv.buf, self.w_attn_out.buf, self.alpha, self.beta,
            self.norm_w, self.hnorm_w, self.snorm_w, self.s5, self.s6, self.s17, self.conv_k, self.conv_state, self.dt, self.a, self.state, self.cs,
            self.kc, self.vc, self.h, self.t1, self.xh, self.qkv, self.z, self.al, self.be, self.cv, self.go, self.rg, self.up, self.gate, self.qf,
            self.k, self.v, self.qn, self.kn, self.ao, self.logits,
        ] {
            nv.free(b).unwrap();
        }
        if let Some(w) = self.w_head {
            nv.free(w.buf).unwrap();
        }
    }

    /// norm + Hadamard fold of the residual stream into `xh` (fused); the
    /// plain normed activation also goes to `t1` when a consumer needs it
    fn pre(&self, nv: &mut NvBackend, need_normed: bool) {
        let n = self.n_tok;
        nv.norm_hadamard(self.h.into(), need_normed.then_some(self.t1.into()), self.xh.into(), n, N_EMBD, Some(self.norm_w.into()), 1e-6, 1024, Some(self.s5.into())).unwrap();
    }

    /// post-attention norm + SwiGLU FFN + residual
    fn ffn(&self, nv: &mut NvBackend) {
        let n = self.n_tok;
        self.pre(nv, false);
        nv.linear_ptq1_0_split(&self.w_upgate, self.xh.into(), &[(N_FF, self.up.into()), (N_FF, self.gate.into())], n).unwrap();
        nv.gated_fold(self.up.into(), Some(self.gate.into()), self.up.into(), n, N_FF, 1024, Some(self.s17.into()), None, None).unwrap();
        nv.linear_ptq1_0_add(&self.w_down, self.up.into(), self.h.into(), self.h.into(), n).unwrap();
    }

    /// One gated-delta-net layer (mixer + FFN).
    fn gdn_layer(&self, nv: &mut NvBackend) {
        let n = self.n_tok;
        self.pre(nv, true);
        nv.linear_ptq1_0_split(&self.w_qkvz, self.xh.into(), &[(10240, self.qkv.into()), (6144, self.z.into())], n).unwrap();
        // decode: alpha and beta rows are adjacent, one launch computes both
        let be = if n == 1 {
            nv.linear_dense(self.alpha.into(), DType::BF16, 96, N_EMBD, self.t1.into(), self.al.into(), 1).unwrap();
            self.al.at_f32(48)
        } else {
            nv.linear_dense(self.alpha.into(), DType::BF16, 48, N_EMBD, self.t1.into(), self.al.into(), n).unwrap();
            nv.linear_dense(self.beta.into(), DType::BF16, 48, N_EMBD, self.t1.into(), self.be.into(), n).unwrap();
            self.be.into()
        };
        nv.conv_silu(self.qkv.into(), self.conv_state.into(), self.conv_k.into(), self.cv.into(), n, 10240, 4).unwrap();
        nv.gdn_delta(&GdnArgs {
            qkv: self.cv.into(),
            alpha: self.al.into(),
            beta: be,
            dt_bias: self.dt.into(),
            a: self.a.into(),
            state: self.state.into(),
            out: self.go.into(),
            n_tok: n,
            hk: 16,
            hv: 48,
            s: 128,
            eps: 1e-6,
        })
        .unwrap();
        // gated head norm, regroup and fold in one launch
        nv.gated_fold(self.go.into(), Some(self.z.into()), self.rg.into(), n, 6144, 1024, Some(self.s6.into()), Some((self.snorm_w.into(), 128, 1e-6)), Some((128, 16, 3))).unwrap();
        nv.linear_ptq1_0_add(&self.w_ssm_out, self.rg.into(), self.h.into(), self.h.into(), n).unwrap();
        self.ffn(nv);
    }

    /// One full-attention layer (mixer + FFN) appending at `n_past`.
    fn attn_layer(&self, nv: &mut NvBackend) {
        let n = self.n_tok;
        self.pre(nv, false);
        nv.linear_ptq1_0_split(&self.w_attn_qkv, self.xh.into(), &[(12288, self.qf.into()), (1024, self.k.into()), (1024, self.v.into())], n).unwrap();
        nv.norm(NormKind::Rms, self.qf.into(), 512, self.qn.into(), n * 24, 256, Some(self.hnorm_w.into()), 1e-6).unwrap();
        nv.norm(NormKind::Rms, self.k.into(), 256, self.kn.into(), n * 4, 256, Some(self.hnorm_w.into()), 1e-6).unwrap();
        nv.rope(self.qn.into(), self.cs.into(), n, 24, 256, 64).unwrap();
        nv.rope(self.kn.into(), self.cs.into(), n, 4, 256, 64).unwrap();
        nv.store_f16(self.kn.into(), self.kc.at(self.n_past * 2048), n * 1024).unwrap();
        nv.store_f16(self.v.into(), self.vc.at(self.n_past * 2048), n * 1024).unwrap();
        nv.attention(&AttnArgs {
            q: self.qn.into(),
            k_cache: self.kc.into(),
            v_cache: self.vc.into(),
            out: self.ao.into(),
            n_tok: n,
            n_kv: self.n_past + n,
            n_head: 24,
            n_head_kv: 4,
            hd: 256,
            scale: 1.0 / 16.0,
        })
        .unwrap();
        nv.sigmoid_mul(self.qf.at_f32(256), 512, self.ao.into(), self.ao.into(), n * 24, 256).unwrap();
        nv.hadamard(self.ao.into(), self.ao.into(), n, 6144, 1024, Some(self.s6.into()), false).unwrap();
        nv.linear_ptq1_0_add(&self.w_attn_out, self.ao.into(), self.h.into(), self.h.into(), n).unwrap();
        self.ffn(nv);
    }

    /// Final norm + fold + LM head on the last token.
    fn head(&self, nv: &mut NvBackend) {
        let last = self.h.at_f32((self.n_tok - 1) * N_EMBD);
        nv.norm_hadamard(last, None, self.xh.into(), 1, N_EMBD, Some(self.norm_w.into()), 1e-6, 1024, Some(self.s5.into())).unwrap();
        nv.linear_ptq1_0(self.w_head.as_ref().unwrap(), self.xh.into(), self.logits.into(), 1).unwrap();
    }

    /// The individual non-linear kernels at this layer's sizes.
    fn kernels(&self, nv: &mut NvBackend, rep: &mut Report) {
        let n = self.n_tok;
        let t = |rep: &mut Report, nv: &mut NvBackend, name: &str, reps: usize, f: &mut dyn FnMut(&mut NvBackend)| {
            let s = rep.time(nv, reps, |nv| f(nv));
            rep.add(name, n, s);
            println!("  {:<44} {:>10.1} us", name, s * 1e6);
        };
        let r = if n == 1 { 300 } else { 10 };
        t(rep, nv, "group_norm/5120", r, &mut |nv| nv.norm(NormKind::Rms, self.h.into(), N_EMBD, self.t1.into(), n, N_EMBD, Some(self.norm_w.into()), 1e-6).unwrap());
        t(rep, nv, "group_norm/q heads 24x256", r, &mut |nv| nv.norm(NormKind::Rms, self.qf.into(), 512, self.qn.into(), n * 24, 256, Some(self.hnorm_w.into()), 1e-6).unwrap());
        t(rep, nv, "group_norm/gdn heads 48x128", r, &mut |nv| nv.norm(NormKind::Rms, self.go.into(), 128, self.rg.into(), n * 48, 128, Some(self.snorm_w.into()), 1e-6).unwrap());
        t(rep, nv, "hadamard/5120", r, &mut |nv| nv.hadamard(self.t1.into(), self.xh.into(), n, N_EMBD, 1024, Some(self.s5.into()), false).unwrap());
        t(rep, nv, "hadamard/17408", r, &mut |nv| nv.hadamard(self.up.into(), self.gate.into(), n, N_FF, 1024, Some(self.s17.into()), false).unwrap());
        t(rep, nv, "norm_hadamard/5120", r, &mut |nv| nv.norm_hadamard(self.h.into(), Some(self.t1.into()), self.xh.into(), n, N_EMBD, Some(self.norm_w.into()), 1e-6, 1024, Some(self.s5.into())).unwrap());
        t(rep, nv, "gated_fold/ffn 17408", r, &mut |nv| nv.gated_fold(self.gate.into(), Some(self.gate.into()), self.up.into(), n, N_FF, 1024, Some(self.s17.into()), None, None).unwrap());
        t(rep, nv, "gated_fold/gdn 6144 norm+regroup", r, &mut |nv| {
            nv.gated_fold(self.go.into(), Some(self.z.into()), self.rg.into(), n, 6144, 1024, Some(self.s6.into()), Some((self.snorm_w.into(), 128, 1e-6)), Some((128, 16, 3))).unwrap()
        });
        t(rep, nv, "silu_mul/17408", r, &mut |nv| nv.silu_mul(self.gate.into(), self.up.into(), self.up.into(), n * N_FF).unwrap());
        t(rep, nv, "sigmoid_mul/6144", r, &mut |nv| nv.sigmoid_mul(self.qf.at_f32(256), 512, self.ao.into(), self.ao.into(), n * 24, 256).unwrap());
        t(rep, nv, "add_f32/5120", r, &mut |nv| nv.add(self.h.into(), self.t1.into(), self.xh.into(), n * N_EMBD).unwrap());
        t(rep, nv, "rope/24 heads", r, &mut |nv| nv.rope(self.qn.into(), self.cs.into(), n, 24, 256, 64).unwrap());
        t(rep, nv, "store_f16/k+v rows", r, &mut |nv| nv.store_f16(self.kn.into(), self.kc.at(self.n_past * 2048), n * 1024).unwrap());
        t(rep, nv, "regroup_heads/6144", r, &mut |nv| nv.regroup_heads(self.go.into(), self.rg.into(), n, 128, 16, 3).unwrap());
        t(rep, nv, "linear_dense/bf16 48x5120", r, &mut |nv| nv.linear_dense(self.alpha.into(), DType::BF16, 48, N_EMBD, self.t1.into(), self.al.into(), n).unwrap());
        t(rep, nv, "conv_silu/10240x4", r, &mut |nv| nv.conv_silu(self.qkv.into(), self.conv_state.into(), self.conv_k.into(), self.cv.into(), n, 10240, 4).unwrap());
        t(rep, nv, "gdn_delta/48 heads", r, &mut |nv| {
            nv.gdn_delta(&GdnArgs { qkv: self.cv.into(), alpha: self.al.into(), beta: self.be.into(), dt_bias: self.dt.into(), a: self.a.into(), state: self.state.into(), out: self.go.into(), n_tok: n, hk: 16, hv: 48, s: 128, eps: 1e-6 })
                .unwrap()
        });
        let name = format!("attention/n_kv={}", self.n_past + n);
        t(rep, nv, &name, r, &mut |nv| {
            nv.attention(&AttnArgs { q: self.qn.into(), k_cache: self.kc.into(), v_cache: self.vc.into(), out: self.ao.into(), n_tok: n, n_kv: self.n_past + n, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 })
                .unwrap()
        });
        let ids: Vec<u32> = (0..n as u32).collect();
        // the embedding table is row-major PTQ1_0; reuse the first rows of a matrix-sized buffer
        let table = nv.alloc(n.max(64) * 1120).unwrap();
        t(rep, nv, "embed_ptq1_0/5120", r.min(50), &mut |nv| nv.embed_ptq1_0(table.into(), N_EMBD, &ids, self.t1.into()).unwrap());
        nv.free(table).unwrap();
    }
}

fn bench_layers(nv: &mut NvBackend, rep: &mut Report) -> (f64, f64) {
    // ---- decode: one token, 1024 tokens of past in the KV cache
    println!("\nother kernels, decode (n_tok = 1, n_past = 1023):");
    let l = Layer::new(nv, 1, 1023, true);
    l.kernels(nv, rep);
    let launches0 = nv.launch_count();
    l.gdn_layer(nv);
    let gdn_launches = nv.launch_count() - launches0;
    let g = rep.time(nv, 100, |nv| l.gdn_layer(nv));
    rep.add("layer/gdn", 1, g);
    let a = rep.time(nv, 100, |nv| l.attn_layer(nv));
    rep.add("layer/attention n_kv=1024", 1, a);
    let h = rep.time(nv, 20, |nv| l.head(nv));
    rep.add("layer/final norm + lm_head", 1, h);
    l.free(nv);
    let tok = N_GDN as f64 * g + N_ATTN as f64 * a + h;
    println!("\nfull op sequences, decode (n_tok = 1):");
    println!("  gated-delta-net layer   {:>8.1} us  ({} kernel launches)", g * 1e6, gdn_launches);
    println!("  attention layer         {:>8.1} us  (KV cache holds 1024 positions)", a * 1e6);
    println!("  final norm + LM head    {:>8.1} us", h * 1e6);
    println!("  => 48 GDN + 16 attention layers + head = {:.2} ms/token = {:.1} tok/s", tok * 1e3, 1.0 / tok);

    // ---- prefill: 256 tokens from an empty cache
    println!("\nother kernels, prefill (n_tok = {}):", NB);
    let l = Layer::new(nv, NB, 0, false);
    l.kernels(nv, rep);
    let g = rep.time(nv, 3, |nv| l.gdn_layer(nv));
    rep.add("layer/gdn", NB, g);
    let a = rep.time(nv, 3, |nv| l.attn_layer(nv));
    rep.add("layer/attention n_kv=256", NB, a);
    l.free(nv);
    let batch = N_GDN as f64 * g + N_ATTN as f64 * a;
    println!("\nfull op sequences, prefill (n_tok = {}):", NB);
    println!("  gated-delta-net layer   {:>8.2} ms", g * 1e3);
    println!("  attention layer         {:>8.2} ms", a * 1e3);
    println!("  => 64 layers = {:.1} ms per {}-token batch = {:.0} tok/s", batch * 1e3, NB, NB as f64 / batch);
    (tok, NB as f64 / batch)
}

// ------------------------------------------- draft-and-verify decode

/// The kernels of the draft-and-verify decode pass and of the MTP draft
/// head, at the model's shapes.
fn bench_draft(nv: &mut NvBackend, rep: &mut Report) {
    use bonsai_gpu::{q6, GdnSpecArgs};
    println!("\ndraft-and-verify decode kernels:");
    let mut rng = Rng(91);
    let t = |rep: &mut Report, nv: &mut NvBackend, name: &str, n: usize, reps: usize, f: &mut dyn FnMut(&mut NvBackend)| {
        let s = rep.time(nv, reps, |nv| f(nv));
        rep.add(name, n, s);
        println!("  {:<48} n_tok={:<4} {:>10.1} us", name, n, s * 1e6);
    };
    // two activation columns per pass over the ternary weights
    for &(name, rows, cols) in &[
        ("ffn_up+gate 5120->34816", 34816usize, 5120usize),
        ("ffn_down 17408->5120", 5120, 17408),
        ("gdn qkv+gate 5120->16384", 16384, 5120),
        ("ssm_out/attn_out 6144->5120", 5120, 6144),
        ("attn q+k+v 5120->14336", 14336, 5120),
        ("lm_head 5120->248320", 248320, 5120),
    ] {
        let (w, _) = rand_mat(nv, rows, cols);
        let x = rand_buf(nv, &mut rng, 2 * cols, 1.0);
        let y = nv.alloc(2 * rows * 4).unwrap();
        t(rep, nv, &format!("ptq_matvec2/{}", name), 2, if rows > 100000 { 20 } else { 200 }, &mut |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    // the draft head's 6-bit matrices
    for &(name, rows, cols, n_tok, reps) in &[
        ("q6_matvec/ffn gate+up 5120->34816", 34816usize, 5120usize, 1usize, 100usize),
        ("q6_matvec/ffn_down 17408->5120", 5120, 17408, 1, 100),
        ("q6_matvec/eh_proj half 5120->5120", 5120, 5120, 2, 100),
        ("q6_matvec/eh_proj half 5120->5120", 5120, 5120, NB, 3),
    ] {
        let data = q6::random_matrix(&mut rng, rows, cols);
        let w = nv.load_q6k(&data, rows, cols).unwrap();
        let x = rand_buf(nv, &mut rng, n_tok * cols, 1.0);
        let y = nv.alloc(n_tok * rows * 4).unwrap();
        t(rep, nv, name, n_tok, reps, &mut |nv| nv.linear_q6k(&w, x.into(), &[(rows, y.into())], n_tok, None).unwrap());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    // attention of the decode pass over a deep cache
    let max_kv = 8192usize;
    let kv = rand_buf(nv, &mut rng, max_kv * 1024, 1.0);
    let kc = nv.alloc(max_kv * 2048).unwrap();
    let vc = nv.alloc(max_kv * 2048).unwrap();
    nv.store_f16(kv.into(), kc.into(), max_kv * 1024).unwrap();
    nv.store_f16(kv.into(), vc.into(), max_kv * 1024).unwrap();
    let q = rand_buf(nv, &mut rng, 2 * 6144, 1.0);
    let out = nv.alloc(2 * 6144 * 4).unwrap();
    for (n_tok, n_kv) in [(2usize, 1024usize), (2, 8192), (1, 8192)] {
        let a = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 };
        t(rep, nv, &format!("attention_pair/n_kv={}", n_kv), n_tok, 100, &mut |nv| nv.attention_pair(&a).unwrap());
    }
    for b in [kv, kc, vc, q, out] {
        nv.free(b).unwrap();
    }
    // recurrent ops: replayed draft + token + speculative token
    let (hk, hv, sd, conv) = (16usize, 48usize, 128usize, 10240usize);
    let qkv = rand_buf(nv, &mut rng, 3 * conv, 1.0);
    let gates = rand_buf(nv, &mut rng, 3 * 2 * hv, 1.0);
    let dt = rand_buf(nv, &mut rng, hv, 0.5);
    let a_neg: Vec<f32> = rng.normals(hv, 0.3).iter().map(|v| -v.abs() - 0.05).collect();
    let a = nv.alloc_f32(&a_neg).unwrap();
    let state = rand_buf(nv, &mut rng, hv * sd * sd, 0.01);
    let go = nv.alloc(3 * hv * sd * 4).unwrap();
    let cstate = rand_buf(nv, &mut rng, conv * 3, 1.0);
    let ck = rand_buf(nv, &mut rng, conv * 4, 0.5);
    let cv = nv.alloc(3 * conv * 4).unwrap();
    t(rep, nv, "conv_silu_spec/10240x4 pre+2", 3, 300, &mut |nv| nv.conv_silu_spec(Some(qkv.into()), qkv.at_f32(conv), cstate.into(), ck.into(), cv.into(), 2, conv, 4, 2).unwrap());
    t(rep, nv, "gdn_delta_spec/48 heads pre+2", 3, 300, &mut |nv| {
        nv.gdn_delta_spec(&GdnSpecArgs {
            gdn: GdnArgs { qkv: qkv.into(), alpha: gates.at_f32(2 * hv), beta: gates.at_f32(3 * hv), dt_bias: dt.into(), a: a.into(), state: state.into(), out: go.into(), n_tok: 3, hk, hv, s: sd, eps: 1e-6 },
            gate_stride: 2 * hv,
            pre: Some((gates.into(), gates.at_f32(hv))),
            spec: true,
        })
        .unwrap()
    });
    for b in [qkv, gates, dt, a, state, go, cstate, ck, cv] {
        nv.free(b).unwrap();
    }
    // logits: the k best instead of the whole row
    let logits: Vec<f32> = rng.normals(248320, 2.5);
    let lb = nv.alloc_f32(&logits).unwrap();
    t(rep, nv, "top_candidates/248320 k=20", 1, 100, &mut |nv| {
        nv.top_candidates(lb.into(), 248320, 20).unwrap();
    });
    t(rep, nv, "argmax/248320", 1, 100, &mut |nv| {
        nv.argmax(lb.into(), 248320).unwrap();
    });
    nv.free(lb).unwrap();
}

// ------------------------------------------------ Gemma 4 12B (K-quant)

const LAYER_TAGS: &[&str] = &[
    "layer/", "group_norm/", "hadamard/", "norm_hadamard/", "gated_fold/", "silu_mul/", "sigmoid_mul/", "add_f32/", "rope/", "store_f16/", "regroup_heads/",
    "linear_dense/", "conv_silu/", "gdn_delta/", "attention/n_kv", "embed_ptq1_0/",
];
const DRAFT_TAGS: &[&str] = &["ptq_matvec2/", "q6_matvec/", "attention_pair/", "conv_silu_spec/", "gdn_delta_spec/", "top_candidates/", "argmax/"];

/// The card's measured sequential read rate (`bench -- ceiling`), GB/s.
const DRAM_GBS: f64 = 673.0;

/// (kind, format, rows, cols, matrices of this kind in the model)
const GEMMA_MATS: &[(&str, kq::KqFormat, usize, usize, usize)] = &[
    ("ffn_gate|up 3840->15360", kq::KqFormat::Q4K, 15360, 3840, 96),
    ("ffn_down 15360->3840", kq::KqFormat::Q4K, 3840, 15360, 24),
    ("attn_q 3840->4096", kq::KqFormat::Q4K, 4096, 3840, 24),
    ("attn_v 3840->2048", kq::KqFormat::Q4K, 2048, 3840, 20),
    ("attn_k 3840->2048", kq::KqFormat::Q5K, 2048, 3840, 40),
    ("attn_k 3840->512", kq::KqFormat::Q5K, 512, 3840, 8),
    ("attn_out 4096->3840", kq::KqFormat::Q5K, 3840, 4096, 40),
    ("attn_out 8192->3840", kq::KqFormat::Q5K, 3840, 8192, 8),
    ("ffn_down 15360->3840", kq::KqFormat::Q6K, 3840, 15360, 24),
    ("attn_q 3840->4096", kq::KqFormat::Q6K, 4096, 3840, 16),
    ("attn_q 3840->8192", kq::KqFormat::Q6K, 8192, 3840, 8),
    ("attn_v 3840->2048", kq::KqFormat::Q6K, 2048, 3840, 20),
    ("head 3840->262144", kq::KqFormat::Q6K, 262144, 3840, 1),
];

/// Every K-quant matrix kind of Gemma 4 12B Q4_K_M: the exact mat-vec at one
/// and two tokens, and a 256-token batch with the backend's default path
/// (`kqN_batch`) and with the exact path forced (`kqN_exact`).
fn bench_gemma(nv: &mut NvBackend, rep: &mut Report) {
    println!("\n{:<34} {:>7} {:>10} {:>6} {:>6} {:>9} {:>10} {:>10} {:>8}", "Gemma 4 K-quant matrix", "MB", "us/matvec", "GB/s", "%ceil", "plan TxK", "us/2 tok", "ms/256tok", "GMAC/s");
    let mut rng = Rng(123);
    let (mut tok_s, mut tok_bytes, mut batch_s, mut complete) = (0f64, 0f64, 0f64, true);
    // per format: [decode seconds, decode bytes, batch seconds, kinds measured (decode), kinds measured (batch)], weighted by the model's counts
    let mut per = [[0f64; 7]; 3];
    for &(kind, fmt, rows, cols, count) in GEMMA_MATS {
        let d = fmt.digit();
        let names = [format!("kq{}_matvec/{}", d, kind), format!("kq{}_batch/{}", d, kind), format!("kq{}_exact/{}", d, kind), format!("kq{}_i8/{}", d, kind)];
        if !names.iter().any(|n| rep.wants(n)) {
            complete = false;
            continue;
        }
        let head = rows > 100000;
        if head && !rep.wants(&names[0]) {
            // only the mat-vec is measured on the head: do not build 834 MB for nothing
            continue;
        }
        let nb = if head { 2 } else { NB };
        let data = kq::random_matrix(&mut rng, fmt, rows, cols);
        let w = nv.load_kquant(&data, fmt.ggml_type(), rows, cols).unwrap();
        let bytes = kq::device_bytes(fmt, rows, cols) as f64;
        drop(data);
        let x = rand_buf(nv, &mut rng, nb * cols, 1.0);
        let y = nv.alloc(nb * rows * 4).unwrap();
        let plan = nv.plan_kq(fmt, rows, cols / 256);
        let mut line = format!("{:<34} {:>7.1}", format!("{} {}", fmt.name(), kind), bytes / 1e6);
        if rep.wants(&names[0]) {
            let s = rep.time(nv, if head { 20 } else { 200 }, |nv| nv.linear_kquant(&w, x.into(), y.into(), 1).unwrap());
            rep.add(&names[0], 1, s);
            let s2 = rep.time(nv, if head { 20 } else { 200 }, |nv| nv.linear_kquant(&w, x.into(), y.into(), 2).unwrap());
            rep.add(&names[0], 2, s2);
            tok_s += s * count as f64;
            tok_bytes += bytes * count as f64;
            let pf = &mut per[d as usize - 4];
            pf[0] += s * count as f64;
            pf[1] += bytes * count as f64;
            pf[3] += 1.0;
            let gbs = bytes / s / 1e9;
            line += &format!(" {:>10.1} {:>6.0} {:>5.0}% {:>9} {:>10.1}", s * 1e6, gbs, 100.0 * gbs / DRAM_GBS, format!("{}x{}", plan.threads, plan.kc), s2 * 1e6);
        } else {
            complete = false;
            line += &format!(" {:>10} {:>6} {:>6} {:>9} {:>10}", "-", "-", "-", "-", "-");
        }
        if !head && rep.wants(&names[1]) {
            let bs = rep.time(nv, 3, |nv| nv.linear_kquant(&w, x.into(), y.into(), nb).unwrap());
            rep.add(&names[1], nb, bs);
            batch_s += bs * count as f64;
            per[d as usize - 4][2] += bs * count as f64;
            per[d as usize - 4][4] += 1.0;
            line += &format!(" {:>10.2} {:>8.1}", bs * 1e3, (rows * cols * nb) as f64 / bs / 1e9);
        } else if !head {
            complete = false;
        }
        if !head && rep.wants(&names[3]) {
            // the rounded path (`linear_kquant_q8`, block 32): integer tensor cores
            let bs = rep.time(nv, 3, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), nb, 32).unwrap());
            rep.add(&names[3], nb, bs);
            per[d as usize - 4][5] += bs * count as f64;
            per[d as usize - 4][6] += 1.0;
            line += &format!("  q8 {:.3} ms {:.1} GMAC/s", bs * 1e3, (rows * cols * nb) as f64 / bs / 1e9);
        }
        if !head && rep.wants(&names[2]) && !rep.only.is_empty() {
            // the exact path on a batch (only on request: it is slow)
            let keep = nv.options().kq_mma_min_tokens;
            nv.options_mut().kq_mma_min_tokens = usize::MAX;
            let bs = rep.time(nv, 2, |nv| nv.linear_kquant(&w, x.into(), y.into(), nb).unwrap());
            nv.options_mut().kq_mma_min_tokens = keep;
            rep.add(&names[2], nb, bs);
            line += &format!("  exact {:.2} ms", bs * 1e3);
        }
        println!("{}", line);
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    // per format, when all of its kinds ran: what one token (one 256-token
    // batch) spends in that format's matrices. These are the records the
    // tuning loop matches (`--match kq4_matvec_model`).
    for (i, fmt) in kq::KqFormat::ALL.iter().enumerate() {
        let kinds = GEMMA_MATS.iter().filter(|m| m.1 == *fmt).count() as f64;
        let nbatch = GEMMA_MATS.iter().filter(|m| m.1 == *fmt && m.2 < 100000).count() as f64;
        let d = fmt.digit();
        if per[i][3] == kinds {
            rep.add(&format!("kq{}_matvec_model/all {} matrices of the model, one token", d, fmt.name()), 1, per[i][0]);
            println!("  {}: {:.2} GB per token in {:.2} ms = {:.0} GB/s ({:.0}% of {:.0})", fmt.name(), per[i][1] / 1e9, per[i][0] * 1e3, per[i][1] / per[i][0] / 1e9, 100.0 * per[i][1] / per[i][0] / 1e9 / DRAM_GBS, DRAM_GBS);
        }
        if per[i][6] == nbatch {
            rep.add(&format!("kq{}_i8_model/all {} matrices of the model but the head, rounded", d, fmt.name()), NB, per[i][5]);
            println!("  {}: a {}-token batch through its matrices, round_q8(32) path, in {:.1} ms", fmt.name(), NB, per[i][5] * 1e3);
        }
        if per[i][4] == nbatch {
            rep.add(&format!("kq{}_batch_model/all {} matrices of the model but the head", d, fmt.name()), NB, per[i][2]);
            println!("  {}: a {}-token batch through its matrices in {:.1} ms", fmt.name(), NB, per[i][2] * 1e3);
        }
    }
    if complete {
        // every matrix of the model once per token: the bandwidth-bound part of decode
        rep.add("gemma/decode all matrices", 1, tok_s);
        rep.add("gemma/prefill all matrices but the head", NB, batch_s);
        println!(
            "  all {:.2} GB of matrices once: {:.2} ms = {:.1} tok/s for the matrices alone ({:.0} GB/s; DRAM ceiling {:.0} GB/s = {:.1} tok/s)",
            tok_bytes / 1e9,
            tok_s * 1e3,
            1.0 / tok_s,
            tok_bytes / tok_s / 1e9,
            DRAM_GBS,
            DRAM_GBS * 1e9 / tok_bytes
        );
        println!("  256-token batch through every matrix but the head: {:.1} ms = {:.0} tok/s for the matrices alone", batch_s * 1e3, NB as f64 / batch_s);
    }
    bench_gemma_glue(nv, rep);
}

/// The other ops of a Gemma 4 layer at its sizes: embedding gather, GELU
/// gate, scale, the norms, RoPE, and attention at both geometries
/// (sliding-window layers: 16 heads, 8 KV heads of dim 256, window 1024;
/// full layers: 16 heads, 1 KV head of dim 512), decode and a 256-token batch.
fn bench_gemma_glue(nv: &mut NvBackend, rep: &mut Report) {
    const E: usize = 3840;
    const FF: usize = 15360;
    let mut rng = Rng(321);
    let mut first = true;
    let mut t = |rep: &mut Report, nv: &mut NvBackend, name: &str, n: usize, reps: usize, f: &mut dyn FnMut(&mut NvBackend)| {
        if !rep.wants(name) {
            return;
        }
        if first {
            println!("\nGemma 4 glue ops and attention:");
            first = false;
        }
        let s = rep.time(nv, reps, |nv| f(nv));
        rep.add(name, n, s);
        println!("  {:<52} n_tok={:<4} {:>10.1} us", name, n, s * 1e6);
    };
    // elementwise and norms
    let a = rand_buf(nv, &mut rng, NB * FF, 1.0);
    let b = rand_buf(nv, &mut rng, NB * FF, 1.0);
    let wn = rand_buf(nv, &mut rng, E, 1.0);
    let cs = rand_buf(nv, &mut rng, NB * 512, 1.0);
    for (n, r) in [(1usize, 300usize), (NB, 10)] {
        t(rep, nv, "gemma/gelu_mul 15360", n, r, &mut |nv| nv.gelu_mul(a.into(), b.into(), b.into(), n * FF).unwrap());
        t(rep, nv, "gemma/scale 3840", n, r, &mut |nv| nv.scale(a.into(), b.into(), n * E, 0.5).unwrap());
        t(rep, nv, "gemma/add 3840", n, r, &mut |nv| nv.add(a.into(), b.into(), b.into(), n * E).unwrap());
        t(rep, nv, "gemma/rms norm 3840", n, r, &mut |nv| nv.norm(NormKind::Rms, a.into(), E, b.into(), n, E, Some(wn.into()), 1e-6).unwrap());
        t(rep, nv, "gemma/rms norm q 16x256", n, r, &mut |nv| nv.norm(NormKind::Rms, a.into(), 256, b.into(), n * 16, 256, Some(wn.into()), 1e-6).unwrap());
        t(rep, nv, "gemma/rms norm q 16x512", n, r, &mut |nv| nv.norm(NormKind::Rms, a.into(), 512, b.into(), n * 16, 512, Some(wn.into()), 1e-6).unwrap());
        t(rep, nv, "gemma/rms norm v 8x256 no weight", n, r, &mut |nv| nv.norm(NormKind::Rms, a.into(), 256, b.into(), n * 8, 256, None, 1e-6).unwrap());
        t(rep, nv, "gemma/rope q 16x256", n, r, &mut |nv| nv.rope(b.into(), cs.into(), n, 16, 256, 256).unwrap());
        t(rep, nv, "gemma/rope q 16x512", n, r, &mut |nv| nv.rope(b.into(), cs.into(), n, 16, 512, 512).unwrap());
        t(rep, nv, "gemma/store_f16 k 8x256", n, r, &mut |nv| nv.store_f16(a.into(), b.into(), n * 2048).unwrap());
    }
    // embedding gather from a table of 4096 rows (the row count does not matter)
    if rep.wants("kq6_embed/3840") {
        let data = kq::random_matrix(&mut rng, kq::KqFormat::Q6K, 4096, E);
        let w = nv.load_kquant(&data, 14, 4096, E).unwrap();
        let ids: Vec<u32> = (0..NB as u32).map(|i| (i * 2654435761u32) % 4096).collect();
        t(rep, nv, "kq6_embed/3840", 1, 100, &mut |nv| nv.embed_kquant(&w, &ids[..1], b.into()).unwrap());
        t(rep, nv, "kq6_embed/3840", NB, 10, &mut |nv| nv.embed_kquant(&w, &ids, b.into()).unwrap());
        nv.free(w.buf).unwrap();
    }
    for buf in [a, b, wn, cs] {
        nv.free(buf).unwrap();
    }
    // attention: (name, n_head_kv, hd, window, cache depths)
    for (kind, nkv, hd, window) in [("swa 16/8/256 window 1024", 8usize, 256usize, 1024usize), ("full 16/1/512", 1, 512, 0)] {
        // "decode" (one query) and "batch" (a 256-token chunk) are separate
        // entries so that the tuning loop can match one of them
        let name = |n_tok: usize, n_kv: usize| format!("gemma/attention {} {} n_kv={}", kind, if n_tok == 1 { "decode" } else { "batch" }, n_kv);
        let depths = [1024usize, 2048, 8192];
        if !depths.iter().any(|d| rep.wants(&name(1, *d)) || rep.wants(&name(NB, *d))) {
            continue;
        }
        let max_kv = 8192usize;
        let row = nkv * hd;
        let kv = rand_buf(nv, &mut rng, max_kv * row, 3.0 / (hd as f32).sqrt());
        let kc = nv.alloc(max_kv * row * 2).unwrap();
        let vc = nv.alloc(max_kv * row * 2).unwrap();
        nv.store_f16(kv.into(), kc.into(), max_kv * row).unwrap();
        nv.store_f16(kv.into(), vc.into(), max_kv * row).unwrap();
        let q = rand_buf(nv, &mut rng, NB * 16 * hd, 1.0);
        let out = nv.alloc(NB * 16 * hd * 4).unwrap();
        for n_kv in depths {
            for (n_tok, reps) in [(1usize, 100usize), (NB, 3)] {
                let a = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: 16, n_head_kv: nkv, hd, scale: 1.0 };
                t(rep, nv, &name(n_tok, n_kv), n_tok, reps, &mut |nv| nv.attention_window(&a, window).unwrap());
            }
        }
        for buf in [kv, kc, vc, q, out] {
            nv.free(buf).unwrap();
        }
    }
}

/// Geometry sweep of the K-quant mat-vec over threads per CTA and k-blocks
/// per CTA, for the matrix kinds whose name contains `filter`.
fn kq_sweep(filter: &str) {
    use bonsai_gpu::nv::kquant::KqTune;
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    let mut rng = Rng(123);
    for &(kind, fmt, rows, cols, _) in GEMMA_MATS {
        let name = format!("kq{}_matvec/{}", fmt.digit(), kind);
        if !name.contains(filter) {
            continue;
        }
        let nb = cols / 256;
        let data = kq::random_matrix(&mut rng, fmt, rows, cols);
        let w = nv.load_kquant(&data, fmt.ggml_type(), rows, cols).unwrap();
        let bytes = kq::device_bytes(fmt, rows, cols) as f64;
        let x = rand_buf(&mut nv, &mut rng, 2 * cols, 1.0);
        let y = nv.alloc(2 * rows * 4).unwrap();
        println!("{} ({:.1} MB, {} blocks): us at n_tok = 1 by threads per CTA x k-blocks per CTA", name, bytes / 1e6, nb);
        let mut kcs: Vec<u32> = [1u32, 2, 3, 4, 5, 8, 15, 16, 30, 32, 60].iter().copied().filter(|k| (*k as usize) < nb).collect();
        kcs.push(nb as u32);
        let mut best = (f64::MAX, KqTune::default());
        let quick = std::env::args().any(|a| a == "probe");
        for threads in [32u32, 64, 96, 128, 192, 256] {
            if quick {
                break;
            }
            let mut line = format!("  T={:3}:", threads);
            for &kc in &kcs {
                let tune = KqTune { threads, kc, probe: 0, rows_kc: u32::MAX };
                nv.set_kq_tune(tune);
                let s = rep.time(&mut nv, if rows > 100000 { 10 } else { 50 }, |nv| nv.linear_kquant(&w, x.into(), y.into(), 1).unwrap());
                line += &format!(" kc{}={:.1}", kc, s * 1e6);
                if s < best.0 {
                    best = (s, tune);
                }
            }
            println!("{}", line);
        }
        // where the time of the default plan goes
        nv.set_kq_tune(KqTune::default());
        let plan = nv.plan_kq(fmt, rows, nb);
        let reps = if rows > 100000 { 10 } else { 100 };
        let full = rep.time(&mut nv, reps, |nv| nv.linear_kquant(&w, x.into(), y.into(), 1).unwrap());
        nv.set_kq_tune(KqTune { probe: 2, ..Default::default() });
        let no_reduce = rep.time(&mut nv, reps, |nv| nv.linear_kquant(&w, x.into(), y.into(), 1).unwrap());
        nv.set_kq_tune(KqTune { probe: 1, ..Default::default() });
        let cached = rep.time(&mut nv, reps, |nv| nv.linear_kquant(&w, x.into(), y.into(), 1).unwrap());
        nv.set_kq_tune(KqTune::default());
        println!(
            "  default plan {}x{}: {:.1} us = {:.0} GB/s; without the reduce launch {:.1} us; weights from cache (instruction cost) {:.1} us; bytes at {:.0} GB/s {:.1} us",
            plan.threads,
            plan.kc,
            full * 1e6,
            bytes / full / 1e9,
            no_reduce * 1e6,
            cached * 1e6,
            DRAM_GBS,
            bytes / DRAM_GBS / 1e3
        );
        println!("  best {:.1} us = {:.0} GB/s with {:?}", best.0 * 1e6, bytes / best.0 / 1e9, best.1);
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

// ---- gemma4 decode: one-token products through `kq_rows` (contiguous block)

/// One-token K-quant products with the 8-bit rounding folded in: the
/// column-chunk kernels plus reduce launch against `kq_rows` over its
/// k-blocks per warp, then the multi-matrix launches of a layer (q, k, v)
/// and the GEGLU pair, for the kinds whose name contains `filter`.
fn kq_rows_sweep(filter: &str) {
    use bonsai_gpu::nv::kquant::KqTune;
    use bonsai_gpu::View;
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    let mut rng = Rng(321);
    let old = KqTune { rows_kc: u32::MAX, ..Default::default() };
    println!("host load average {}", std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim());
    for &(kind, fmt, rows, cols, _) in GEMMA_MATS {
        let name = format!("kq{}/{}", fmt.digit(), kind);
        if !name.contains(filter) || rows > 65536 {
            continue;
        }
        let nb = cols / 256;
        let data = kq::random_matrix(&mut rng, fmt, rows, cols);
        let w = nv.load_kquant(&data, fmt.ggml_type(), rows, cols).unwrap();
        let bytes = kq::device_bytes(fmt, rows, cols) as f64;
        let x = rand_buf(&mut nv, &mut rng, cols, 1.0);
        let y = nv.alloc(rows * 4).unwrap();
        nv.set_kq_tune(old);
        let t_old = rep.time(&mut nv, 200, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), 1, 32).unwrap());
        let mut line = format!("{:<28} {:5.1} MB  chunks+reduce {:6.1} us ({:3.0} GB/s) | kq_rows", name, bytes / 1e6, t_old * 1e6, bytes / t_old / 1e9);
        let mut best = (f64::MAX, 0u32);
        for kc in [1u32, 2, 3, 4, 5, 8, 15, 16, 32].into_iter().filter(|k| (*k as usize) <= nb && nb.div_ceil(*k as usize) <= 32) {
            nv.set_kq_tune(KqTune { rows_kc: kc, ..Default::default() });
            let t = rep.time(&mut nv, 200, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), 1, 32).unwrap());
            line += &format!(" kc{}={:.1}", kc, t * 1e6);
            if t < best.0 {
                best = (t, kc);
            }
        }
        nv.set_kq_tune(KqTune::default());
        let plan = nv.plan_kq_rows(nb, rows.div_ceil(32), false);
        let t = rep.time(&mut nv, 200, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), 1, 32).unwrap());
        println!("{} | auto kc{} {:.1} us ({:.0} GB/s), best kc{} {:.1}", line, plan.kc, t * 1e6, bytes / t / 1e9, best.1, best.0 * 1e6);
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
    // the products of a layer that read the same input, separately and as one launch
    let groups: &[(&str, &[(kq::KqFormat, usize)])] = &[
        ("swa q4 4096 + k5 2048 + v4 2048", &[(kq::KqFormat::Q4K, 4096), (kq::KqFormat::Q5K, 2048), (kq::KqFormat::Q4K, 2048)]),
        ("swa q6 4096 + k5 2048 + v6 2048", &[(kq::KqFormat::Q6K, 4096), (kq::KqFormat::Q5K, 2048), (kq::KqFormat::Q6K, 2048)]),
        ("full q6 8192 + k5 512", &[(kq::KqFormat::Q6K, 8192), (kq::KqFormat::Q5K, 512)]),
    ];
    for (name, shapes) in groups {
        if !format!("qkv/{name}").contains(filter) {
            continue;
        }
        let cols = 3840usize;
        let mats: Vec<_> = shapes.iter().map(|(fmt, rows)| nv.load_kquant(&kq::random_matrix(&mut rng, *fmt, *rows, cols), fmt.ggml_type(), *rows, cols).unwrap()).collect();
        let bytes: f64 = mats.iter().map(|w| kq::device_bytes(w.fmt, w.rows, w.cols) as f64).sum();
        let x = rand_buf(&mut nv, &mut rng, cols, 1.0);
        let ys: Vec<Buf> = mats.iter().map(|w| nv.alloc(w.rows * 4).unwrap()).collect();
        let pairs: Vec<_> = mats.iter().zip(&ys).map(|(w, y)| (w, View::from(*y))).collect();
        nv.set_kq_tune(old);
        let t_old = rep.time(&mut nv, 200, |nv| nv.linear_kquant_multi(&pairs, x.into(), 1, Some(32)).unwrap());
        nv.set_kq_tune(KqTune::default());
        let t_sep = rep.time(&mut nv, 200, |nv| {
            for (w, y) in &pairs {
                nv.linear_kquant_q8(w, x.into(), *y, 1, 32).unwrap();
            }
        });
        let mut line = format!("qkv/{:<34} {:5.1} MB  chunks+reduce {:6.1} us | kq_rows one by one {:.1} | one launch", name, bytes / 1e6, t_old * 1e6, t_sep * 1e6);
        for kc in [0u32, 1, 2, 3, 5] {
            nv.set_kq_tune(KqTune { rows_kc: kc, ..Default::default() });
            let t = rep.time(&mut nv, 200, |nv| nv.linear_kquant_multi(&pairs, x.into(), 1, Some(32)).unwrap());
            line += &format!(" kc{}={:.1}", kc, t * 1e6);
        }
        nv.set_kq_tune(KqTune::default());
        println!("{}  (bytes at {:.0} GB/s: {:.1} us)", line, DRAM_GBS, bytes / DRAM_GBS / 1e3);
        for b in mats.iter().map(|w| w.buf).chain(ys).chain([x]) {
            nv.free(b).unwrap();
        }
    }
    // the residual tail after a product, as in decode (its inputs are cold
    // by then): product alone, tail alone (inputs hot), both
    for (name, fmt, rows, cols) in [("tail/attn_out 4096->3840", kq::KqFormat::Q5K, 3840usize, 4096usize), ("tail/ffn_down 15360->3840", kq::KqFormat::Q4K, 3840, 15360)] {
        if !name.contains(filter) {
            continue;
        }
        let w = nv.load_kquant(&kq::random_matrix(&mut rng, fmt, rows, cols), fmt.ggml_type(), rows, cols).unwrap();
        let x = rand_buf(&mut nv, &mut rng, cols, 1.0);
        let (t, res, h, w1, w2) = (nv.alloc(rows * 4).unwrap(), rand_buf(&mut nv, &mut rng, rows, 1.0), nv.alloc(rows * 4).unwrap(), rand_buf(&mut nv, &mut rng, rows, 1.0), rand_buf(&mut nv, &mut rng, rows, 1.0));
        let t_lin = rep.time(&mut nv, 200, |nv| nv.linear_kquant_q8(&w, x.into(), t.into(), 1, 32).unwrap());
        let t_nan = rep.time(&mut nv, 200, |nv| nv.norm_add_norm(t.into(), w1.into(), res.into(), 0.999, Some((w2.into(), h.into())), 1, rows, 1e-6).unwrap());
        let t_seq = rep.time(&mut nv, 200, |nv| {
            nv.linear_kquant_q8(&w, x.into(), t.into(), 1, 32).unwrap();
            nv.norm_add_norm(t.into(), w1.into(), res.into(), 0.999, Some((w2.into(), h.into())), 1, rows, 1e-6).unwrap();
        });
        println!("{:<28} product {:.1} us, norm_add_norm alone {:.1}, product + norm_add_norm {:.1} (the tail costs {:.1})", name, t_lin * 1e6, t_nan * 1e6, t_seq * 1e6, (t_seq - t_lin) * 1e6);
        for b in [w.buf, x, t, res, h, w1, w2] {
            nv.free(b).unwrap();
        }
    }
    if "geglu/ffn_gate|up 3840->2x15360".contains(filter) {
        let (dim, cols) = (15360usize, 3840usize);
        let w = nv.load_kquant(&kq::random_matrix(&mut rng, kq::KqFormat::Q4K, 2 * dim, cols), 12, 2 * dim, cols).unwrap();
        let bytes = kq::device_bytes(w.fmt, w.rows, w.cols) as f64;
        let x = rand_buf(&mut nv, &mut rng, cols, 1.0);
        let (tmp, act) = (nv.alloc(2 * dim * 4).unwrap(), nv.alloc(dim * 4).unwrap());
        nv.set_kq_tune(old);
        let t_old = rep.time(&mut nv, 200, |nv| nv.ffn_geglu_kquant(&w, x.into(), tmp.into(), act.into(), 1, Some(32)).unwrap());
        nv.set_kq_tune(KqTune::default());
        let t_sep = rep.time(&mut nv, 200, |nv| {
            nv.linear_kquant_q8(&w, x.into(), tmp.into(), 1, 32).unwrap();
            nv.geglu_rows(tmp.into(), act.into(), 1, dim).unwrap();
        });
        let mut line = format!("geglu/ffn_gate|up 3840->2x15360  {:5.1} MB  chunks+reduce+geglu {:6.1} us | kq_rows + geglu {:.1} | pair", bytes / 1e6, t_old * 1e6, t_sep * 1e6);
        for kc in [0u32, 1, 2, 3, 4, 5, 8, 15] {
            nv.set_kq_tune(KqTune { rows_kc: kc, ..Default::default() });
            let t = rep.time(&mut nv, 200, |nv| nv.ffn_geglu_kquant(&w, x.into(), tmp.into(), act.into(), 1, Some(32)).unwrap());
            line += &format!(" kc{}={:.1}", kc, t * 1e6);
        }
        nv.set_kq_tune(KqTune::default());
        println!("{}  (bytes at {:.0} GB/s: {:.1} us)", line, DRAM_GBS, bytes / DRAM_GBS / 1e3);
    }
}

/// The integer batch kernel (`linear_kquant_q8`, block 32) by CTA geometry
/// and batch size, for the kinds whose name contains `filter`: the
/// activation kernel alone, then ms per call per (compute warps, fragments).
fn kq_i8_sweep(filter: &str, n_toks: &[usize]) {
    use bonsai_gpu::nv::kquant::KqI8Tune;
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    let mut rng = Rng(123);
    for &(kind, fmt, rows, cols, _) in GEMMA_MATS {
        let name = format!("kq{}/{}", fmt.digit(), kind);
        if !name.contains(filter) || rows > 100000 {
            continue;
        }
        let data = kq::random_matrix(&mut rng, fmt, rows, cols);
        let w = nv.load_kquant(&data, fmt.ggml_type(), rows, cols).unwrap();
        let nmax = n_toks.iter().copied().max().unwrap_or(256);
        let x = rand_buf(&mut nv, &mut rng, nmax * cols, 1.0);
        let y = nv.alloc(nmax * rows * 4).unwrap();
        for &n_tok in n_toks {
            nv.set_kq_i8_tune(KqI8Tune { probe: 1, ..Default::default() });
            let act = rep.time(&mut nv, 5, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), n_tok, 32).unwrap());
            nv.set_kq_i8_tune(KqI8Tune::default());
            let def = rep.time(&mut nv, 5, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), n_tok, 32).unwrap());
            println!("{} n_tok {}: default {:.3} ms = {:.1} TMAC/s; activation kernel {:.3} ms", name, n_tok, def * 1e3, (rows * cols * n_tok) as f64 / def / 1e12, act * 1e3);
            for nfrag in [8usize, 4, 2] {
                let mut line = format!("  nfrag {nfrag}:");
                for warps in [2usize, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22] {
                    nv.set_kq_i8_tune(KqI8Tune { warps, nfrag, probe: 2, write_back: false });
                    let s = rep.time(&mut nv, 5, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), n_tok, 32).unwrap());
                    line += &format!(" w{warps} {:.3}", s * 1e3);
                }
                println!("{line}");
            }
            nv.set_kq_i8_tune(KqI8Tune::default());
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// `linear_kquant_q8` (block 32) by batch size, for the kinds whose name
/// contains `filter`: `round_q8` + the exact mat-vec, `round_q8` + the f16
/// tensor-core kernel, and the integer kernel (us per call, and us per token
/// of the integer kernel: where `kq_i8_min_tokens` should sit and what a
/// larger chunk buys).
fn kq_i8_cross(filter: &str) {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    let mut rng = Rng(123);
    println!("{:<34} {:>6} {:>12} {:>12} {:>12} {:>10}   (us per call)", "matrix", "n_tok", "q8+exact", "q8+f16", "integer", "us/token");
    for &(kind, fmt, rows, cols, _) in GEMMA_MATS {
        let name = format!("kq{}/{}", fmt.digit(), kind);
        if !name.contains(filter) || rows > 100000 {
            continue;
        }
        let data = kq::random_matrix(&mut rng, fmt, rows, cols);
        let w = nv.load_kquant(&data, fmt.ggml_type(), rows, cols).unwrap();
        let x = rand_buf(&mut nv, &mut rng, 512 * cols, 1.0);
        let y = nv.alloc(512 * rows * 4).unwrap();
        for n_tok in [1usize, 2, 4, 8, 12, 16, 24, 32, 48, 64, 92, 128, 192, 256, 384, 512] {
            let mut t = [0f64; 3];
            for (i, (i8_min, mma_min)) in [(usize::MAX, usize::MAX), (usize::MAX, 1), (1, 1)].into_iter().enumerate() {
                if i == 0 && n_tok > 64 {
                    continue; // the exact path on large batches is slow and not a candidate
                }
                nv.options_mut().mma_min_tokens = 1;
                nv.options_mut().kq_mma_min_tokens = mma_min;
                nv.options_mut().kq_i8_min_tokens = i8_min;
                t[i] = rep.time(&mut nv, if n_tok <= 64 { 20 } else { 5 }, |nv| nv.linear_kquant_q8(&w, x.into(), y.into(), n_tok, 32).unwrap());
            }
            println!("{:<34} {:>6} {:>12.1} {:>12.1} {:>12.1} {:>10.3}", name, n_tok, t[0] * 1e6, t[1] * 1e6, t[2] * 1e6, t[2] * 1e6 / n_tok as f64);
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// Exact mat-vec path vs tensor-core kernel by batch size (where
/// `kq_mma_min_tokens` should sit), for the kinds whose name contains `filter`.
fn kq_cross(filter: &str) {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    let mut rng = Rng(123);
    println!("{:<34} {:>6} {:>12} {:>12}   (us per call)", "matrix", "n_tok", "exact", "tensor core");
    for &(kind, fmt, rows, cols, _) in GEMMA_MATS {
        let name = format!("kq{}/{}", fmt.digit(), kind);
        if !name.contains(filter) || rows > 100000 {
            continue;
        }
        let data = kq::random_matrix(&mut rng, fmt, rows, cols);
        let w = nv.load_kquant(&data, fmt.ggml_type(), rows, cols).unwrap();
        let x = rand_buf(&mut nv, &mut rng, 64 * cols, 1.0);
        let y = nv.alloc(64 * rows * 4).unwrap();
        for n_tok in [1usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64] {
            let mut t = [0f64; 2];
            for (i, on) in [false, true].into_iter().enumerate() {
                nv.options_mut().mma_min_tokens = 1;
                nv.options_mut().kq_mma_min_tokens = if on { 1 } else { usize::MAX };
                t[i] = rep.time(&mut nv, 30, |nv| nv.linear_kquant(&w, x.into(), y.into(), n_tok).unwrap());
            }
            println!("{:<34} {:>6} {:>12.1} {:>12.1}", name, n_tok, t[0] * 1e6, t[1] * 1e6);
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

// ------------------------------------------------------------- JSON

fn write_json(path: &str, nv: &NvBackend, rep: &Report, decode_s: f64, prefill_tps: f64) {
    let i = nv.info();
    let mut s = String::from("{\n");
    s += "  \"schema\": 1,\n";
    s += &format!("  \"device\": \"{}\",\n  \"sm\": \"sm_{}{}\",\n  \"driver_api\": {},\n", i.name, i.cc_major, i.cc_minor, i.driver_version);
    s += &format!("  \"precompiled_sass\": {},\n  \"ptq_layout\": \"{:?}\",\n", i.precompiled, nv.options().ptq_layout);
    s += "  \"kernels\": [\n";
    for (k, r) in rep.recs.iter().enumerate() {
        s += &format!("    {{\"name\": \"{}\", \"n_tok\": {}, \"us\": {:.3}}}{}\n", r.name, r.n_tok, r.us, if k + 1 < rep.recs.len() { "," } else { "" });
    }
    s += "  ],\n";
    if decode_s.is_nan() {
        // the layer section did not run (--only)
        s += "  \"derived\": {}\n}\n";
    } else {
        s += &format!("  \"derived\": {{\"decode_ms_per_token\": {:.4}, \"decode_tok_per_s\": {:.2}, \"prefill_tok_per_s\": {:.1}}}\n}}\n", decode_s * 1e3, 1.0 / decode_s, prefill_tps);
    }
    std::fs::write(path, s).unwrap_or_else(|e| panic!("write {}: {}", path, e));
    println!("\nwrote {}", path);
}

/// Parse the `kernels` records of a file written by `write_json`.
fn read_json(path: &str) -> Vec<Rec> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
    let mut out = Vec::new();
    for line in text.lines() {
        let field = |key: &str| -> Option<&str> {
            let at = line.find(key)? + key.len();
            let rest = line[at..].trim_start_matches([':', ' ']);
            Some(rest)
        };
        let (Some(n), Some(t), Some(u)) = (field("\"name\""), field("\"n_tok\""), field("\"us\"")) else { continue };
        let name = n.trim_start_matches('"').split('"').next().unwrap().to_string();
        let num = |s: &str| s.split(|c: char| c == ',' || c == '}').next().unwrap().trim().parse::<f64>().unwrap();
        out.push(Rec { name, n_tok: num(t) as usize, us: num(u) });
    }
    out
}

/// Returns the number of regressions beyond `tol` (fractional slowdown).
fn compare(base: &[Rec], now: &[Rec], tol: f64) -> usize {
    println!("\nperf gate vs baseline (tolerance +{:.0} %):", tol * 100.0);
    let mut bad = 0;
    for b in base {
        match now.iter().find(|r| r.name == b.name && r.n_tok == b.n_tok) {
            Some(r) => {
                let ratio = r.us / b.us;
                // 1 us of absolute slack: the smallest kernels sit at the
                // ~2 us launch floor where scheduling noise is +-30 %
                let flag = if r.us > b.us * (1.0 + tol) + 1.0 {
                    bad += 1;
                    "REGRESSION"
                } else if ratio < 1.0 - tol {
                    "faster"
                } else {
                    ""
                };
                if !flag.is_empty() {
                    println!("  {:<46} n_tok={:<4} {:>10.1} -> {:>10.1} us  x{:.2}  {}", b.name, b.n_tok, b.us, r.us, ratio, flag);
                }
            }
            None => {
                bad += 1;
                println!("  {:<46} n_tok={:<4} missing from this run", b.name, b.n_tok);
            }
        }
    }
    println!("  {} of {} baseline kernels regressed", bad, base.len());
    bad
}

// ------------------------------------------------------ tuning modes

fn sweep(layout: PtqLayout) {
    let mut o = NvOptions::default();
    o.ptq_layout = layout;
    let mut nv = NvBackend::with_options(o).expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    println!("== mat-vec geometry sweep, layout {:?} ==", layout);
    for &(name, rows, cols) in &SHAPES[..5] {
        let (w, bytes) = rand_mat(&mut nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(&mut nv, &mut rng, cols, 1.0);
        let y = nv.alloc(rows * 4).unwrap();
        println!("{} ({:.1} MB)", name, bytes as f64 / 1e6);
        let mut best = (f64::MAX, MatvecTune::default());
        for threads in [256u32, 512, 768] {
            for nj in [2u32, 4, 6, 8] {
                let mut line = format!("  T={:4} nj={}:", threads, nj);
                for kc in [1u32, 2, 3, 4, 6, 8] {
                    let tune = MatvecTune { threads, nj, kc, skip: 0 };
                    nv.set_matvec_tune(tune);
                    let s = rep.time(&mut nv, 50, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
                    line += &format!(" kc{}={:.0}", kc, s * 1e6);
                    if s < best.0 {
                        best = (s, tune);
                    }
                }
                println!("{}", line);
            }
        }
        println!("  best {:.1} us = {:.0} GB/s with {:?}", best.0 * 1e6, bytes as f64 / best.0 / 1e9, best.1);
        nv.set_matvec_tune(MatvecTune::default());
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// The model's stacked decode shapes: one column vs two columns in one pass
/// (`ptq_matvec2`), over the two-column kernel's threads x rows-per-thread.
fn sweep2() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    const STACKS: &[(&str, usize, usize)] = &[
        ("ffn gate+up 5120->34816", 34816, 5120),
        ("ffn_down 17408->5120", 5120, 17408),
        ("gdn qkv+gate 5120->16384", 16384, 5120),
        ("ssm_out/attn_out 6144->5120", 5120, 6144),
        ("attn q+k+v 5120->14336", 14336, 5120),
        ("lm_head 5120->248320", 248320, 5120),
    ];
    println!("== two-column mat-vec sweep (us per launch pair; x = ratio to ONE one-column mat-vec) ==");
    let full = std::env::args().any(|a| a == "full");
    for &(name, rows, cols) in STACKS {
        let (w, bytes) = rand_mat(&mut nv, rows, cols);
        let mut rng = Rng(5);
        let x = rand_buf(&mut nv, &mut rng, 2 * cols, 1.0);
        let y = nv.alloc(2 * rows * 4).unwrap();
        let reps = if rows > 100000 { 20 } else { 100 };
        let one = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        let plan = nv.plan_matvec2(rows, cols / 128);
        let two = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        // compute only: zero strides, every row reads one cached block
        let p1 = nv.plan_matvec(rows, cols / 128);
        nv.set_matvec_tune(MatvecTune { threads: p1.threads, nj: p1.nj, kc: p1.kc, skip: 3 });
        let one_c = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        let two_c = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        nv.set_matvec_tune(MatvecTune { threads: p1.threads, nj: p1.nj, kc: p1.kc, skip: 4 });
        let one_l = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 1).unwrap());
        let two_l = rep.time(&mut nv, reps, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
        nv.set_matvec_tune(MatvecTune::default());
        println!("{:<30} no DRAM, no conflicts: 1 col {:>7.1} us, 2 col {:>7.1} us; weights from L2: 1 col {:>7.1} us, 2 col {:>7.1} us", "", one_c * 1e6, two_c * 1e6, one_l * 1e6, two_l * 1e6);
        println!(
            "{:<30} {:>6.1} MB  1 col {:>7.1} us ({:.0} GB/s)   2 col {:>7.1} us = x{:.2}  (plan {}x{}x{})",
            name,
            bytes as f64 / 1e6,
            one * 1e6,
            bytes as f64 / one / 1e9,
            two * 1e6,
            two / one,
            plan.threads,
            plan.nj,
            plan.kc
        );
        if full {
            let mut best = (f64::MAX, MatvecTune::default());
            for threads in [256u32, 512, 768, 1024] {
                let mut line = format!("  T={:4}:", threads);
                for nj in [4u32, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
                    let tune = MatvecTune { threads, nj, kc: 0, skip: 0 };
                    nv.set_matvec2_tune(tune);
                    let s = rep.time(&mut nv, reps / 2, |nv| nv.linear_ptq1_0(&w, x.into(), y.into(), 2).unwrap());
                    line += &format!(" nj{}={:.1}", nj, s * 1e6);
                    if s < best.0 {
                        best = (s, tune);
                    }
                }
                println!("{}", line);
            }
            println!("  best {:.1} us = x{:.2} with T={} nj={}", best.0 * 1e6, best.0 / one, best.1.threads, best.1.nj);
            nv.set_matvec2_tune(MatvecTune::default());
        }
        for b in [w.buf, x, y] {
            nv.free(b).unwrap();
        }
    }
}

/// Raw read ceiling: threads stream 28-byte records with 7 u32 loads each.
fn ceiling() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let bytes = 512usize << 20;
    let buf = nv.alloc(bytes).unwrap();
    let n_rec = bytes / 28;
    for (threads, rpt) in [(256u32, 1u32), (256, 4), (512, 4), (512, 16), (1024, 16), (512, 64)] {
        let n_thr = n_rec / rpt as usize;
        let out = nv.alloc(n_thr * 4 + 4096).unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = Instant::now();
            nv.bench_read(buf, n_rec, out, threads, rpt).unwrap();
            nv.sync().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("read ceiling: {} threads/CTA, {} records/thread: {:.0} GB/s", threads, rpt, bytes as f64 / best / 1e9);
        nv.free(out).unwrap();
    }
}

/// Attention at several cache depths, decode and prefill, with the
/// K/V-sharing kernel (`attention_g`) and the one-CTA-per-head kernel.
fn attn_depths() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    let mut rng = Rng(77);
    let max_kv = 16384usize;
    let kv = rand_buf(&mut nv, &mut rng, max_kv * 1024, 1.0);
    let kc = nv.alloc(max_kv * 2048).unwrap();
    let vc = nv.alloc(max_kv * 2048).unwrap();
    nv.store_f16(kv.into(), kc.into(), max_kv * 1024).unwrap();
    nv.store_f16(kv.into(), vc.into(), max_kv * 1024).unwrap();
    let q = rand_buf(&mut nv, &mut rng, 256 * 6144, 1.0);
    let out = nv.alloc(256 * 6144 * 4).unwrap();
    println!("{:>6} {:>7} {:>14} {:>14} {:>7}   (24 heads, 4 KV heads, head dim 256; us per call)", "n_tok", "n_kv", "attention_g", "attention", "ratio");
    for (n_tok, n_kv) in [(1usize, 128usize), (1, 1024), (1, 2048), (1, 4096), (1, 8192), (1, 16384), (256, 256), (256, 1024), (256, 2048), (256, 4096), (256, 8192)] {
        let args = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok, n_kv, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 };
        let reps = if n_tok == 1 { 100 } else { 2 };
        let mut t = [0f64; 2];
        for (i, ungrouped) in [false, true].into_iter().enumerate() {
            nv.set_attention_ungrouped(ungrouped);
            t[i] = rep.time(&mut nv, reps, |nv| nv.attention(&args).unwrap());
        }
        nv.set_attention_ungrouped(false);
        println!("{:>6} {:>7} {:>14.1} {:>14.1} {:>7.2}", n_tok, n_kv, t[0] * 1e6, t[1] * 1e6, t[1] / t[0]);
    }
}

/// The two queries of a draft pass: one launch of the pair kernel vs two
/// one-query launches, by cache depth.
fn attn_pair() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let rep = Report { recs: Vec::new(), quick: false, only: Vec::new() };
    let mut rng = Rng(77);
    let max_kv = 32768usize;
    let kv = rand_buf(&mut nv, &mut rng, max_kv * 1024, 1.0);
    let kc = nv.alloc(max_kv * 2048).unwrap();
    let vc = nv.alloc(max_kv * 2048).unwrap();
    nv.store_f16(kv.into(), kc.into(), max_kv * 1024).unwrap();
    nv.store_f16(kv.into(), vc.into(), max_kv * 1024).unwrap();
    let q = rand_buf(&mut nv, &mut rng, 2 * 6144, 1.0);
    let out = nv.alloc(2 * 6144 * 4).unwrap();
    println!("{:>7} {:>12} {:>12} {:>12} {:>7}   (us; 24 heads, 4 KV heads, head dim 256)", "n_kv", "one query", "two launches", "pair kernel", "ratio");
    for n_kv in [100usize, 500, 1000, 1500, 2000, 2500, 3000, 4000, 6000, 8200, 12000, 16000, 24000, 32000] {
        let args = AttnArgs { q: q.into(), k_cache: kc.into(), v_cache: vc.into(), out: out.into(), n_tok: 2, n_kv, n_head: 24, n_head_kv: 4, hd: 256, scale: 1.0 / 16.0 };
        let one = rep.time(&mut nv, 100, |nv| nv.attention(&AttnArgs { n_tok: 1, ..args }).unwrap());
        nv.set_attention_pair_off(true);
        let two = rep.time(&mut nv, 100, |nv| nv.attention_pair(&args).unwrap());
        nv.set_attention_pair_off(false);
        let pair = rep.time(&mut nv, 100, |nv| nv.attention_pair(&args).unwrap());
        let one2 = rep.time(&mut nv, 100, |nv| nv.attention_pair(&AttnArgs { n_tok: 1, ..args }).unwrap());
        println!("{:>7} {:>12.1} {:>12.1} {:>12.1} {:>7.2}   decode kernel, one query: {:>7.1}", n_kv, one * 1e6, two * 1e6, pair * 1e6, pair / two, one2 * 1e6);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| args.iter().any(|a| a == f);
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    if has("sweep") {
        sweep(if has("row") { PtqLayout::RowMajor } else { PtqLayout::BlockMajor });
        return;
    }
    if has("sweep2") {
        sweep2();
        return;
    }
    if has("ceiling") {
        ceiling();
        return;
    }
    if has("kqcross") {
        kq_cross(args.iter().skip_while(|a| *a != "kqcross").nth(1).map(|s| s.as_str()).unwrap_or(""));
        return;
    }
    if has("kqrows") {
        kq_rows_sweep(args.iter().skip_while(|a| *a != "kqrows").nth(1).map(|s| s.as_str()).unwrap_or(""));
        return;
    }
    if has("kqi8cross") {
        kq_i8_cross(args.iter().skip_while(|a| *a != "kqi8cross").nth(1).map(|s| s.as_str()).unwrap_or(""));
        return;
    }
    if has("kqi8") {
        let rest: Vec<&String> = args.iter().skip_while(|a| *a != "kqi8").skip(1).collect();
        let n_toks: Vec<usize> = rest.iter().skip(1).filter_map(|s| s.parse().ok()).collect();
        kq_i8_sweep(rest.first().map(|s| s.as_str()).unwrap_or(""), if n_toks.is_empty() { &[256] } else { &n_toks });
        return;
    }
    if has("kqsweep") {
        kq_sweep(args.iter().skip_while(|a| *a != "kqsweep").nth(1).map(|s| s.as_str()).unwrap_or(""));
        return;
    }
    if has("attnpair") {
        attn_pair();
        return;
    }
    if has("attn") {
        attn_depths();
        return;
    }
    let mut nv = match NvBackend::new() {
        Ok(nv) => nv,
        Err(e) => {
            eprintln!("no NVIDIA backend: {}", e);
            return;
        }
    };
    let info = nv.info().clone();
    println!(
        "device: {} (sm_{}{}, {} SMs, {:.1} GiB), driver API {}, kernels: {}",
        info.name,
        info.cc_major,
        info.cc_minor,
        info.sm_count,
        info.total_mem as f64 / (1u64 << 30) as f64,
        info.driver_version,
        if info.precompiled { "ptxas SASS" } else { "driver-JIT PTX" }
    );
    println!("ptq layout: {:?}, tensor-core path from n_tok >= {}\n", nv.options().ptq_layout, nv.options().mma_min_tokens);
    let only: Vec<String> = args.iter().enumerate().filter(|(i, _)| *i > 0 && args[i - 1] == "--only").map(|(_, a)| a.clone()).collect();
    let mut rep = Report { recs: Vec::new(), quick: has("--quick"), only };
    if rep.section(&["ptq_matvec/", "ptq_mma/"]) {
        bench_linears(&mut nv, &mut rep);
    }
    // the layer and draft sections time whole op sequences: all or nothing
    let (mut decode_s, mut prefill_tps) = (f64::NAN, f64::NAN);
    if rep.section(LAYER_TAGS) {
        (decode_s, prefill_tps) = bench_layers(&mut nv, &mut rep);
    }
    if rep.section(DRAFT_TAGS) {
        bench_draft(&mut nv, &mut rep);
    }
    // every entry of the Gemma section is filtered on its own
    bench_gemma(&mut nv, &mut rep);
    if !rep.only.is_empty() {
        let keep: Vec<bool> = rep.recs.iter().map(|r| rep.wants(&r.name)).collect();
        let mut k = keep.iter();
        rep.recs.retain(|_| *k.next().unwrap());
    }
    let (free, total) = nv.mem_info().unwrap();
    println!("\ndevice memory now: {:.0} MiB free of {:.0} MiB", free as f64 / 1048576.0, total as f64 / 1048576.0);
    if let Some(path) = val("--json") {
        write_json(&path, &nv, &rep, decode_s, prefill_tps);
    }
    if let Some(path) = val("--baseline") {
        let tol = val("--tolerance").and_then(|s| s.parse().ok()).unwrap_or(0.25);
        // with --only, the gate covers the baseline entries that were asked for
        let base: Vec<Rec> = read_json(&path).into_iter().filter(|r| rep.wants(&r.name)).collect();
        if compare(&base, &rep.recs, tol) > 0 {
            std::process::exit(2);
        }
    }
}
