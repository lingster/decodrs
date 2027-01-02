//! The block schedule of one pass over all its rows (spec 4): the streams
//! and n-gram embeddings from the host, 48 blocks of (mixer, GDN or
//! attention, mixer, MoE) with every combine folded into the next mixer,
//! the output mixer, and the head for the rows that want logits.

use decodrs_api::Logits;
use decodrs_gpu::q4::{Q4Add, Q4Mix, Q4MixQ, Q4Out, Qwen4Ops};
use decodrs_gpu::View;

use super::super::hparams::Qwen4Hparams;
use super::arena::Arena;
use super::layout::Q4Layout;
use super::memory::{dev, Pool, RowTable};
use super::spec::{PassCapture, PassRollback};
use super::weights::{DevHc, DevMixer, DevWeights, HcProj};

/// Seconds and calls per op name, accumulated over the profiled passes.
#[derive(Default)]
pub struct Prof {
    pub ops: std::collections::BTreeMap<&'static str, (f64, usize)>,
    pub(super) last: Option<std::time::Instant>,
}

/// A trace hook: `(block, name, [R][width])`, names as the CPU reference's
/// trace (`hc_mixed_attn`, `attn_out`, `hc_mixed_ffn`, `ple_out`), `moe_ids`
/// (`[R][k]` u32 expert ids as f32 bit patterns), `moe_wts` (`[R][k]` their
/// weights), `streams_out` (last block only: the streams after it), and
/// `streams_in`: the streams entering block `il`'s mixer (the reference's
/// `l_last` of block `il - 1`, or `ple_out` on the n-gram block).
pub type Tracer = dyn FnMut(usize, &'static str, &[f32]) + Send;

/// Which `(block, name)` checkpoints a trace wants; the others are not downloaded.
pub type TraceFilter = dyn Fn(usize, &str) -> bool + Send;

/// What one pass works with.
pub struct Pass<'a, B: Qwen4Ops> {
    pub be: &'a mut B,
    pub hp: &'a Qwen4Hparams,
    pub lay: &'a Q4Layout,
    pub w: &'a DevWeights,
    pub a: &'a Arena,
    pub t: &'a RowTable,
    pub pool: &'a Pool,
    /// Rows in the pass.
    pub n: usize,
    pub prof: Option<&'a mut Prof>,
    pub trace: Option<&'a mut Tracer>,
    /// `None`: every checkpoint.
    pub want: Option<&'a TraceFilter>,
    pub capture: Option<&'a mut PassCapture>,
    pub rollback: Option<&'a mut PassRollback>,
}

impl<B: Qwen4Ops> Pass<'_, B> {
    /// With profiling on: wait for the device and charge the time since the
    /// previous tick to `name`.
    pub fn tick(&mut self, name: &'static str) -> Result<(), String> {
        if let Some(p) = self.prof.as_mut() {
            self.be.sync().map_err(|e| format!("profiling: the device failed in or before {name}: {e}"))?;
            let now = std::time::Instant::now();
            let e = p.ops.entry(name).or_default();
            e.0 += p.last.map_or(0.0, |t| (now - t).as_secs_f64());
            e.1 += 1;
            p.last = Some(now);
        }
        Ok(())
    }

    /// Hand `[R][width]` at `v` to the trace hook, if any.
    pub fn emit(&mut self, il: usize, name: &'static str, v: View, width: usize) -> Result<(), String> {
        if self.want.is_some_and(|w| !w(il, name)) {
            return Ok(());
        }
        if let Some(t) = self.trace.as_mut() {
            let data = self.be.download_f32(v, self.n * width).map_err(dev)?;
            t(il, name, &data);
        }
        Ok(())
    }

    /// Combine `add` (if any) into the streams and mix them with `hc`:
    /// `a.cur`, and the next combine logits in `inj` (when `hc` has them).
    pub fn mix(&mut self, hc: &DevHc, add: Option<Q4Add>, inj: View) -> Result<(), String> {
        let (hp, a) = (self.hp, self.a);
        let (n, nc, rank, norm, cur, eps) = (hp.n_embd, hp.hc, hp.hc_low_rank, hc.norm.into(), a.cur, hp.eps);
        match &hc.proj {
            HcProj::Dense { down, up, inject, dtype } => {
                let m = Q4Mix { n_rows: self.n, n, hc: nc, rank, res: a.res, add, norm, down: (*down).into(), up: (*up).into(), inject: inject.map(Into::into), dtype: *dtype, cur, inj, eps };
                self.be.q4_mix(&m)
            }
            HcProj::Quant { down, up, inject } => {
                let m = Q4MixQ { n_rows: self.n, n, hc: nc, res: a.res, add, norm, down: *down, inject: *inject, up: *up, cur, inj, xn: a.hc_xn, lo: a.hc_lo, g: a.hc_g, eps };
                self.be.q4_mix_q(&m)
            }
        }
        .map_err(dev)?;
        self.tick("mix")
    }

    /// Run the rows through the network. `res0`: the initial streams
    /// `[R][hc][n_embd]`; `emb`: the n-gram embeddings `[R][n_embd]` (when
    /// the model has the n-gram block). Leaves the head mixer's output in `a.cur`.
    pub fn run(&mut self, res0: &[f32], emb: Option<&[f32]>) -> Result<(), String> {
        let (a, w, ne, hd) = (self.a, self.w, self.hp.n_embd, self.hp.hc_dim());
        if let Some(p) = self.prof.as_mut() {
            self.be.sync().map_err(dev)?;
            p.last = Some(std::time::Instant::now());
        }
        self.be.upload_f32(a.res, res0).map_err(dev)?;
        if let Some(e) = emb {
            self.be.upload_f32(a.emb, e).map_err(dev)?;
        }
        self.tick("upload")?;
        // Pause pass replay for large prompt passes; resume for decode/small passes.
        // When profiling, tracing, or capturing/verifying, pause replay unless explicitly enabled.
        let replay_n = if self.prof.is_some() || self.trace.is_some() || self.w.has_paged_experts || (self.capture.is_some() && !spec_replay_enabled()) {
            usize::MAX
        } else {
            self.n
        };
        self.be.q4_begin_pass(replay_n).map_err(dev)?;
        let mut add: Option<Q4Add> = None;
        let mut turn = 0;
        for (il, b) in w.blocks.iter().enumerate() {
            if let Some(p) = &b.ple {
                // the n-gram block reads the streams: it applies the pending combine
                self.ple(p, add.take())?;
                self.emit(il, "ple_out", a.res, hd)?;
            }
            self.mix(&b.hc_attn, add, a.inj[turn])?;
            if let Some(cap) = self.capture.as_mut() {
                cap.maybe_record(self.be, il, a.cur, self.n, ne)?;
            }
            self.emit(il, "streams_in", a.res, hd)?;
            self.emit(il, "hc_mixed_attn", a.cur, ne)?;
            match &b.mixer {
                DevMixer::Gdn(g) => self.gdn(il, g)?,
                DevMixer::Attn(at) => self.attn(il, at)?,
            }
            self.emit(il, "attn_out", a.out, ne)?;
            add = Some(Q4Add { out: Q4Out::Plain(a.out), inj: a.inj[turn] });
            turn ^= 1;
            self.mix(&b.hc_ffn, add, a.inj[turn])?;
            self.emit(il, "hc_mixed_ffn", a.cur, ne)?;
            add = Some(self.moe(il, &b.moe, a.inj[turn])?);
            turn ^= 1;
        }
        self.mix(&w.hc_head, add, a.inj[turn])?;
        // the head mixer applied the last block's combine to the streams
        self.emit(w.blocks.len() - 1, "streams_out", a.res, hd)?;
        if let Some(cap) = self.capture.as_mut() {
            cap.maybe_record_nextn(self.be, a.res, self.n, hd)?;
        }
        Ok(())
    }

    /// Logits of rows `rows` of `a.cur`: for each, `k` = at least the `k`
    /// best (0 = all of them).
    pub fn head(&mut self, rows: &[(usize, usize)]) -> Result<Vec<Logits>, String> {
        let (hp, a, w) = (self.hp, self.a, self.w);
        let (ne, nv) = (hp.n_embd, hp.n_vocab);
        let l = rows.len();
        if l == 0 {
            return Ok(Vec::new());
        }
        if l > a.logit_rows {
            return Err(format!("qwen4 batch: {l} rows want logits, at most {}", a.logit_rows));
        }
        let head_src = if rows.iter().enumerate().all(|(i, &(r, _))| r == i) {
            a.cur
        } else {
            for (i, &(r, _)) in rows.iter().enumerate() {
                self.be.copy(a.cur.add_f32(r * ne), a.head_in.add_f32(i * ne), ne * 4).map_err(dev)?;
            }
            a.head_in
        };
        self.be.linear_q(&w.output, head_src, a.logits, l).map_err(dev)?;
        self.tick("head: output linear")?;
        let out = if l > 1 && rows.iter().all(|&(_, k)| k > 0 && k < nv) {
            let k = rows.iter().map(|&(_, k)| k).max().unwrap_or(1);
            self.be.top_candidates_rows(a.logits, nv, k, l).map(|v| v.into_iter().map(Logits::Sparse).collect()).map_err(dev)
        } else {
            rows.iter()
                .enumerate()
                .map(|(i, &(_, k))| {
                    let v = a.logits.add_f32(i * nv);
                    if k == 0 || k >= nv {
                        self.be.download_f32(v, nv).map(Logits::Dense).map_err(dev)
                    } else {
                        self.be.top_candidates(v, nv, k).map(Logits::Sparse).map_err(dev)
                    }
                })
                .collect()
        };
        self.tick("head: read logits")?;
        out
    }
}

fn spec_replay_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DECODRS_Q4_SPEC_REPLAY").is_ok_and(|v| v == "0"))
}
