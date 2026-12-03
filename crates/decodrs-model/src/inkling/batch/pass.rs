//! The layer schedule of one pass over all its rows (spec 5): embedding,
//! prelude, the looped core with its messages, coda, and the output head
//! for the rows that want logits.

use decodrs_api::Logits;
use decodrs_gpu::ink::InklingOps;
use decodrs_gpu::{Buf, NormKind, View};

use super::super::hparams::InklingHparams;
use super::arena::Arena;
use super::layout::InkLayout;
use super::memory::{dev, RowTable};
use super::weights::DevWeights;

/// What one pass works with.
pub struct Pass<'a, B: InklingOps> {
    pub be: &'a mut B,
    pub hp: &'a InklingHparams,
    pub lay: &'a InkLayout,
    pub w: &'a DevWeights,
    pub a: &'a Arena,
    pub t: &'a RowTable,
    pub pool: Buf,
    /// Rows in the pass.
    pub n: usize,
    /// Called with intermediate activations (debugging; costs a download
    /// each): see [`Tracer`].
    pub trace: Option<&'a mut Tracer>,
    /// Time every op (a device sync after each): see [`Prof`].
    pub prof: Option<&'a mut Prof>,
}

/// Seconds and calls per op name, accumulated over the profiled passes.
#[derive(Default)]
pub struct Prof {
    pub ops: std::collections::BTreeMap<&'static str, (f64, usize)>,
    last: Option<std::time::Instant>,
}

/// A trace hook: `(cache slot, name, [R][width])`, names as the CPU
/// reference's trace: `attn_norm`, `Qcur`, `Rcur`, `ffn_inp`, `ffn_moe_topk`,
/// `ffn_moe_weights_scaled`, `l_out`.
pub type Tracer = dyn FnMut(usize, &'static str, &[f32]) + Send;

impl<B: InklingOps> Pass<'_, B> {
    fn visit(&mut self, il: usize, pass: usize, cur: View, blocks: &mut Vec<View>, lp: Option<&super::weights::DevLoop>, in_use: &[View]) -> Result<View, String> {
        let slot = self.hp.slot_of(il, pass);
        let out = self.layer(il, slot, cur, blocks, lp, in_use)?;
        self.emit(slot, "l_out", out, self.hp.n_embd)?;
        Ok(out)
    }

    /// With profiling on: wait for the device and charge the time since the
    /// previous tick to `name`.
    pub fn tick(&mut self, name: &'static str) -> Result<(), String> {
        if let Some(p) = self.prof.as_mut() {
            self.be.sync().map_err(dev)?;
            let now = std::time::Instant::now();
            let e = p.ops.entry(name).or_default();
            e.0 += p.last.map_or(0.0, |t| (now - t).as_secs_f64());
            e.1 += 1;
            p.last = Some(now);
        }
        Ok(())
    }

    /// Hand `[R][width]` at `v` to the trace hook, if any.
    pub fn emit(&mut self, slot: usize, name: &'static str, v: View, width: usize) -> Result<(), String> {
        if let Some(t) = self.trace.as_mut() {
            let data = self.be.download_f32(v, self.n * width).map_err(dev)?;
            t(slot, name, &data);
        }
        Ok(())
    }

    /// Run `tokens` (all rows, in row order) through the network; leaves the
    /// final-normed hidden states in `a.h`.
    pub fn run(&mut self, tokens: &[u32]) -> Result<(), String> {
        let (hp, a, w) = (self.hp, self.a, self.w);
        let (ne, eps) = (hp.n_embd, hp.f_norm_rms_eps);
        let (start, end) = (hp.loop_start, hp.loop_end);
        let x = a.streams[0];
        if let Some(p) = self.prof.as_mut() {
            self.be.sync().map_err(dev)?;
            p.last = Some(std::time::Instant::now());
        }
        self.be.embed_q(&w.tok_embd, tokens, a.emb).map_err(dev)?;
        self.be.norm(NormKind::Rms, a.emb, ne, x, self.n, ne, Some(w.tok_norm.into()), eps).map_err(dev)?;
        self.tick("embed")?;
        let mut cur = x;
        let mut blocks: Vec<View> = Vec::new();
        for il in 0..start {
            cur = self.visit(il, 0, cur, &mut blocks, None, &[])?;
        }
        let (prelude, prelude_blocks) = (cur, blocks.clone());
        let mut bank: Vec<View> = Vec::new();
        let mut bank_out = prelude;
        for pass in 0..hp.n_passes {
            if pass > 0 {
                bank = blocks[prelude_blocks.len() + 1..].to_vec();
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            for il in start..end {
                let mut in_use: Vec<View> = prelude_blocks.iter().chain(&bank).copied().collect();
                in_use.extend([cur, prelude, bank_out]);
                let lp = (pass > 0).then(|| &w.loops[il - start]);
                if let Some(lp) = lp {
                    let states = Self::states(&bank, bank_out);
                    self.mix(&states, lp.msg_query.into(), 4, a.msg, None)?;
                    self.tick("mix (loop message)")?;
                }
                cur = self.visit(il, pass, cur, &mut blocks, lp, &in_use)?;
            }
        }
        for il in end..hp.n_layer {
            cur = self.visit(il, 0, cur, &mut blocks, None, &[])?;
        }
        let states = Self::states(&blocks, cur);
        self.mix(&states, w.output_res_query.into(), 1, a.h, Some(&[w.output_norm.into()]))?;
        self.tick("mix (output)")
    }

    /// Logits of rows `rows` of `a.h`: for each, `Some(k)` = at least the `k`
    /// best (0 = all of them).
    pub fn head(&mut self, rows: &[(usize, usize)]) -> Result<Vec<Logits>, String> {
        let (hp, a, w) = (self.hp, self.a, self.w);
        let (ne, nv, np) = (hp.n_embd, hp.n_vocab, hp.n_vocab_padded);
        let l = rows.len();
        if l == 0 {
            return Ok(Vec::new());
        }
        if l > a.logit_rows {
            return Err(format!("inkling batch: {l} rows want logits, at most {}", a.logit_rows));
        }
        for (i, &(r, _)) in rows.iter().enumerate() {
            self.be.copy(a.h.add_f32(r * ne), a.head_in.add_f32(i * ne), ne * 4).map_err(dev)?;
        }
        self.tick("head: gather rows")?;
        self.be.linear_q(&w.output, a.head_in, a.logits_pad, l).map_err(dev)?;
        self.tick("head: output linear")?;
        let cap = hp.f_final_logit_softcapping;
        if cap != 0.0 {
            self.be.ink_softcap(a.logits_pad, np, a.logits, l, nv, cap).map_err(dev)?;
        } else {
            for i in 0..l {
                self.be.copy(a.logits_pad.add_f32(i * np), a.logits.add_f32(i * nv), nv * 4).map_err(dev)?;
            }
        }
        self.tick("head: softcap")?;
        let out = rows
            .iter()
            .enumerate()
            .map(|(i, &(_, k))| {
                let v = a.logits.add_f32(i * nv);
                if k == 0 || k >= nv {
                    self.be.download_f32(v, nv).map(Logits::Dense).map_err(dev)
                } else {
                    self.be.top_candidates(v, nv, k).map(Logits::Sparse).map_err(dev)
                }
            })
            .collect();
        self.tick("head: read logits")?;
        out
    }
}
