//! Auxiliary hidden-state capture and O(1) recurrent-state verify/rollback
//! hooks for DFlash2 speculative decoding on [`Qwen4Batch`].

use decodrs_api::Logits;
use decodrs_gpu::q4::{DFlashCapFeat, Q4Add, Q4Gdn, Q4Out, Q4Ple, Qwen4Ops};
use decodrs_gpu::{Buf, QMat, View};

use super::super::hparams::Qwen4Hparams;
use super::layout::BlockPlace;
use super::memory::{dev, PassSeq, RowTable};
use super::pass::Pass;
use super::weights::DevMixer;
use super::{Q4Entry, Qwen4Batch};

/// Captures `a.cur` (`hc_mixed_attn`, `[n_rows, n_embd]`) at specified block indices
/// into a contiguous `[n_rows, n_feat * n_embd]` device buffer, OR captures the final
/// wide residual `a.res` (`[n_rows, hc * n_embd]`, `t_h_nextn`) for built-in MTP.
pub struct PassCapture {
    /// Block indices to capture (for DFlash2: `[target_layer_id + 1]`; empty for MTP).
    pub layers: Vec<usize>,
    /// When true, capture the final pre-head wide residual `a.res` (`[n_rows, hc_dim]`)
    /// after block `n_layer - 1`'s MoE combine (`hc_head` updates `a.res` in place).
    pub capture_h_nextn: bool,
    /// Output buffer of at least `max_rows * layers.len() * n_embd` (DFlash2) or
    /// `max_rows * hc_dim` (MTP) f32s.
    pub buf: Buf,
}

impl PassCapture {
    pub fn maybe_record<B: Qwen4Ops>(&mut self, be: &mut B, il: usize, cur: View, n_rows: usize, ne: usize) -> Result<(), String> {
        let Some(k) = self.layers.iter().position(|&l| l == il) else {
            return Ok(());
        };
        let nf = self.layers.len();
        be.dflash_cap_feat(&DFlashCapFeat { src: cur, dst: self.buf.into(), rows: n_rows, width: ne, n_feat: nf, feat_idx: k }).map_err(dev)
    }

    pub fn maybe_record_nextn<B: Qwen4Ops>(&mut self, be: &mut B, res: View, n_rows: usize, hd: usize) -> Result<(), String> {
        if !self.capture_h_nextn {
            return Ok(());
        }
        be.dflash_cap_feat(&DFlashCapFeat { src: res, dst: self.buf.into(), rows: n_rows, width: hd, n_feat: 1, feat_idx: 0 }).map_err(dev)
    }
}

/// Saved pre-PLE and pre-GDN inputs during a `K`-row verify pass so rolling back
/// from `K` rows to `m < K` rows restores `backup_slot` and replays only PLE + GDN
/// for `m` rows (~0.6 ms total, bit-identical to never having run rows `m..K`).
pub struct PassRollback {
    pub max_k: usize,
    // PLE saved inputs (only populated if model has PLE)
    pub has_ple: bool,
    pub ple_had_moe_add: bool,
    pub ple_res: Buf,
    pub ple_key: Buf,
    pub ple_value: Buf,
    pub ple_inj: Buf,
    pub ple_src: Buf,
    pub ple_wts: Buf,
    pub ple_shared: Buf,
    pub ple_sgate: Buf,
    // Per GDN layer saved inputs, indexed by gdn_idx (0..n_gdn)
    pub gdn_block_to_idx: Vec<Option<usize>>,
    pub gdn_qkv: Vec<Buf>,
    pub gdn_alpha: Vec<Buf>,
    pub gdn_beta: Vec<Buf>,
    pub gdn_z: Vec<Buf>,
}

impl PassRollback {
    pub fn new<B: Qwen4Ops>(be: &mut B, hp: &Qwen4Hparams, max_k: usize) -> Result<Self, String> {
        let alloc_f32 = |be: &mut B, n: usize| -> Result<Buf, String> { be.alloc((n * 4).max(16)).map_err(dev) };
        let (ne, hd, k) = (hp.n_embd, hp.hc_dim(), hp.n_expert_used);
        let has_ple = hp.ple.is_some();
        let ple_res = alloc_f32(be, if has_ple { max_k * hd } else { 1 })?;
        let ple_key = alloc_f32(be, if has_ple { max_k * hd } else { 1 })?;
        let ple_value = alloc_f32(be, if has_ple { max_k * ne } else { 1 })?;
        let ple_inj = alloc_f32(be, if has_ple { max_k * hp.hc } else { 1 })?;
        let ple_src = alloc_f32(be, if has_ple { max_k * k * ne } else { 1 })?;
        let ple_wts = alloc_f32(be, if has_ple { max_k * k } else { 1 })?;
        let ple_shared = alloc_f32(be, if has_ple { max_k * ne } else { 1 })?;
        let ple_sgate = alloc_f32(be, if has_ple { max_k } else { 1 })?;

        let c = hp.gdn_conv_dim();
        let nv = hp.gdn_v_heads();
        let d_in = nv * hp.gdn_head_dim();
        let mut gdn_block_to_idx = vec![None; hp.n_layer];
        let (mut gdn_qkv, mut gdn_alpha, mut gdn_beta, mut gdn_z) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (il, &rec) in hp.recurrent.iter().enumerate() {
            if rec {
                gdn_block_to_idx[il] = Some(gdn_qkv.len());
                gdn_qkv.push(alloc_f32(be, max_k * c)?);
                gdn_alpha.push(alloc_f32(be, max_k * nv)?);
                gdn_beta.push(alloc_f32(be, max_k * nv)?);
                gdn_z.push(alloc_f32(be, max_k * d_in)?);
            }
        }
        Ok(Self {
            max_k,
            has_ple,
            ple_had_moe_add: false,
            ple_res,
            ple_key,
            ple_value,
            ple_inj,
            ple_src,
            ple_wts,
            ple_shared,
            ple_sgate,
            gdn_block_to_idx,
            gdn_qkv,
            gdn_alpha,
            gdn_beta,
            gdn_z,
        })
    }

    /// Save pre-PLE streams and pending combine inputs using graph-safe `dflash_cap_feat`
    /// (`ple_key` and `ple_value` are already written directly into `rb` by `Pass::ple`).
    pub fn record_ple_state<B: Qwen4Ops>(&mut self, be: &mut B, op: &Q4Ple, hp: &Qwen4Hparams) -> Result<(), String> {
        let n = op.rows.n_rows;
        debug_assert!(n <= self.max_k);
        let (ne, hd) = (hp.n_embd, hp.hc_dim());
        let copy_f32 = |be: &mut B, src: View, dst: Buf, count: usize| -> Result<(), String> {
            be.dflash_cap_feat(&DFlashCapFeat { src, dst: dst.into(), rows: 1, width: count, n_feat: 1, feat_idx: 0 }).map_err(dev)
        };
        copy_f32(be, op.res, self.ple_res, n * hd)?;
        self.ple_had_moe_add = false;
        if let Some(add) = &op.add {
            copy_f32(be, add.inj, self.ple_inj, n * hp.hc)?;
            match add.out {
                Q4Out::Moe { src, wts, k, shared, sgate } => {
                    self.ple_had_moe_add = true;
                    copy_f32(be, src, self.ple_src, n * k * ne)?;
                    copy_f32(be, wts, self.ple_wts, n * k)?;
                    copy_f32(be, shared, self.ple_shared, n * ne)?;
                    copy_f32(be, sgate, self.ple_sgate, n)?;
                }
                Q4Out::Plain(v) => {
                    copy_f32(be, v, self.ple_shared, n * ne)?;
                }
            }
        }
        Ok(())
    }
}

/// Snapshot metadata returned by [`Qwen4Batch::eval_verify`] so the caller can
/// commit any prefix `m` in `1..=tokens.len()`.
pub struct VerifyHandle {
    pub seq: u32,
    pub backup_slot: u32,
    pub orig_pos: usize,
    pub orig_recent: Vec<u32>,
    pub tokens: Vec<u32>,
    pub pages: Vec<u32>,
}

impl<B: Qwen4Ops> Qwen4Batch<B> {
    /// Access the target model's host data (`token_embd`, hparams).
    pub fn model(&self) -> &super::super::Qwen4Model {
        &self.model
    }

    /// Access the device output head (`lm_head`) so DFlash2 can share it with zero duplicate VRAM.
    pub fn output_head(&self) -> &QMat {
        &self.w.output
    }

    /// Evaluate a single sequence's tokens while capturing aux hidden states into `cap.buf`.
    /// Returns logits for the last token if `logits` is `Some(k)`.
    pub fn eval_capture(&mut self, entry: Q4Entry, cap: &mut PassCapture) -> Result<Option<Logits>, String> {
        let entries = [entry];
        self.check(&entries)?;
        let slot = self.pool.slot(self.seqs[&entry.seq].slot)?;
        let n_pages = (entry.pos + entry.tokens.len()).div_ceil(self.lay.page_rows);
        let pages = entry.pages[..n_pages].iter().map(|&p| self.pool.page(p)).collect::<Result<Vec<_>, _>>()?;
        let seqs = [PassSeq { pos: entry.pos, n_rows: entry.tokens.len(), pages, slot }];
        let (res0, emb) = self.host_rows(&entries);
        let table = RowTable::upload(&mut self.be, &self.lay, self.meta, &seqs)?;
        let n = entry.tokens.len();
        let want: Vec<(usize, usize)> = entry.logits.map(|k| vec![(n - 1, k)]).unwrap_or_default();
        let hp = self.model.hparams();
        let mut pass = Pass {
            be: &mut self.be,
            hp,
            lay: &self.lay,
            w: &self.w,
            a: &self.arena,
            t: &table,
            pool: &self.pool,
            n,
            prof: self.prof.as_mut(),
            trace: self.trace.as_deref_mut(),
            want: self.want.as_deref(),
            capture: Some(cap),
            rollback: None,
        };
        pass.run(&res0, emb.as_deref())?;
        let mut out = pass.head(&want)?;
        self.advance(entry.seq, entry.tokens);
        Ok(out.pop())
    }

    /// Speculative verify pass: backs up `seq`'s state to `backup_slot`, evaluates
    /// `tokens` (`K <= rb.max_k`) while capturing aux hidden states into `cap.buf` and
    /// saving pre-PLE/pre-GDN inputs into `rb`, and returns logits for EVERY row `0..K`.
    /// Call [`Self::commit_verify`] afterwards with the accepted prefix length `m` (`1..=K`).
    pub fn eval_verify(
        &mut self,
        seq: u32,
        backup_slot: u32,
        pos: usize,
        tokens: &[u32],
        pages: &[u32],
        top_k: usize,
        cap: &mut PassCapture,
        rb: &mut PassRollback,
    ) -> Result<(Vec<Logits>, VerifyHandle), String> {
        let k_rows = tokens.len();
        if k_rows == 0 || k_rows > rb.max_k || k_rows > self.arena.logit_rows {
            return Err(format!("eval_verify: {k_rows} rows exceeds max_k {} / logit_rows {}", rb.max_k, self.arena.logit_rows));
        }
        // Save pre-verify state into backup_slot
        self.save_state(seq, backup_slot)?;
        let orig_recent = self.seqs[&seq].recent.clone();

        let entry = Q4Entry { seq, pos, tokens, pages, logits: Some(top_k) };
        let entries = [entry];
        self.check(&entries)?;
        let slot = self.pool.slot(self.seqs[&seq].slot)?;
        let n_pages = (pos + k_rows).div_ceil(self.lay.page_rows);
        let page_units = pages[..n_pages].iter().map(|&p| self.pool.page(p)).collect::<Result<Vec<_>, _>>()?;
        let seqs = [PassSeq { pos, n_rows: k_rows, pages: page_units, slot }];
        let (res0, emb) = self.host_rows(&entries);
        let table = RowTable::upload(&mut self.be, &self.lay, self.meta, &seqs)?;
        let want: Vec<(usize, usize)> = (0..k_rows).map(|r| (r, top_k)).collect();
        let hp = self.model.hparams();
        let mut pass = Pass {
            be: &mut self.be,
            hp,
            lay: &self.lay,
            w: &self.w,
            a: &self.arena,
            t: &table,
            pool: &self.pool,
            n: k_rows,
            prof: self.prof.as_mut(),
            trace: self.trace.as_deref_mut(),
            want: self.want.as_deref(),
            capture: Some(cap),
            rollback: Some(rb),
        };
        pass.run(&res0, emb.as_deref())?;
        let logits = pass.head(&want)?;
        self.advance(seq, tokens);
        let handle = VerifyHandle { seq, backup_slot, orig_pos: pos, orig_recent, tokens: tokens.to_vec(), pages: pages.to_vec() };
        Ok((logits, handle))
    }

    /// Commit `m` (`1..=handle.tokens.len()`) accepted tokens from [`Self::eval_verify`].
    /// When `m == handle.tokens.len()`, this is a zero-cost no-op; when `m < K`, it restores
    /// `backup_slot` and replays only PLE + 30 GDN recurrences for `m` rows (~0.6 ms).
    pub fn commit_verify(&mut self, h: VerifyHandle, m: usize, rb: &PassRollback) -> Result<(), String> {
        let k_rows = h.tokens.len();
        assert!(m >= 1 && m <= k_rows);
        if m == k_rows {
            return Ok(());
        }
        // Pause CUDA-graph replay during variable-m rollback
        self.be.q4_begin_pass(usize::MAX).map_err(dev)?;
        let live_slot_id = self.seqs[&h.seq].slot;
        let src = self.pool.slot(h.backup_slot)?;
        let dst = self.pool.slot(live_slot_id)?;
        self.pool.copy_units(&mut self.be, &self.lay, &src, &dst)?;

        let n_pages = (h.orig_pos + m).div_ceil(self.lay.page_rows);
        let page_units = h.pages[..n_pages].iter().map(|&p| self.pool.page(p)).collect::<Result<Vec<_>, _>>()?;
        let seqs = [PassSeq { pos: h.orig_pos, n_rows: m, pages: page_units, slot: dst }];
        let table = RowTable::upload(&mut self.be, &self.lay, self.meta, &seqs)?;
        // Replay PLE + 30 GDN rollback launches as one CUDA graph per accepted length m (1..=7)
        self.be.q4_begin_pass(m).map_err(dev)?;
        let hp = self.model.hparams();

        // Replay PLE conv state (if present) for rows 0..m
        if rb.has_ple {
            let ple_hp = hp.ple.as_ref().expect("ple hparams");
            let (part, u, off) = self.lay.ple_at.expect("ple placed");
            let p = self.w.blocks[ple_hp.layer].ple.as_ref().expect("ple weights");
            let add = if ple_hp.layer > 0 {
                let out = if rb.ple_had_moe_add {
                    Q4Out::Moe { src: rb.ple_src.into(), wts: rb.ple_wts.into(), k: hp.n_expert_used, shared: rb.ple_shared.into(), sgate: rb.ple_sgate.into() }
                } else {
                    Q4Out::Plain(rb.ple_shared.into())
                };
                Some(Q4Add { out, inj: rb.ple_inj.into() })
            } else {
                None
            };
            // Copy saved ple_res into arena.res inside the CUDA graph so q4_ple doesn't clobber rb.ple_res
            self.be.dflash_cap_feat(&DFlashCapFeat { src: rb.ple_res.into(), dst: self.arena.res, rows: 1, width: m * hp.hc_dim(), n_feat: 1, feat_idx: 0 }).map_err(dev)?;
            let op = Q4Ple {
                rows: &table.rows,
                key_raw: rb.ple_key.into(),
                value: rb.ple_value.into(),
                res: self.arena.res,
                add,
                norm_key: p.norm_key.into(),
                norm_query: p.norm_query.into(),
                norm_conv: p.norm_conv.into(),
                taps: p.taps.into(),
                hist: table.state(&self.lay, &self.pool, part, (u, off)),
                n: hp.n_embd,
                hc: hp.hc,
                n_conv: ple_hp.conv_kernel,
                dil: ple_hp.ngram_size,
                eps: hp.eps,
            };
            self.be.q4_ple(&op).map_err(dev)?;
        }

        // Replay all GDN layers' recurrent + conv state for rows 0..m
        for (il, b) in self.w.blocks.iter().enumerate() {
            if let DevMixer::Gdn(g) = &b.mixer {
                let idx = rb.gdn_block_to_idx[il].expect("gdn idx");
                let BlockPlace::Gdn { part, s_at, conv_at } = self.lay.blocks[il] else { unreachable!() };
                let op = Q4Gdn {
                    rows: &table.rows,
                    qkv: rb.gdn_qkv[idx].into(),
                    alpha: rb.gdn_alpha[idx].into(),
                    beta: rb.gdn_beta[idx].into(),
                    z: rb.gdn_z[idx].into(),
                    taps: g.taps.into(),
                    dt_bias: g.dt_bias.into(),
                    a: g.a.into(),
                    norm: g.norm.into(),
                    conv: table.state(&self.lay, &self.pool, part, conv_at),
                    state: table.state(&self.lay, &self.pool, part, s_at),
                    out: self.arena.o,
                    hk: hp.gdn_k_heads(),
                    hv: hp.gdn_v_heads(),
                    d: hp.gdn_head_dim(),
                    n_conv: hp.ssm_d_conv,
                    l2_eps: hp.eps,
                    eps: hp.eps,
                };
                self.be.q4_gdn(&op).map_err(dev)?;
            }
        }

        // Restore host sequence position & n-gram recent window to orig_pos + m
        let keep = hp.ple.as_ref().map_or(0, |p| p.ngram_size - 1);
        let s = self.seqs.get_mut(&h.seq).expect("seq open");
        s.pos = h.orig_pos + m;
        let mut rec = h.orig_recent;
        rec.extend_from_slice(&h.tokens[..m]);
        let drop = rec.len().saturating_sub(keep);
        rec.drain(..drop);
        s.recent = rec;
        Ok(())
    }
}
