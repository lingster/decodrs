//! Built-in Qwen4 NextN / Multi-Token Prediction (MTP, `blk.{n_layer}.*`) drafter.
//!
//! Architecture (matching upstream `llama.cpp` `qwen4exp::graph_mtp`):
//! - Reads the trunk's wide residual `h` (`[n_rows, hc * n_embd]`) right before `output_hc`,
//!   and the shifted token embedding `e = token_embd[tok]` (`[n_rows, n_embd]`).
//! - `h_norm = rms_norm(h, blk.N.nextn.hnorm, eps)` (one RMS over all `hc * n_embd` dims),
//!   `e_norm = rms_norm(e, blk.N.nextn.enorm, eps)` (broadcast across `hc` streams).
//! - Per stream `s in 0..hc`: `res_hc[s] = eh_proj @ [e_norm ; h_norm[s]]`.
//! - Runs one standard Qwen4 QSA attention + MoE block (`blk.N`) with its own 1-layer
//!   paged KV + indexer cache, then `blk.N.nextn.hc_head_*` and the shared target `lm_head`.
//! - Saves the updated wide residual `res_hc` (`[hc * n_embd]`) to feed the next
//!   autoregressive draft step (`n_max >= 2`).

pub mod session;

use decodrs_api::Logits;
use decodrs_gpu::q4::{DFlashCapFeat, DFlashRmsNorm, Q4Add, Q4Out, Qwen4Ops};
use decodrs_gpu::{Buf, QMat, View};

use super::batch::layout::Q4Layout;
use super::batch::memory::{dev, PassSeq, Pool, RowTable};
use super::batch::pass::Pass;
use super::batch::weights::{DevMixer, DevWeights};
use super::batch::Qwen4Batch;
use super::hparams::Qwen4Hparams;
use super::weights::MtpWeights;

/// GPU-resident built-in Qwen4 MTP block (`blk.{n_layer}.*`), its 1-layer QSA KV
/// pool, and pre-allocated on-device scratch buffers. Reuses the target's `Arena`,
/// `lm_head`, `rope` table, and host `token_embd` with zero duplicate VRAM.
pub struct MtpDevice {
    pub hp: Qwen4Hparams,
    pub lay: Q4Layout,
    pub pool: Pool,
    pub w: DevWeights,
    meta: Buf,
    enorm: Buf,
    hnorm: Buf,
    eh_proj: QMat,
    // Pre-allocated scratch buffers
    e_buf: Buf,
    e_norm: Buf,
    h_norm: Buf,
    eh_in: Buf,
    pub h_in: Buf,
    pub pending_h: Buf,
    pub h_step: Buf,
    pub zeros_h: Buf,
    /// Host staging buffer for decoded token embeddings.
    e_host: Vec<f32>,
    /// Logical page ids allocated in `pool` for sequence 0.
    pages: Vec<u32>,
    next_page_id: u32,
    /// Total VRAM bytes occupied by MTP weights + KV pool + scratch.
    pub bytes: usize,
    pub weight_bytes: usize,
    pub kv_bytes: usize,
}

impl MtpDevice {
    /// Build a 1-layer [`Qwen4Hparams`] describing the MTP QSA block.
    pub fn mtp_hparams(hp: &Qwen4Hparams) -> Qwen4Hparams {
        let mut m = hp.clone();
        m.n_layer = 1;
        m.recurrent = vec![false];
        m.compress = vec![hp.mtp_compress];
        m.ple = None;
        m
    }

    /// Estimate the VRAM bytes needed for the MTP 1-layer KV pool at `n_ctx`.
    pub fn kv_budget_bytes(hp: &Qwen4Hparams, n_ctx: usize, page_rows: usize, kv_q4: bool) -> usize {
        let mhp = Self::mtp_hparams(hp);
        let kv = if kv_q4 {
            page_rows * mhp.n_head_kv * decodrs_gpu::q4::Q4_KV_HEAD_BYTES
        } else {
            page_rows * mhp.n_head_kv * mhp.head_dim * 2
        };
        let r = mhp.compress[0];
        let idx = if r > 0 {
            page_rows * mhp.idx_head_dim * 2 + (page_rows / r) * mhp.idx_head_dim * 2
        } else {
            0
        };
        let unit_bytes = (kv * 2 + idx).max(256).next_multiple_of(256);
        // pages covering n_ctx + 1 unused state slot + 1 spare page
        (n_ctx.div_ceil(page_rows) + 2) * unit_bytes
    }

    /// Load and upload `blk.{n_layer}.*` onto `target`'s backend (last part on 2-card split).
    pub fn upload<B: Qwen4Ops>(target: &mut Qwen4Batch<B>, expert_cache_slots: Option<usize>) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let hp_tgt = target.hparams().clone();
        let mhp = Self::mtp_hparams(&hp_tgt);
        let lay_tgt = target.layout().clone();
        let last_part = lay_tgt.parts - 1;
        let max_rows = lay_tgt.max_rows;
        let ne = mhp.n_embd;
        let hc = mhp.hc;
        let hd = mhp.hc_dim();

        let kv_budget = Self::kv_budget_bytes(&hp_tgt, lay_tgt.n_ctx, lay_tgt.page_rows, lay_tgt.kv_q4);
        let lay = Q4Layout::new_with_kv(&mhp, 1, lay_tgt.n_ctx, lay_tgt.page_rows, max_rows, max_rows, 1, kv_budget, lay_tgt.kv_q4)?;

        let (be, model, _arena, tgt_w) = target.mtp_parts();
        let mtp_w = MtpWeights::load(model.shards(), &hp_tgt)
            .map_err(|e| format!("qwen4 mtp: failed to load blk.{} weights: {e}", hp_tgt.n_layer))?
            .ok_or_else(|| "qwen4 mtp: GGUF has no built-in NextN/MTP layer".to_string())?;
        let output = tgt_w.output;
        let rope = tgt_w.rope[last_part];

        let (w, enorm, hnorm, eh_proj, weight_bytes) = DevWeights::upload_mtp(be, &mhp, &mtp_w, last_part, output, rope, expert_cache_slots)?;

        let pool = Pool::new_on_part(be, &lay, last_part)?;
        let kv_bytes = lay.budget_bytes();
        be.place_hint(last_part, 2).map_err(dev)?;
        let meta = be.q4_alloc_placed(lay.meta_words() * 4).map_err(dev)?;
        let mut scratch_bytes = lay.meta_words() * 4;
        let mut alloc_f32 = |be: &mut B, n: usize| -> Result<Buf, String> {
            let b = (n * 4).max(16);
            scratch_bytes += b;
            be.q4_alloc_placed(b).map_err(dev)
        };
        let e_buf = alloc_f32(be, max_rows * ne)?;
        let e_norm = alloc_f32(be, max_rows * ne)?;
        let h_norm = alloc_f32(be, max_rows * hd)?;
        let eh_in = alloc_f32(be, max_rows * hc * 2 * ne)?;
        let h_in = alloc_f32(be, max_rows * hd)?;
        let pending_h = alloc_f32(be, hd)?;
        let h_step = alloc_f32(be, hd)?;
        let zeros_h = alloc_f32(be, hd)?;
        be.zero(zeros_h.into(), hd * 4).map_err(dev)?;

        let bytes = weight_bytes + kv_bytes + scratch_bytes;
        eprintln!(
            "qwen4 mtp: blk.{} uploaded in {:.2} s (weights {:.1} MiB, KV pool {:.1} MiB for {} ctx, total {:.1} MiB)",
            hp_tgt.n_layer,
            t0.elapsed().as_secs_f64(),
            weight_bytes as f64 / (1u64 << 20) as f64,
            kv_bytes as f64 / (1u64 << 20) as f64,
            lay.n_ctx,
            bytes as f64 / (1u64 << 20) as f64,
        );

        Ok(Self {
            hp: mhp,
            lay,
            pool,
            w,
            meta,
            enorm,
            hnorm,
            eh_proj,
            e_buf,
            e_norm,
            h_norm,
            eh_in,
            h_in,
            pending_h,
            h_step,
            zeros_h,
            e_host: vec![0.0; max_rows * ne],
            pages: Vec::new(),
            next_page_id: 0,
            bytes,
            weight_bytes,
            kv_bytes,
        })
    }

    /// Release all pages for sequence 0 (keeps prefix pages if `keep` is provided).
    pub fn reset_pages(&mut self, keep: Option<&[u32]>) {
        let drop_ids: Vec<u32> = match keep {
            Some(k) => self.pages.iter().copied().filter(|p| !k.contains(p)).collect(),
            None => self.pages.clone(),
        };
        self.pool.release(&drop_ids, &[]);
        self.pages.clear();
        if let Some(k) = keep {
            self.pages.extend_from_slice(k);
        }
    }

    /// Snapshot current page ids (prefix-pure) for multi-turn caching.
    pub fn pages_snapshot(&self) -> Vec<u32> {
        self.pages.clone()
    }

    /// Release pages from a dropped prefix cache that are not currently live.
    pub fn release_cached_pages(&mut self, cached: &[u32]) {
        let drop_ids: Vec<u32> = cached.iter().copied().filter(|p| !self.pages.contains(p)).collect();
        self.pool.release(&drop_ids, &[]);
    }

    fn ensure_pages(&mut self, end_pos: usize) -> Result<Vec<u32>, String> {
        let need = end_pos.div_ceil(self.lay.page_rows);
        while self.pages.len() < need {
            let pid = self.next_page_id;
            self.next_page_id = self.next_page_id.wrapping_add(1);
            self.pages.push(pid);
        }
        self.pages[..need].iter().map(|&p| self.pool.page(p)).collect()
    }

    /// Run `tokens.len()` rows at positions `pos0 .. pos0 + tokens.len()` through `blk.{n_layer}`
    /// paired with device hidden states `h_src` (`[n_rows, hc * n_embd]`).
    ///
    /// When `want_logits` is true, copies the last row's post-block wide residual (`[hc_dim]`)
    /// into `self.h_step` (for the next autoregressive draft step) and computes logits for the
    /// last row via the shared target `lm_head`.
    pub fn run_rows<B: Qwen4Ops>(
        &mut self,
        target: &mut Qwen4Batch<B>,
        pos0: usize,
        tokens: &[u32],
        h_src: View,
        want_logits: bool,
        top_k: usize,
    ) -> Result<Option<Logits>, String> {
        let n = tokens.len();
        if n == 0 {
            return Ok(None);
        }
        if n > self.lay.max_rows {
            return Err(format!("qwen4 mtp: {n} rows exceeds max_rows {}", self.lay.max_rows));
        }
        let (ne, hc, hd, eps) = (self.hp.n_embd, self.hp.hc, self.hp.hc_dim(), self.hp.eps);
        let page_units = self.ensure_pages(pos0 + n)?;
        let slot = self.pool.slot(0)?;

        let (be, model, arena, _tgt_w) = target.mtp_parts();

        // 1. Decode token embeddings on host and upload [n, ne].
        let emb_mat = &model.weights().token_embd;
        let host_slice = &mut self.e_host[..n * ne];
        for (i, &tok) in tokens.iter().enumerate() {
            emb_mat.decode_row(tok as usize, &mut host_slice[i * ne..(i + 1) * ne]);
        }
        be.upload_f32(self.e_buf.into(), host_slice).map_err(dev)?;

        // Pause CUDA-graph replay during MTP block execution so target's graphs stay intact.
        be.q4_begin_pass(usize::MAX).map_err(dev)?;

        // 2. RMSNorm(e) over n_embd and RMSNorm(h) over hc * n_embd (one RMS over all streams).
        be.dflash_rms_norm(&DFlashRmsNorm { x: self.e_buf.into(), res: None, w: self.enorm.into(), out: self.e_norm.into(), rows: n, h: ne, eps })
            .map_err(dev)?;
        be.dflash_rms_norm(&DFlashRmsNorm { x: h_src, res: None, w: self.hnorm.into(), out: self.h_norm.into(), rows: n, h: hd, eps })
            .map_err(dev)?;

        // 3. Assemble eh_in[r * hc + s] = [e_norm[r] (ne) ; h_norm[r, s] (ne)] -> [n * hc, 2 * ne].
        for s in 0..hc {
            be.dflash_cap_feat(&DFlashCapFeat { src: self.e_norm.into(), dst: self.eh_in.into(), rows: n, width: ne, n_feat: 2 * hc, feat_idx: 2 * s })
                .map_err(dev)?;
        }
        be.dflash_cap_feat(&DFlashCapFeat { src: self.h_norm.into(), dst: self.eh_in.into(), rows: n * hc, width: ne, n_feat: 2, feat_idx: 1 })
            .map_err(dev)?;

        // 4. eh_proj: [n * hc, 2 * ne] -> [n * hc, ne] == [n, hc_dim] directly in arena.res.
        be.linear_q(&self.eh_proj, self.eh_in.into(), arena.res, n * hc).map_err(dev)?;

        // 5. Run the single QSA attention + MoE block + nextn.hc_head via Pass.
        let seqs = [PassSeq { pos: pos0, n_rows: n, pages: page_units, slot }];
        let table = RowTable::upload(be, &self.lay, self.meta, &seqs)?;
        let mut pass = Pass {
            be,
            hp: &self.hp,
            lay: &self.lay,
            w: &self.w,
            a: arena,
            t: &table,
            pool: &self.pool,
            n,
            prof: None,
            trace: None,
            want: None,
            capture: None,
            rollback: None,
        };
        let b = &self.w.blocks[0];
        pass.mix(&b.hc_attn, None, arena.inj[0])?;
        let DevMixer::Attn(ref at) = b.mixer else {
            return Err("qwen4 mtp: expected QSA attention block".into());
        };
        pass.attn(0, at)?;
        let attn_add = Some(Q4Add { out: Q4Out::Plain(arena.out), inj: arena.inj[0] });
        pass.mix(&b.hc_ffn, attn_add, arena.inj[1])?;
        let moe_add = Some(pass.moe(0, &b.moe, arena.inj[1])?);
        pass.mix(&self.w.hc_head, moe_add, arena.inj[0])?;

        if !want_logits {
            return Ok(None);
        }
        // Save last row's post-block wide residual (updated in place by hc_head) for the next draft step.
        pass.be.copy(arena.res.add_f32((n - 1) * hd), self.h_step.into(), hd * 4).map_err(dev)?;
        let mut out = pass.head(&[(n - 1, top_k)])?;
        Ok(out.pop())
    }
}
