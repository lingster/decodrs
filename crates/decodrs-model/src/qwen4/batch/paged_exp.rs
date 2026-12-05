//! Host-resident LRU **Paged Experts** for `qwen4exp` MoE layers.
//!
//! When `DECODRS_Q4_EXPERT_CACHE=<slots>` (with `k <= slots < n_expert`) is set,
//! only `slots` routed experts per layer live in VRAM while all `n_expert`
//! experts stay pre-packed in host RAM. On each layer's MoE call, routed expert
//! IDs are resolved against the per-layer LRU cache: hits stay on GPU, misses
//! evict the least-recently-used unpinned slot and DMA-upload the pre-packed
//! device-layout expert (`glu` + `down` + optional NVFP4 scale), then the
//! standard `linear_q_moe` kernel runs on the remapped cache slot IDs.
//!
//! Bit-identical to fully-resident execution; enables `Qwen4-35B-A3B-NVFP4`
//! (+ DFlash2) to run inside a 12–16 GB VRAM budget.

use std::cell::RefCell;

use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::{QMat, QMoe, View};
use rayon::prelude::*;

use super::memory::dev;
use super::weights::qfmt;
use crate::inkling::mat::Mat;

/// Read `DECODRS_Q4_EXPERT_CACHE=<slots>` (`0` or unset = all experts resident).
pub fn env_expert_cache_slots() -> Option<usize> {
    std::env::var("DECODRS_Q4_EXPERT_CACHE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&s| s > 0)
}

struct LruState {
    /// Global expert id -> resident cache slot (if currently on GPU).
    exp_to_slot: Vec<Option<u32>>,
    /// Cache slot -> global expert id currently stored in that slot.
    slot_to_exp: Vec<u32>,
    /// Monotonic access tick per slot (for LRU eviction).
    last_used: Vec<u64>,
    tick: u64,
    hits: u64,
    misses: u64,
}

/// Per-layer host-backed LRU cache of fused routed experts (`glu` + `down`).
pub struct PagedExperts {
    pub slots: usize,
    pub n_expert: usize,
    pub glu: QMat,
    pub down: QMat,
    /// Pre-packed host bytes for every expert `0..n_expert`, contiguous `[n_expert][glu_mat_bytes]`.
    host_glu: Vec<u8>,
    glu_mat_bytes: usize,
    /// Pre-packed host bytes for every expert `0..n_expert`, contiguous `[n_expert][down_mat_bytes]`.
    host_down: Vec<u8>,
    down_mat_bytes: usize,
    glu_scale: Option<Vec<f32>>,
    down_scale: Option<Vec<f32>>,
    lru: RefCell<LruState>,
    /// Device bytes occupied by this layer's cached slots.
    pub dev_bytes: usize,
}

impl PagedExperts {
    /// Build a paged expert cache of `slots` GPU slots for one MoE layer.
    /// Requires fused gate/up (`gate.ggml_type == up.ggml_type` and matching scales).
    #[allow(clippy::too_many_arguments)]
    pub fn build<B: Qwen4Ops>(
        be: &mut B,
        gate: &Mat,
        up: &Mat,
        down: &Mat,
        nff: usize,
        n_expert: usize,
        slots: usize,
        gate_scale: Option<&[f32]>,
        up_scale: Option<&[f32]>,
        down_scale: Option<&[f32]>,
    ) -> Result<Self, String> {
        let same_scale = match (gate_scale, up_scale) {
            (None, None) => true,
            (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            _ => false,
        };
        if gate.ggml_type() != up.ggml_type() || !same_scale {
            return Err("paged experts require matching gate/up format and scales".into());
        }
        let slots = slots.min(n_expert);
        let gfmt = qfmt(gate.ggml_type(), gate.name())?;
        let dfmt = qfmt(down.ggml_type(), down.name())?;
        let raw_g = gate.tensor_bytes();
        let raw_u = up.tensor_bytes();
        let raw_d = down.tensor_bytes();
        gate.verify_host_bytes(raw_g)?;
        up.verify_host_bytes(raw_u)?;
        down.verify_host_bytes(raw_d)?;

        let g_raw_mb = gfmt.mat_bytes(nff, gate.n_in, 1);
        let d_raw_mb = dfmt.mat_bytes(down.n_out, down.n_in, 1);

        // Pre-pack all experts in parallel on host into this backend's exact device layout.
        // Detect whether backend packs via `to_device` using expert 0.
        let sample_g = {
            let mut st = Vec::with_capacity(2 * g_raw_mb);
            st.extend_from_slice(&raw_g[..g_raw_mb]);
            st.extend_from_slice(&raw_u[..g_raw_mb]);
            be.pack_qmat_mat(gfmt, &st, 2 * nff, gate.n_in)
        };
        let glu_mat_bytes = sample_g.len();
        let sample_d = be.pack_qmat_mat(dfmt, &raw_d[..d_raw_mb], down.n_out, down.n_in);
        let down_mat_bytes = sample_d.len();
        let dev_packed = glu_mat_bytes != 2 * g_raw_mb || sample_g[..g_raw_mb.min(64)] != raw_g[..g_raw_mb.min(64)];

        let pack_one = |fmt: decodrs_gpu::qmat::QFmt, raw: &[u8], rows: usize, cols: usize| -> Vec<u8> {
            if dev_packed {
                decodrs_gpu::qmat::to_device(fmt, raw, rows, cols, 1)
            } else {
                raw.to_vec()
            }
        };

        let mut host_glu = vec![0u8; n_expert * glu_mat_bytes];
        host_glu.par_chunks_mut(glu_mat_bytes).enumerate().for_each(|(e, dst)| {
            let mut st = Vec::with_capacity(2 * g_raw_mb);
            st.extend_from_slice(&raw_g[e * g_raw_mb..(e + 1) * g_raw_mb]);
            st.extend_from_slice(&raw_u[e * g_raw_mb..(e + 1) * g_raw_mb]);
            let p = pack_one(gfmt, &st, 2 * nff, gate.n_in);
            dst.copy_from_slice(&p);
        });

        let mut host_down = vec![0u8; n_expert * down_mat_bytes];
        host_down.par_chunks_mut(down_mat_bytes).enumerate().for_each(|(e, dst)| {
            let p = pack_one(dfmt, &raw_d[e * d_raw_mb..(e + 1) * d_raw_mb], down.n_out, down.n_in);
            dst.copy_from_slice(&p);
        });

        // Initial GPU allocation holds only `slots` experts (pre-populated with 0..slots).
        let g_init_scale = gate_scale.map(|s| &s[..slots]);
        let d_init_scale = down_scale.map(|s| &s[..slots]);
        be.set_upload_label(gate.name());
        let glu = be
            .load_qmat_glu_scaled(gfmt, &raw_g[..slots * g_raw_mb], &raw_u[..slots * g_raw_mb], nff, gate.n_in, slots, g_init_scale)
            .map_err(|e| format!("{}: {}", gate.name(), dev(e)))?;
        be.set_upload_label(down.name());
        let down_q = be
            .load_qmat(dfmt, &raw_d[..slots * d_raw_mb], down.n_out, down.n_in, slots, d_init_scale)
            .map_err(|e| format!("{}: {}", down.name(), dev(e)))?;

        let mut exp_to_slot = vec![None; n_expert];
        let mut slot_to_exp = Vec::with_capacity(slots);
        for s in 0..slots {
            exp_to_slot[s] = Some(s as u32);
            slot_to_exp.push(s as u32);
        }
        let dev_bytes = slots * (glu_mat_bytes + down_mat_bytes) + g_init_scale.map_or(0, |s| s.len() * 4) + d_init_scale.map_or(0, |s| s.len() * 4);
        Ok(Self {
            slots,
            n_expert,
            glu,
            down: down_q,
            host_glu,
            glu_mat_bytes,
            host_down,
            down_mat_bytes,
            glu_scale: gate_scale.map(|s| s.to_vec()),
            down_scale: down_scale.map(|s| s.to_vec()),
            lru: RefCell::new(LruState { exp_to_slot, slot_to_exp, last_used: vec![0; slots], tick: 0, hits: 0, misses: 0 }),
            dev_bytes,
        })
    }

    /// Return `(hits, misses)` accumulated on this layer.
    pub fn stats(&self) -> (u64, u64) {
        let s = self.lru.borrow();
        (s.hits, s.misses)
    }

    /// Ensure every expert in `ids_chunk` (`sub_n * k` global expert ids) is resident
    /// in the GPU LRU cache, returning the remapped cache slot ids (`0..self.slots`).
    fn resolve_and_upload<B: Qwen4Ops>(&self, be: &mut B, ids_chunk: &[u32]) -> Result<Vec<u32>, String> {
        let mut lru = self.lru.borrow_mut();
        lru.tick += 1;
        let now = lru.tick;

        // Collect unique experts needed for this chunk
        let mut uniq: Vec<usize> = Vec::with_capacity(ids_chunk.len());
        for &id in ids_chunk {
            let e = id as usize;
            if !uniq.contains(&e) {
                uniq.push(e);
            }
        }
        debug_assert!(uniq.len() <= self.slots, "chunk distinct experts {} > slots {}", uniq.len(), self.slots);

        // Pin all already-resident required experts so misses never evict them
        let mut misses: Vec<usize> = Vec::new();
        for &e in &uniq {
            if let Some(s) = lru.exp_to_slot[e] {
                lru.last_used[s as usize] = now;
                lru.hits += 1;
            } else {
                misses.push(e);
                lru.misses += 1;
            }
        }

        // Upload each missed expert into the LRU unpinned slot
        for e in misses {
            let mut best_slot = 0usize;
            let mut best_tick = u64::MAX;
            for (s, &t) in lru.last_used.iter().enumerate() {
                if t < best_tick {
                    best_tick = t;
                    best_slot = s;
                }
            }
            debug_assert!(best_tick < now, "paged experts: all slots pinned!");
            let old_e = lru.slot_to_exp[best_slot] as usize;
            lru.exp_to_slot[old_e] = None;
            lru.slot_to_exp[best_slot] = e as u32;
            lru.exp_to_slot[e] = Some(best_slot as u32);
            lru.last_used[best_slot] = now;

            let g_slice = &self.host_glu[e * self.glu_mat_bytes..(e + 1) * self.glu_mat_bytes];
            let d_slice = &self.host_down[e * self.down_mat_bytes..(e + 1) * self.down_mat_bytes];
            be.upload_qmat_slot(&self.glu, best_slot, g_slice, self.glu_scale.as_ref().map(|v| v[e])).map_err(dev)?;
            be.upload_qmat_slot(&self.down, best_slot, d_slice, self.down_scale.as_ref().map(|v| v[e])).map_err(dev)?;
        }

        Ok(ids_chunk.iter().map(|&id| lru.exp_to_slot[id as usize].expect("loaded")).collect())
    }

    /// Run `linear_q_moe` for `n_rows` rows by paging in missed experts on demand.
    /// Automatically sub-chunks rows if a large prefill pass activates more than
    /// `self.slots` distinct experts.
    #[allow(clippy::too_many_arguments)]
    pub fn run_moe<B: Qwen4Ops>(
        &self,
        be: &mut B,
        sh_gate: QMat,
        sh_up: QMat,
        sh_down: QMat,
        x: View,
        ids: View,
        k: usize,
        act: View,
        y: View,
        sh_gu: View,
        sh_y: View,
        n_rows: usize,
        n_embd: usize,
        nff_exp: usize,
        nff_sh: usize,
    ) -> Result<(), String> {
        let mut raw_ids = vec![0u8; n_rows * k * 4];
        be.download(ids, &mut raw_ids).map_err(dev)?;
        let global_ids: Vec<u32> = raw_ids.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        let mut r0 = 0usize;
        while r0 < n_rows {
            // Find the largest contiguous row slice [r0..r1) whose distinct experts fit in `self.slots`
            let mut seen: Vec<u32> = Vec::with_capacity(self.slots);
            let mut r1 = r0;
            while r1 < n_rows {
                let row_ids = &global_ids[r1 * k..(r1 + 1) * k];
                let mut added = 0usize;
                for &id in row_ids {
                    if !seen.contains(&id) {
                        added += 1;
                    }
                }
                if r1 > r0 && seen.len() + added > self.slots {
                    break;
                }
                for &id in row_ids {
                    if !seen.contains(&id) {
                        seen.push(id);
                    }
                }
                r1 += 1;
            }
            let sub_n = r1 - r0;
            let remapped = self.resolve_and_upload(be, &global_ids[r0 * k..r1 * k])?;
            let sub_ids = ids.add_f32(r0 * k);
            be.upload(sub_ids, decodrs_gpu::host::u32_bytes(&remapped)).map_err(dev)?;
            let q = QMoe {
                glu: self.glu,
                down: self.down,
                sh_gate,
                sh_up,
                sh_down,
                x: x.add_f32(r0 * n_embd),
                ids: sub_ids,
                k,
                act: act.add_f32(r0 * k * nff_exp),
                y: y.add_f32(r0 * k * n_embd),
                sh_gu: sh_gu.add_f32(r0 * 2 * nff_sh),
                sh_y: sh_y.add_f32(r0 * n_embd),
                n_rows: sub_n,
            };
            be.linear_q_moe(&q).map_err(dev)?;
            r0 = r1;
        }
        Ok(())
    }
}
