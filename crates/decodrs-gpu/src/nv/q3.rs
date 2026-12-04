//! [`Qwen3Ops`] on the NVIDIA backend: the glue of `kernels/q3_glue.ptx`
//! (attention prep, row norms, 16-bit embedding), attention on the Inkling
//! kernel in its plain mode (`kernels/q3_attn.ptx`), the linears in
//! `q3_linear.rs`.

use super::ink_attn::{INK_CHUNK_FULL, INK_TILE};
use super::{Arg, NvBackend};
use crate::q3::{Q3Attn, Q3Linear, Q3Mat, Q3Prep, Qwen3Ops};
use crate::{DType, Error, Result, View};

/// Head dim and query heads per KV head the kernels are written for.
pub(crate) const Q3_HD: usize = 128;
pub(crate) const Q3_GROUP: usize = 2;
/// Key steps (of 32 keys) per CTA of the decode attention: rows deeper than
/// 512 positions are split over several CTAs and merged (`q3_attn_dec.ptx`).
/// 256 (8 steps) cost 9% of a 256-row decode pass at depth ~300 (a second,
/// mostly empty CTA and the merge per row: 12.9k -> 11.7k tok/s with the K
/// split also on); 512 keeps short rows in one CTA.
const DEC_CHUNK_STEPS: usize = 16;

/// The f32 decode kernel's key steps per CTA: [`DEC_CHUNK_STEPS`], or 8 with
/// `DECODRS_Q3_DEC_CHUNK=256` (another arithmetic; the reference point of
/// the chunk-size measurements, served c1 / c8 5% / 8% faster with it).
fn dec_chunk_steps() -> usize {
    static STEPS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *STEPS.get_or_init(|| if std::env::var("DECODRS_Q3_DEC_CHUNK").is_ok_and(|v| v == "256") { 8 } else { DEC_CHUNK_STEPS })
}
/// Counters kept zeroed between calls (one per row and KV head).
const Q3_COUNTERS: usize = 1 << 16;

impl NvBackend {
    fn q3_shape(n_head: usize, n_head_kv: usize, hd: usize) -> Result<()> {
        if hd != Q3_HD || n_head_kv == 0 || n_head != Q3_GROUP * n_head_kv {
            return Err(Error::Shape(format!("q3 kernels serve head dim {Q3_HD} and {Q3_GROUP} query heads per KV head (got {hd}, {n_head} / {n_head_kv})")));
        }
        Ok(())
    }

    fn q3_prep_nv(&mut self, a: &Q3Prep) -> Result<()> {
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        Self::q3_shape(nh, nkv, a.hd)?;
        if nr == 0 {
            return Ok(());
        }
        let width = (nh + 2 * nkv) * Q3_HD;
        let kd = self.kv_dev(&a.kv, a.rows.n_seqs)?;
        let qkv = self.ptr_f32(a.qkv, nr * width)?;
        let q = self.ptr_f32(a.q, nr * nh * Q3_HD)?;
        let (qn, kn) = (self.ptr_f32(a.q_norm, Q3_HD)?, self.ptr_f32(a.k_norm, Q3_HD)?);
        let rope = self.ptr_f32(a.rope, a.n_pos * Q3_HD)?;
        if (qkv | q | qn | kn | rope) % 16 != 0 {
            return Err(Error::Shape("q3_prep: qkv, q, norms and rope are 16-byte aligned".into()));
        }
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let [tbl, stride, _wrap, prows, bb] = kd.args();
        let groups = (nh + 2 * nkv).div_ceil(4);
        self.launch(
            "q3_prep",
            (nr as u32, groups as u32),
            128,
            0,
            &[
                Arg::Ptr(qkv),
                Arg::Ptr(q),
                Arg::Ptr(qn),
                Arg::Ptr(kn),
                Arg::Ptr(rope),
                Arg::Ptr(pos),
                Arg::Ptr(seq),
                tbl,
                stride,
                prows,
                bb,
                Arg::Ptr(kd.kbase),
                Arg::Ptr(kd.vbase),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::F32(a.eps),
            ],
        )
    }

    fn q3_attention_nv(&mut self, a: &Q3Attn) -> Result<()> {
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        Self::q3_shape(nh, nkv, a.hd)?;
        if nr == 0 {
            return Ok(());
        }
        let kv = &a.kv;
        if kv.wrap != 0 {
            return Err(Error::Shape("q3_attention: plain page tables only".into()));
        }
        let nd = a.decode_rows;
        if nd > nr || nd > a.rows.n_seqs {
            return Err(Error::Shape(format!("q3_attention: {nd} decode rows of {nr} rows")));
        }
        let qw = nh * Q3_HD;
        let kd = self.kv_dev(kv, a.rows.n_seqs)?;
        let q = self.ptr_f32(a.q, nr * qw)?;
        let out = self.ptr_f32(a.out, nr * qw)?;
        if q % 16 != 0 || out % 16 != 0 {
            return Err(Error::Shape("q3_attention: q and out are 16-byte aligned".into()));
        }
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let [tbl, stride, _wrap, prows, bb] = kd.args();
        if a.shared_keys % kv.page_rows != 0 || a.shared_keys > a.rows.max_kv {
            return Err(Error::Shape(format!("q3_attention: shared_keys {} is not a multiple of {} rows within max_kv", a.shared_keys, kv.page_rows)));
        }
        if nd > 0 && self.dm_enabled() {
            // a call of decode rows only may hand its output on rounded (Q3Attn::carry)
            let carry = match a.carry {
                Some(dt) if nd == nr && dt != crate::DType::F32 && super::q3_carry::enabled() => Some(dt == crate::DType::BF16),
                _ => None,
            };
            let (out, half) = match carry {
                Some(bf) => {
                    let oh = self.scratch("q3_oh", nr * nh * a.hd * 2)?;
                    (self.ptr(oh.into(), nr * nh * a.hd * 2)?, 1 + bf as u32)
                }
                None => (out, 0),
            };
            let dm = super::q3_attn_dm::DmArgs { q, out, pos, seq, kbase: kd.kbase, vbase: kd.vbase, table: kd.table, stride: kv.table_stride as u32, page_rows: kv.page_rows as u32, block_bytes: kv.block_bytes as u64, n_head: nh, n_head_kv: nkv, scale: a.scale, n_dec: nd, max_kv: a.rows.max_kv, shared_keys: a.shared_keys, half };
            self.q3_attn_dm(&dm)?;
            if let Some(bf) = carry {
                let y = self.ptr_f32(a.out, nr * nh * a.hd)?;
                self.q3_carry = Some(super::q3_carry::Q3Carry { y, rows: nr, cols: nh * a.hd, bf, half: out, launches: self.launches });
            }
        } else if nd > 0 {
            // keys in chunks of DEC_CHUNK_STEPS x 32 (absolute), one CTA each
            let maxch = a.rows.max_kv.div_ceil(32).div_ceil(dec_chunk_steps()).max(1);
            let rec = (Q3_HD + 4) * 4;
            let part = self.scratch("q3_attn_dec_part", nd * nh * maxch * rec)?;
            let pp = self.ptr(part.into(), nd * nh * maxch * rec)?;
            let (ck, mc) = (Arg::U32(dec_chunk_steps() as u32), Arg::U32(maxch as u32));
            self.launch("q3_attn_dec", ((nd * maxch) as u32, nkv as u32), 128, 0, &[Arg::Ptr(q), Arg::Ptr(out), Arg::Ptr(pos), Arg::Ptr(seq), Arg::Ptr(kd.kbase), Arg::Ptr(kd.vbase), tbl, stride, prows, bb, Arg::U32(nh as u32), Arg::U32(nkv as u32), Arg::F32(a.scale), Arg::Ptr(pp), ck, mc, Arg::U32(nd as u32)])?;
            if maxch > 1 {
                self.launch("q3_attn_dec_merge", (nd as u32, nh as u32), 64, 0, &[Arg::Ptr(out), Arg::Ptr(pp), Arg::Ptr(pos), Arg::U32(nh as u32), ck, mc, Arg::U32(0), Arg::U32(1)])?;
            }
        }
        if nd == nr {
            return Ok(());
        }
        // the prompt rows: the tile kernel over the sequences after the decode ones
        let span = self.ptr(a.rows.span, a.rows.n_seqs * 8)? + 8 * nd as u64;
        let table = kd.table + 4 * (nd * kv.table_stride) as u64;
        let n_seqs = a.rows.n_seqs - nd;
        if a.shared_keys % kv.page_rows != 0 || a.shared_keys > a.rows.max_kv {
            return Err(Error::Shape(format!("q3_attention: shared_keys {} is not a multiple of {} rows within max_kv", a.shared_keys, kv.page_rows)));
        }
        if self.pf_enabled() {
            let pf = super::q3_attn_pf::PfArgs { q, out, pos, span, n_seqs, n_rows: nr - nd, kbase: kd.kbase, vbase: kd.vbase, table, stride: kv.table_stride as u32, page_rows: kv.page_rows as u32, block_bytes: kv.block_bytes as u64, n_head: nh, n_head_kv: nkv, scale: a.scale };
            return self.q3_attn_pf(&pf);
        }
        let ck = INK_CHUNK_FULL;
        // shared tiles index the table by absolute sequence: only without decode rows
        let sc = if nd == 0 { a.shared_keys / ck } else { 0 };
        let pr = nr - nd;
        let (entry, rt) = if a.rows.max_seq_rows <= 1 && sc == 0 { ("q3_attn_r1", 1) } else { ("q3_attn", INK_TILE) };
        let maxch = a.rows.max_kv.div_ceil(ck).max(1);
        let normal = pr.div_ceil(rt) + n_seqs;
        let tiles = normal + if sc > 0 { nr.div_ceil(rt) } else { 0 };
        if nr * nkv > Q3_COUNTERS || tiles * nkv > u16::MAX as usize {
            return Err(Error::Shape(format!("q3_attention: {nr} rows of {} sequences is too many", a.rows.n_seqs)));
        }
        let rec = (Q3_HD + 4) * 4;
        let part = self.scratch("q3_attn_part", nr * nh * maxch * rec)?;
        let pp = self.ptr(part.into(), nr * nh * maxch * rec)?;
        let fresh = self.scratch.get("q3_attn_cnt").is_none();
        let cnt = self.scratch("q3_attn_cnt", Q3_COUNTERS * 4)?;
        if fresh {
            crate::Backend::zero(self, cnt.into(), Q3_COUNTERS * 4)?;
        }
        let pc = self.ptr(cnt.into(), Q3_COUNTERS * 4)?;
        self.launch(
            entry,
            (maxch.max(sc) as u32, (tiles * nkv) as u32),
            128,
            0,
            &[
                Arg::Ptr(q),
                Arg::Ptr(q), // p_r: not read (PLAIN)
                Arg::Ptr(q), // p_sink: not read
                Arg::Ptr(q), // p_relb: not read (extent 0)
                Arg::U32(0),
                Arg::U32(0),
                Arg::Ptr(kd.kbase),
                Arg::Ptr(kd.vbase),
                Arg::Ptr(table),
                stride,
                Arg::U32(0),
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(span),
                Arg::U32(n_seqs as u32),
                Arg::Ptr(pp),
                Arg::Ptr(pc),
                Arg::Ptr(0),
                Arg::Ptr(out),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::F32(a.scale),
                Arg::U32(maxch as u32),
                Arg::U32(ck as u32),
                Arg::Ptr(seq),
                Arg::U32(nr as u32),
                Arg::U32(normal as u32),
                Arg::U32(sc as u32),
            ],
        )
    }
}

/// Rows per pass up to which the recorded pass applies (`DECODRS_Q3_REPLAY_ROWS`).
fn replay_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| std::env::var("DECODRS_Q3_REPLAY_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}

impl Qwen3Ops for NvBackend {
    fn q3_launch_count(&self) -> u64 {
        self.launch_count()
    }

    /// The recorded pass (when on) only for passes of at most
    /// [`replay_rows`] rows: a graph saves about 0.2 ms per pass whatever its
    /// size, and served passes of many rows rarely repeat a shape (measured:
    /// 1-3% slower at 64-256 concurrent requests when recorded).
    fn q3_begin_pass(&mut self, rows: usize) -> Result<()> {
        self.set_pass_replay_paused(rows > replay_rows())
    }

    fn q3_linear(&mut self, a: &Q3Linear) -> Result<()> {
        self.enter()?;
        self.q3_linear_nv(a)
    }

    fn q3_embed(&mut self, w: &Q3Mat, ids: &[u32], ids_dev: View, y: View) -> Result<()> {
        self.enter()?;
        match w {
            Q3Mat::Half(h) if !h.glu => {
                let n = ids.len();
                if n == 0 {
                    return Ok(());
                }
                let pw = self.ptr(h.buf.into(), h.rows * h.cols * 2)?;
                let (pi, py) = (self.ptr(ids_dev, n * 4)?, self.ptr_f32(y, n * h.cols)?);
                let bf = (h.dtype == DType::BF16) as u32;
                self.launch("q3_embed_h", (n as u32, 1), 256, 0, &[Arg::Ptr(pw), Arg::Ptr(pi), Arg::Ptr(py), Arg::U32(h.cols as u32), Arg::U32(bf)])
            }
            Q3Mat::Q8(q) => crate::Backend::embed_q(self, q, ids, y),
            _ => Err(Error::Shape("q3_embed: a GLU matrix".into())),
        }
    }

    fn q3_rms_rows(&mut self, x: View, idx: Option<View>, n_rows: usize, width: usize, w: View, eps: f32, y: View) -> Result<()> {
        self.enter()?;
        if n_rows == 0 {
            return Ok(());
        }
        let px = self.ptr_f32(x, 0)?;
        let pi = match idx {
            Some(v) => self.ptr(v, n_rows * 4)?,
            None => {
                self.ptr_f32(x, n_rows * width)?;
                0
            }
        };
        let (pw, py) = (self.ptr_f32(w, width)?, self.ptr_f32(y, n_rows * width)?);
        self.launch("q3_rms_rows", (n_rows as u32, 1), 256, 0, &[Arg::Ptr(px), Arg::Ptr(pi), Arg::Ptr(py), Arg::Ptr(pw), Arg::U32(width as u32), Arg::F32(eps)])
    }

    fn q3_prep(&mut self, a: &Q3Prep) -> Result<()> {
        self.enter()?;
        self.q3_prep_nv(a)
    }

    fn q3_attention(&mut self, a: &Q3Attn) -> Result<()> {
        self.enter()?;
        self.q3_attention_nv(a)
    }
}
