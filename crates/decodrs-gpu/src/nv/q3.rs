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
        let qw = nh * Q3_HD;
        let kd = self.kv_dev(kv, a.rows.n_seqs)?;
        let q = self.ptr_f32(a.q, nr * qw)?;
        let out = self.ptr_f32(a.out, nr * qw)?;
        if out % 16 != 0 {
            return Err(Error::Shape("q3_attention: out is 16-byte aligned".into()));
        }
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let span = self.ptr(a.rows.span, a.rows.n_seqs * 8)?;
        if a.shared_keys % kv.page_rows != 0 || a.shared_keys > a.rows.max_kv {
            return Err(Error::Shape(format!("q3_attention: shared_keys {} is not a multiple of {} rows within max_kv", a.shared_keys, kv.page_rows)));
        }
        let ck = INK_CHUNK_FULL;
        let sc = a.shared_keys / ck;
        let (entry, rt) = if a.rows.max_seq_rows <= 1 && sc == 0 { ("q3_attn_r1", 1) } else { ("q3_attn", INK_TILE) };
        let maxch = a.rows.max_kv.div_ceil(ck).max(1);
        let normal = nr.div_ceil(rt) + a.rows.n_seqs;
        let tiles = normal + if sc > 0 { nr.div_ceil(rt) } else { 0 };
        if nr * nkv > Q3_COUNTERS || tiles * nkv > u16::MAX as usize {
            return Err(Error::Shape(format!("q3_attention: {nr} rows of {} sequences is too many", a.rows.n_seqs)));
        }
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let rec = (Q3_HD + 4) * 4;
        let part = self.scratch("q3_attn_part", nr * nh * maxch * rec)?;
        let pp = self.ptr(part.into(), nr * nh * maxch * rec)?;
        let fresh = self.scratch.get("q3_attn_cnt").is_none();
        let cnt = self.scratch("q3_attn_cnt", Q3_COUNTERS * 4)?;
        if fresh {
            crate::Backend::zero(self, cnt.into(), Q3_COUNTERS * 4)?;
        }
        let pc = self.ptr(cnt.into(), Q3_COUNTERS * 4)?;
        let [tbl, stride, wrap, prows, bb] = kd.args();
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
                tbl,
                stride,
                wrap,
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(span),
                Arg::U32(a.rows.n_seqs as u32),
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

impl Qwen3Ops for NvBackend {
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
