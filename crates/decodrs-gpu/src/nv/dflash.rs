//! [`NvBackend`] launches for the DFlash2 drafter kernels (`kernels/dflash.ptx`).

use super::{Arg, NvBackend};
use crate::q4::{DFlashAttn, DFlashCapFeat, DFlashConv, DFlashKvWrite, DFlashQkvPrep, DFlashRmsNorm, DFlashTopk16};
use crate::{Error, Result};

impl NvBackend {
    pub(crate) fn dflash_rms_norm_nv(&mut self, a: &DFlashRmsNorm) -> Result<()> {
        if a.rows == 0 {
            return Ok(());
        }
        let px = self.ptr_f32(a.x, a.rows * a.h)?;
        let pres = match a.res {
            Some(r) => self.ptr_f32(r, a.rows * a.h)?,
            None => 0,
        };
        let pw = self.ptr_f32(a.w, a.h)?;
        let pout = self.ptr_f32(a.out, a.rows * a.h)?;
        self.launch(
            "dflash_rms_norm",
            (a.rows as u32, 1),
            256,
            0,
            &[Arg::Ptr(px), Arg::Ptr(pres), Arg::Ptr(pw), Arg::Ptr(pout), Arg::U32(a.h as u32), Arg::F32(a.eps)],
        )
    }

    pub(crate) fn dflash_grouped_conv_nv(&mut self, a: &DFlashConv) -> Result<()> {
        if a.rows == 0 {
            return Ok(());
        }
        let ng = a.h / a.group_size;
        let px = self.ptr_f32(a.x, a.rows * a.h)?;
        let pd = self.ptr_f32(a.delta, a.rows * 4 * ng)?;
        let pb = self.ptr_f32(a.base, 4 * a.h)?;
        let pout = self.ptr_f32(a.out, a.rows * a.h)?;
        self.launch_1d(
            "dflash_grouped_conv",
            a.rows * a.h,
            256,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pd),
                Arg::Ptr(pb),
                Arg::Ptr(pout),
                Arg::U32(a.rows as u32),
                Arg::U32(a.h as u32),
                Arg::U32(a.side as u32),
                Arg::U32(a.block_size as u32),
                Arg::U32(a.group_size as u32),
            ],
        )
    }

    pub(crate) fn dflash_kv_write_nv(&mut self, a: &DFlashKvWrite) -> Result<()> {
        if a.rows == 0 {
            return Ok(());
        }
        if a.hd != 128 || !a.win.is_power_of_two() {
            return Err(Error::Shape(format!("dflash_kv_write: hd={} win={}", a.hd, a.win)));
        }
        // If rows > win, only the last `win` rows survive in the ring buffer (and writing > win
        // rows in one launch would race on wrapped ring slots).
        let skip = a.rows.saturating_sub(a.win);
        let n_write = a.rows - skip;
        let row_f32 = 2 * a.n_kv * a.hd;
        let pkv = self.ptr_f32(a.kv, a.rows * row_f32)? + (skip * row_f32 * 4) as u64;
        let pkn = self.ptr_f32(a.k_norm, a.hd)?;
        let pinvf = self.ptr_f32(a.inv_freq, a.hd / 2)?;
        let pkc = self.ptr(a.k_cache, a.win * a.n_kv * a.hd * 2)?;
        let pvc = self.ptr(a.v_cache, a.win * a.n_kv * a.hd * 2)?;
        self.launch(
            "dflash_kv_write",
            (n_write as u32, a.n_kv as u32),
            128,
            0,
            &[
                Arg::Ptr(pkv),
                Arg::Ptr(pkn),
                Arg::Ptr(pinvf),
                Arg::Ptr(pkc),
                Arg::Ptr(pvc),
                Arg::U32((a.pos0 + skip) as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(a.win as u32),
                Arg::F32(a.eps),
            ],
        )
    }

    pub(crate) fn dflash_qkv_prep_nv(&mut self, a: &DFlashQkvPrep) -> Result<()> {
        if a.rows == 0 {
            return Ok(());
        }
        if a.hd != 128 {
            return Err(Error::Shape(format!("dflash_qkv_prep: hd={}", a.hd)));
        }
        let pqkv = self.ptr_f32(a.qkv, a.rows * (a.n_head + 2 * a.n_kv) * a.hd)?;
        let pqn = self.ptr_f32(a.q_norm, a.hd)?;
        let pkn = self.ptr_f32(a.k_norm, a.hd)?;
        let pinvf = self.ptr_f32(a.inv_freq, a.hd / 2)?;
        let pqo = self.ptr_f32(a.q_out, a.rows * a.n_head * a.hd)?;
        let pko = self.ptr_f32(a.k_out, a.rows * a.n_kv * a.hd)?;
        let pvo = self.ptr_f32(a.v_out, a.rows * a.n_kv * a.hd)?;
        self.launch(
            "dflash_qkv_prep",
            (a.rows as u32, (a.n_head + a.n_kv) as u32),
            128,
            0,
            &[
                Arg::Ptr(pqkv),
                Arg::Ptr(pqn),
                Arg::Ptr(pkn),
                Arg::Ptr(pinvf),
                Arg::Ptr(pqo),
                Arg::Ptr(pko),
                Arg::Ptr(pvo),
                Arg::U32(a.pos0 as u32),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.n_kv as u32),
                Arg::F32(a.eps),
            ],
        )
    }

    pub(crate) fn dflash_attn_nv(&mut self, a: &DFlashAttn) -> Result<()> {
        if a.rows == 0 {
            return Ok(());
        }
        if a.hd != 128 || !a.win.is_power_of_two() {
            return Err(Error::Shape(format!("dflash_attn: hd={} win={}", a.hd, a.win)));
        }
        let pq = self.ptr_f32(a.q, a.rows * a.n_head * a.hd)?;
        let pkb = self.ptr_f32(a.k_blk, a.rows * a.n_kv * a.hd)?;
        let pvb = self.ptr_f32(a.v_blk, a.rows * a.n_kv * a.hd)?;
        let pkc = self.ptr(a.k_cache, a.win * a.n_kv * a.hd * 2)?;
        let pvc = self.ptr(a.v_cache, a.win * a.n_kv * a.hd * 2)?;
        let pout = self.ptr_f32(a.out, a.rows * a.n_head * a.hd)?;
        self.launch(
            "dflash_attn",
            (a.rows as u32, a.n_head as u32),
            128,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pkb),
                Arg::Ptr(pvb),
                Arg::Ptr(pkc),
                Arg::Ptr(pvc),
                Arg::Ptr(pout),
                Arg::U32(a.ctx_len as u32),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(a.win as u32),
                Arg::F32(a.scale),
            ],
        )
    }

    pub(crate) fn dflash_topk16_part_nv(&mut self, a: &DFlashTopk16) -> Result<()> {
        if a.rows == 0 {
            return Ok(());
        }
        let plog = self.ptr_f32(a.logits, a.rows * a.vocab)?;
        let pvals = self.ptr_f32(a.vals, a.rows * a.n_ctas * 16)?;
        let pids = self.ptr(a.ids, a.rows * a.n_ctas * 16 * 4)?;
        self.launch(
            "dflash_topk16_part",
            (a.n_ctas as u32, a.rows as u32),
            256,
            0,
            &[Arg::Ptr(plog), Arg::Ptr(pvals), Arg::Ptr(pids), Arg::U32(a.vocab as u32)],
        )
    }

    pub(crate) fn dflash_cap_feat_nv(&mut self, a: &DFlashCapFeat) -> Result<()> {
        if a.rows == 0 || a.width == 0 {
            return Ok(());
        }
        let psrc = self.ptr_f32(a.src, a.rows * a.width)?;
        let pdst = self.ptr_f32(a.dst, a.rows * a.n_feat * a.width)?;
        self.launch_1d(
            "dflash_cap_feat",
            a.rows * a.width,
            256,
            &[
                Arg::Ptr(psrc),
                Arg::Ptr(pdst),
                Arg::U32(a.rows as u32),
                Arg::U32(a.width as u32),
                Arg::U32(a.n_feat as u32),
                Arg::U32(a.feat_idx as u32),
            ],
        )
    }
}
