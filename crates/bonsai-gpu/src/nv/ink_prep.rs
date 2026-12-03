//! [`InklingOps::ink_attn_prep`](crate::ink::InklingOps) on the NVIDIA
//! backend (`kernels/ink_prep.ptx`, one launch): K/V conv with history,
//! K clip, V RMS, q / r scale and clip, tau, and the f16 K/V append.

use super::ink_attn::{INK_HD, INK_NREL};
use super::{Arg, NvBackend};
use crate::ink::{ConvState, InkAttnPrep};
use crate::{Error, Result};

/// Taps of the short conv the kernel is written for.
const INK_NCONV: usize = 4;

impl NvBackend {
    /// `(history base, block ids, block bytes)` of a conv state.
    fn conv_dev(&self, st: &ConvState, n_seqs: usize) -> Result<[Arg; 3]> {
        if st.block_bytes % 4 != 0 || st.off % 4 != 0 {
            return Err(Error::Shape("ink conv state: block_bytes and off are multiples of 4".into()));
        }
        let pool = self.ptr(st.pool, 0)?;
        Ok([Arg::Ptr(pool + st.off as u64), Arg::Ptr(self.ptr(st.blocks, n_seqs * 4)?), Arg::Ptr(st.block_bytes as u64)])
    }

    pub(crate) fn ink_attn_prep_nv(&mut self, a: &InkAttnPrep) -> Result<()> {
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        Self::ink_attn_shape(nh, nkv, a.hd, a.n_rel)?;
        if a.n_conv != INK_NCONV {
            return Err(Error::Shape(format!("ink_attn_prep: the kernel has {INK_NCONV} conv taps (got {})", a.n_conv)));
        }
        if nr == 0 {
            return Ok(());
        }
        let (qw, rw, kvw) = (nh * INK_HD, nh * INK_NREL, nkv * INK_HD);
        let kd = self.kv_dev(&a.kv, a.rows.n_seqs)?;
        let f = |be: &Self, v, n| be.ptr_f32(v, n);
        let dynp = |be: &Self, d: Option<crate::View>| -> Result<u64> {
            match d {
                Some(d) => be.ptr_f32(d, nr * nkv * INK_NCONV),
                None => Ok(0),
            }
        };
        let (q, r, k, v) = (f(self, a.q, nr * qw)?, f(self, a.r, nr * rw)?, f(self, a.k, nr * kvw)?, f(self, a.v, nr * kvw)?);
        let (kdyn, vdyn) = (dynp(self, a.k_dyn)?, dynp(self, a.v_dyn)?);
        let (qs, rs) = (f(self, a.q_scale, qw)?, f(self, a.r_scale, rw)?);
        let (kt, vt) = (f(self, a.k_taps, kvw * INK_NCONV)?, f(self, a.v_taps, kvw * INK_NCONV)?);
        let [ksb, ksblk, ksbb] = self.conv_dev(&a.k_state, a.rows.n_seqs)?;
        let [vsb, vsblk, vsbb] = self.conv_dev(&a.v_state, a.rows.n_seqs)?;
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let span = self.ptr(a.rows.span, a.rows.n_seqs * 8)?;
        // tau = None is alpha = 0: alpha * ln(x) + 1 = 1 exactly
        let (rfloor, alpha) = match a.tau {
            Some((floor, alpha)) => (1.0 / floor as f32, alpha),
            None => (1.0, 0.0),
        };
        let [tbl, stride, wrap, prows, bb] = kd.args();
        self.launch(
            "ink_prep",
            (nr as u32, nkv as u32),
            INK_HD as u32,
            0,
            &[
                Arg::Ptr(q),
                Arg::Ptr(r),
                Arg::Ptr(k),
                Arg::Ptr(v),
                Arg::Ptr(kdyn),
                Arg::Ptr(vdyn),
                Arg::Ptr(qs),
                Arg::Ptr(rs),
                Arg::Ptr(kt),
                Arg::Ptr(vt),
                ksb,
                ksblk,
                ksbb,
                vsb,
                vsblk,
                vsbb,
                Arg::Ptr(kd.kbase),
                Arg::Ptr(kd.vbase),
                tbl,
                stride,
                wrap,
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(seq),
                Arg::Ptr(span),
                Arg::F32(rfloor),
                Arg::F32(alpha),
                Arg::U32(nh as u32),
                Arg::F32(a.qk_clip),
                Arg::F32(a.rel_clip),
                Arg::F32(a.eps),
            ],
        )
    }
}
