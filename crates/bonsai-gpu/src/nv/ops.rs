//! `impl Backend for NvBackend`: host-side argument checking and kernel
//! launches. The kernels themselves are in `kernels/*.ptx`.

use std::ffi::c_void;

use super::{cu, Arg, NvBackend, PtqLayout};
use crate::ptq::{self, BLOCK_BYTES, QK};
use crate::{AttnArgs, Backend, Buf, DType, Error, GdnArgs, GdnSpecArgs, KqMat, NormKind, PtqMat, Q6Mat, Result, View};

fn shape(msg: impl Into<String>) -> Error {
    Error::Shape(msg.into())
}

impl NvBackend {
    pub(crate) fn upload_impl(&mut self, dst: View, data: &[u8]) -> Result<()> {
        self.enter()?;
        if data.is_empty() {
            return Ok(());
        }
        let p = self.ptr(dst, data.len())?;
        // Synchronous copy from pageable memory: ordered after everything
        // already queued on the default stream.
        cu!(self, (self.cu.memcpy_htod)(p, data.as_ptr() as *const c_void, data.len()));
        Ok(())
    }

    pub(crate) fn download_impl(&mut self, src: View, out: &mut [u8]) -> Result<()> {
        self.enter()?;
        if out.is_empty() {
            return Ok(());
        }
        let p = self.ptr(src, out.len())?;
        cu!(self, (self.cu.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, p, out.len()));
        Ok(())
    }
}

impl Backend for NvBackend {
    fn name(&self) -> &'static str {
        "nv"
    }

    // ------------------------------------------------------------ memory

    fn alloc(&mut self, bytes: usize) -> Result<Buf> {
        self.alloc_raw(bytes, true)
    }

    fn free(&mut self, buf: Buf) -> Result<()> {
        self.enter()?;
        self.dev(buf)?;
        // kernels already queued may still reference the buffer
        cu!(self, (self.cu.ctx_synchronize)());
        let d = self.bufs[buf.0 as usize].take().unwrap();
        self.ptq_layouts.remove(&buf.0);
        self.release(d)
    }

    fn size_of(&self, buf: Buf) -> Result<usize> {
        Ok(self.dev(buf)?.size)
    }

    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()> {
        self.upload_impl(dst, data)
    }

    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()> {
        self.download_impl(src, out)
    }

    fn copy(&mut self, src: View, dst: View, bytes: usize) -> Result<()> {
        self.enter()?;
        if bytes == 0 {
            return Ok(());
        }
        let s = self.ptr(src, bytes)?;
        let d = self.ptr(dst, bytes)?;
        if src.buf == dst.buf && src.off < dst.off + bytes && dst.off < src.off + bytes {
            return Err(shape("copy: overlapping regions"));
        }
        cu!(self, (self.cu.memcpy_dtod_async)(d, s, bytes, std::ptr::null_mut()));
        Ok(())
    }

    fn zero(&mut self, dst: View, bytes: usize) -> Result<()> {
        self.enter()?;
        if bytes == 0 {
            return Ok(());
        }
        let p = self.ptr(dst, bytes)?;
        cu!(self, (self.cu.memset_d8_async)(p, 0, bytes, std::ptr::null_mut()));
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        self.enter()?;
        cu!(self, (self.cu.ctx_synchronize)());
        Ok(())
    }

    fn mem_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        cu!(self, (self.cu.mem_get_info)(&mut free, &mut total));
        Ok((free, total))
    }

    // ----------------------------------------------------------- weights

    fn reserve_weights(&mut self, bytes: usize) -> Result<()> {
        self.reserve_pool(bytes)
    }

    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        if cols % QK != 0 || rows == 0 || data.len() != ptq::mat_bytes(rows, cols) {
            return Err(shape(format!("ptq1_0 {}x{}: {} bytes", rows, cols, data.len())));
        }
        let layout = self.opts.ptq_layout;
        let buf = self.alloc_weights(data.len())?;
        match layout {
            PtqLayout::RowMajor => self.upload(buf.into(), data)?,
            PtqLayout::BlockMajor => {
                let t = ptq::to_block_major(data, rows, cols);
                self.upload(buf.into(), &t)?
            }
        }
        self.ptq_layouts.insert(buf.0, layout);
        Ok(PtqMat { buf, rows, cols })
    }

    // ------------------------------------------------------------ linear

    fn linear_ptq1_0(&mut self, w: &PtqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_ptq1_0_impl(w, x, &[(w.rows, y)], n_tok, None)
    }

    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_ptq1_0_impl(w, x, outs, n_tok, None)
    }

    fn linear_ptq1_0_add(&mut self, w: &PtqMat, x: View, res: View, y: View, n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_ptq1_0_impl(w, x, &[(w.rows, y)], n_tok, Some(res))
    }

    fn linear_dense(&mut self, w: View, dtype: DType, rows: usize, cols: usize, x: View, y: View, n_tok: usize) -> Result<()> {
        self.enter()?;
        if w.off % dtype.size() != 0 {
            return Err(shape("linear_dense: unaligned weight view"));
        }
        let pw = self.ptr(w, rows * cols * dtype.size())?;
        let px = self.ptr_f32(x, n_tok * cols)?;
        let py = self.ptr_f32(y, n_tok * rows)?;
        let kind = match dtype {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::BF16 => 2,
        };
        // one CTA per output element. Each thread strides the row, and a warp
        // cannot issue iteration i+1 before the load of iteration i returned,
        // so wide CTAs (few iterations each) beat narrow ones on latency.
        // Below the batch threshold every token is its own grid row of the
        // one-token kernel at the one-token CTA width: the result for a token
        // is then bit-identical to evaluating it alone (draft-and-verify
        // decoding relies on that), at one launch for all of them.
        let exact = n_tok < self.opts.mma_min_tokens;
        let block = if cols < 4096 { 128 } else if exact { 1024 } else { 256 };
        if n_tok >= self.opts.glue_batch_min_tokens && cols % 32 == 0 && px % 16 == 0 {
            // 16 rows x 8 tokens per CTA, x chunks through shared memory
            return self.launch(
                "linear_dense_t",
                (rows.div_ceil(16) as u32, n_tok.div_ceil(8) as u32),
                512,
                0,
                &[Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(kind), Arg::U32(n_tok as u32)],
            );
        }
        if !exact {
            // batches: one CTA per (row, 8 tokens), each weight read once for the 8
            return self.launch(
                "linear_dense_b",
                (rows as u32, n_tok.div_ceil(8) as u32),
                block,
                0,
                &[Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(kind), Arg::U32(n_tok as u32)],
            );
        }
        self.launch(
            "linear_dense",
            (rows as u32, n_tok as u32),
            block,
            0,
            &[Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(kind)],
        )
    }

    fn embed_ptq1_0(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()> {
        self.enter()?;
        if cols % QK != 0 || table.off % 4 != 0 {
            return Err(shape("embed_ptq1_0: cols must be a multiple of 128 and the table 4-byte aligned"));
        }
        if ids.is_empty() {
            return Ok(());
        }
        let bpr = cols / QK;
        let row_bytes = bpr * BLOCK_BYTES;
        let max_id = *ids.iter().max().unwrap() as usize;
        let pt = self.ptr(table, (max_id + 1) * row_bytes)?;
        let py = self.ptr_f32(y, ids.len() * cols)?;
        let idb = self.scratch("embed_ids", ids.len() * 4)?;
        self.upload(idb.into(), crate::host::u32_bytes(ids))?;
        let pi = self.ptr(idb.into(), ids.len() * 4)?;
        // one thread per (token, block, data byte): 26 threads of work per block,
        // laid out as 32 threads per block (lanes 26..31 idle)
        self.launch(
            "embed_ptq1_0",
            ((bpr as u32).div_ceil(8), ids.len() as u32),
            256,
            0,
            &[Arg::Ptr(pt), Arg::Ptr(pi), Arg::Ptr(py), Arg::U32(bpr as u32)],
        )
    }

    // -------------------------------------------------------------- glue

    fn hadamard(&mut self, x: View, y: View, n_tok: usize, width: usize, block: usize, signs: Option<View>, sign_after: bool) -> Result<()> {
        self.enter()?;
        if !block.is_power_of_two() || !(2..=1024).contains(&block) || width % block != 0 {
            return Err(shape("hadamard: block must be a power of two in 2..=1024 dividing width"));
        }
        let px = self.ptr_f32(x, n_tok * width)?;
        let py = self.ptr_f32(y, n_tok * width)?;
        let ps = match signs {
            Some(s) => self.ptr_f32(s, width)?,
            None => 0,
        };
        let nblk = width / block;
        self.launch(
            "hadamard",
            (nblk as u32, n_tok as u32),
            (block / 2) as u32,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(py),
                Arg::Ptr(ps),
                Arg::U32(width as u32),
                Arg::U32(block as u32),
                Arg::U32(sign_after as u32),
                Arg::F32(1.0 / (block as f32).sqrt()),
            ],
        )
    }

    fn norm_hadamard(&mut self, x: View, y_norm: Option<View>, y: View, n_tok: usize, width: usize, weight: Option<View>, eps: f32, block: usize, signs: Option<View>) -> Result<()> {
        self.enter()?;
        if !block.is_power_of_two() || !(2..=1024).contains(&block) || width % block != 0 {
            return Err(shape("norm_hadamard: block must be a power of two in 2..=1024 dividing width"));
        }
        // threads per CTA: block/2 for the transform, and enough that 8
        // strided loads per thread cover the row for the sum of squares
        let threads = (block / 2).max(width.div_ceil(8)).next_multiple_of(32);
        if threads > 1024 {
            // too wide for the fused kernel's unrolled sum: two launches
            let h = y_norm.unwrap_or(y);
            self.norm(NormKind::Rms, x, width, h, n_tok, width, weight, eps)?;
            return self.hadamard(h, y, n_tok, width, block, signs, false);
        }
        let n = n_tok * width;
        let px = self.ptr_f32(x, n)?;
        let py = self.ptr_f32(y, n)?;
        let pyn = match y_norm {
            Some(v) => self.ptr_f32(v, n)?,
            None => 0,
        };
        let pw = match weight {
            Some(v) => self.ptr_f32(v, width)?,
            None => 0,
        };
        let ps = match signs {
            Some(v) => self.ptr_f32(v, width)?,
            None => 0,
        };
        // batches: the transform in registers, one warp per 1024-wide block
        let al = |p: u64| p % 16 == 0;
        if n_tok >= self.opts.glue_batch_min_tokens && block == 1024 && width <= 8192 && al(px) && al(py) && al(pyn) && al(pw) && al(ps) {
            return self.launch(
                "norm_hadamard_b",
                (n_tok as u32, 1),
                (32 * width / 1024) as u32,
                0,
                &[Arg::Ptr(px), Arg::Ptr(pyn), Arg::Ptr(py), Arg::Ptr(pw), Arg::Ptr(ps), Arg::U32(width as u32), Arg::F32(eps), Arg::F32(1.0 / (block as f32).sqrt())],
            );
        }
        self.launch(
            "norm_hadamard",
            ((width / block) as u32, n_tok as u32),
            threads as u32,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pyn),
                Arg::Ptr(py),
                Arg::Ptr(pw),
                Arg::Ptr(ps),
                Arg::U32(width as u32),
                Arg::U32(block as u32),
                Arg::F32(eps),
                Arg::F32(1.0 / (block as f32).sqrt()),
            ],
        )
    }

    fn gated_fold(
        &mut self,
        x: View,
        gate: Option<View>,
        y: View,
        n_tok: usize,
        width: usize,
        block: usize,
        signs: Option<View>,
        head_norm: Option<(View, usize, f32)>,
        regroup: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        self.enter()?;
        if !block.is_power_of_two() || !(2..=1024).contains(&block) || width % block != 0 {
            return Err(shape("gated_fold: block must be a power of two in 2..=1024 dividing width"));
        }
        if let Some((hd, nk, rep)) = regroup {
            if hd == 0 || hd * nk * rep != width {
                return Err(shape("gated_fold: regroup geometry does not match the width"));
            }
        }
        let mut hd = regroup.map(|r| r.0).unwrap_or(0);
        if let Some((_, nhd, _)) = head_norm {
            // the fused norm needs whole heads per block and whole warps per head
            let fits = nhd != 0 && nhd % 32 == 0 && block % nhd == 0 && block >= 64 && width % nhd == 0;
            if !fits || (hd != 0 && hd != nhd) {
                let (weight, nhd, eps) = head_norm.unwrap();
                if nhd == 0 || width % nhd != 0 {
                    return Err(shape("gated_fold: head dim must divide the width"));
                }
                self.norm(NormKind::Rms, x, nhd, x, n_tok * (width / nhd), nhd, Some(weight), eps)?;
                return self.gated_fold(x, gate, y, n_tok, width, block, signs, None, regroup);
            }
            hd = nhd;
        }
        let n = n_tok * width;
        let px = self.ptr_f32(x, n)?;
        let py = self.ptr_f32(y, n)?;
        let pg = match gate {
            Some(v) => self.ptr_f32(v, n)?,
            None => 0,
        };
        let ps = match signs {
            Some(v) => self.ptr_f32(v, width)?,
            None => 0,
        };
        let (pnw, eps) = match head_norm {
            Some((v, nhd, eps)) => (self.ptr_f32(v, nhd)?, eps),
            None => (0, 0.0),
        };
        let (nk, rep) = regroup.map(|r| (r.1, r.2)).unwrap_or((0, 0));
        // batches: the transform in registers, one warp per 1024-wide block
        let al = |p: u64| p % 16 == 0;
        // Only with a head norm: there it saves the one-token kernel's
        // barriers (43.8 -> 38.5 us for the gdn tail at 256 tokens). The plain
        // gate + fold of the FFN streams 53 MB through DRAM either way and
        // measured slower in this form (80.5 -> 87.9 us).
        let heads_ok = hd != 0 && hd % 32 == 0 && 1024 % hd == 0;
        if n_tok >= self.opts.glue_batch_min_tokens && block == 1024 && pnw != 0 && heads_ok && al(px) && al(py) && al(pg) && al(ps) && al(pnw) {
            return self.launch(
                "gated_fold_b",
                ((n_tok * (width / 1024)).div_ceil(4) as u32, 1),
                128,
                0,
                &[
                    Arg::Ptr(px),
                    Arg::Ptr(pg),
                    Arg::Ptr(py),
                    Arg::Ptr(ps),
                    Arg::Ptr(pnw),
                    Arg::U32(n_tok as u32),
                    Arg::U32(width as u32),
                    Arg::F32(1.0 / (block as f32).sqrt()),
                    Arg::U32(hd as u32),
                    Arg::U32(nk as u32),
                    Arg::U32(rep as u32),
                    Arg::F32(eps),
                ],
            );
        }
        self.launch(
            "gated_fold",
            ((width / block) as u32, n_tok as u32),
            (block / 2) as u32,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pg),
                Arg::Ptr(py),
                Arg::Ptr(ps),
                Arg::Ptr(pnw),
                Arg::U32(width as u32),
                Arg::U32(block as u32),
                Arg::F32(1.0 / (block as f32).sqrt()),
                Arg::U32(hd as u32),
                Arg::U32(nk as u32),
                Arg::U32(rep as u32),
                Arg::F32(eps),
            ],
        )
    }

    fn norm(&mut self, kind: NormKind, x: View, x_stride: usize, y: View, n_groups: usize, dim: usize, weight: Option<View>, eps: f32) -> Result<()> {
        self.enter()?;
        if n_groups == 0 {
            return Ok(());
        }
        let px = self.ptr_f32(x, (n_groups - 1) * x_stride + dim)?;
        let py = self.ptr_f32(y, n_groups * dim)?;
        let pw = match weight {
            Some(w) => self.ptr_f32(w, dim)?,
            None => 0,
        };
        // one CTA per group; threads stride the group, so wide CTAs keep the
        // (latency-bound) load loop short: 5 iterations for the 5120 norms
        let block = if dim <= 512 { 32 } else if dim <= 2048 { 256 } else { 1024 };
        self.launch(
            "group_norm",
            (n_groups as u32, 1),
            block,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(py),
                Arg::Ptr(pw),
                Arg::U32(dim as u32),
                Arg::U32(x_stride as u32),
                Arg::U32(matches!(kind, NormKind::L2) as u32),
                Arg::F32(eps),
            ],
        )
    }

    fn add(&mut self, a: View, b: View, y: View, n: usize) -> Result<()> {
        self.enter()?;
        let args = [Arg::Ptr(self.ptr_f32(a, n)?), Arg::Ptr(self.ptr_f32(b, n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32)];
        self.launch_1d("add_f32", n, 256, &args)
    }

    fn silu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()> {
        self.enter()?;
        let args = [Arg::Ptr(self.ptr_f32(gate, n)?), Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32)];
        self.launch_1d("silu_mul", n, 256, &args)
    }

    fn sigmoid_mul(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_groups: usize, dim: usize) -> Result<()> {
        self.enter()?;
        if n_groups == 0 {
            return Ok(());
        }
        let n = n_groups * dim;
        let args = [
            Arg::Ptr(self.ptr_f32(gate, (n_groups - 1) * gate_stride + dim)?),
            Arg::Ptr(self.ptr_f32(x, n)?),
            Arg::Ptr(self.ptr_f32(y, n)?),
            Arg::U32(n_groups as u32),
            Arg::U32(dim as u32),
            Arg::U32(gate_stride as u32),
        ];
        self.launch_1d("sigmoid_mul", n, 256, &args)
    }

    fn rope(&mut self, x: View, cs: View, n_tok: usize, n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        self.enter()?;
        if n_rot % 2 != 0 || n_rot > hd {
            return Err(shape("rope: n_rot must be even and <= hd"));
        }
        let n = n_tok * n_head * (n_rot / 2);
        let args = [
            Arg::Ptr(self.ptr_f32(x, n_tok * n_head * hd)?),
            Arg::Ptr(self.ptr_f32(cs, n_tok * n_rot)?),
            Arg::U32(n_tok as u32),
            Arg::U32(n_head as u32),
            Arg::U32(hd as u32),
            Arg::U32(n_rot as u32),
        ];
        self.launch_1d("rope", n, 256, &args)
    }

    fn store_f16(&mut self, x: View, dst: View, n: usize) -> Result<()> {
        self.enter()?;
        if dst.off % 2 != 0 {
            return Err(shape("store_f16: unaligned destination"));
        }
        let args = [Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr(dst, n * 2)?), Arg::U32(n as u32)];
        self.launch_1d("store_f16", n, 256, &args)
    }

    fn regroup_heads(&mut self, x: View, y: View, n_tok: usize, hd: usize, nk: usize, rep: usize) -> Result<()> {
        self.enter()?;
        let n = n_tok * hd * nk * rep;
        let args = [
            Arg::Ptr(self.ptr_f32(x, n)?),
            Arg::Ptr(self.ptr_f32(y, n)?),
            Arg::U32(n_tok as u32),
            Arg::U32(hd as u32),
            Arg::U32(nk as u32),
            Arg::U32(rep as u32),
        ];
        self.launch_1d("regroup_heads", n, 256, &args)
    }

    // -------------------------------------------------------- attention

    fn attention(&mut self, a: &AttnArgs) -> Result<()> {
        self.enter()?;
        self.attention_impl(a)
    }

    // ---------------------------------------------------- gated delta net

    fn conv_silu(&mut self, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize) -> Result<()> {
        self.enter()?;
        if !(2..=8).contains(&ks) {
            return Err(shape("conv_silu: kernel size must be 2..=8"));
        }
        if n_tok == 0 {
            return Ok(());
        }
        let args = [
            Arg::Ptr(self.ptr_f32(x, n_tok * ch)?),
            Arg::Ptr(self.ptr_f32(state, ch * (ks - 1))?),
            Arg::Ptr(self.ptr_f32(kernel, ch * ks)?),
            Arg::Ptr(self.ptr_f32(y, n_tok * ch)?),
            Arg::U32(n_tok as u32),
            Arg::U32(ch as u32),
            Arg::U32(ks as u32),
        ];
        if n_tok >= self.opts.glue_batch_min_tokens {
            // one thread per (channel, 16 tokens), then the state carry
            self.launch("conv_silu_b", (ch.div_ceil(128) as u32, n_tok.div_ceil(16) as u32), 128, 0, &args)?;
            return self.launch_1d("conv_carry", ch, 128, &[args[0], args[1], args[4], args[5], args[6]]);
        }
        // one thread per channel, sequential over tokens
        self.launch_1d("conv_silu", ch, 128, &args)
    }

    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()> {
        self.enter()?;
        self.gdn_delta_impl(a)
    }

    // ------------------------------------- draft-and-verify decode, MTP head

    fn conv_silu_spec(&mut self, pre: Option<View>, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize, n_keep: usize) -> Result<()> {
        self.enter()?;
        self.conv_silu_spec_impl(pre, x, state, kernel, y, n_tok, ch, ks, n_keep)
    }

    fn gdn_delta_spec(&mut self, a: &GdnSpecArgs) -> Result<()> {
        self.enter()?;
        self.gdn_delta_spec_impl(a)
    }

    fn load_q6k(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<Q6Mat> {
        self.enter()?;
        self.load_q6k_impl(data, rows, cols)
    }

    fn linear_q6k(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        self.enter()?;
        self.linear_q6k_impl(w, x, outs, n_tok, add)
    }

    fn argmax(&mut self, x: View, n: usize) -> Result<u32> {
        self.enter()?;
        self.argmax_impl(x, n)
    }

    fn attention_pair(&mut self, a: &AttnArgs) -> Result<()> {
        self.enter()?;
        self.attention_pair_impl(a)
    }

    fn top_candidates(&mut self, x: View, n: usize, k: usize) -> Result<Vec<(u32, f32)>> {
        self.enter()?;
        match self.top_candidates_impl(x, n, k)? {
            Some(v) => Ok(v),
            None => crate::host::top_candidates(&self.download_f32(x, n)?, k),
        }
    }

    // ------------------------------------------------ K-quant, gemma4 glue

    fn load_kquant(&mut self, data: &[u8], ggml_type: u32, rows: usize, cols: usize) -> Result<KqMat> {
        self.enter()?;
        self.load_kquant_impl(data, ggml_type, rows, cols)
    }

    fn linear_kquant(&mut self, w: &KqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_kquant_impl(w, x, y, n_tok)
    }

    fn embed_kquant(&mut self, table: &KqMat, ids: &[u32], y: View) -> Result<()> {
        self.enter()?;
        self.embed_kquant_impl(table, ids, y)
    }

    fn attention_window(&mut self, a: &AttnArgs, window: usize) -> Result<()> {
        self.enter()?;
        self.attention_window_impl(a, window)
    }

    fn gelu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()> {
        self.enter()?;
        let args = [Arg::Ptr(self.ptr_f32(gate, n)?), Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32)];
        self.launch_1d("gelu_mul", n, 256, &args)
    }

    fn scale(&mut self, x: View, y: View, n: usize, s: f32) -> Result<()> {
        self.enter()?;
        let args = [Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32), Arg::F32(s)];
        self.launch_1d("scale_f32", n, 256, &args)
    }

    // ---- fused glue ops (gemma4): one launch each, see `nv/gemma_fused.rs`
    fn norm_add_norm(&mut self, t: View, post: View, x: View, s: f32, next: Option<(View, View)>, n_tok: usize, dim: usize, eps: f32) -> Result<()> {
        self.enter()?;
        self.norm_add_norm_impl(t, post, x, s, next, n_tok, dim, eps)
    }

    fn attn_prep(&mut self, a: &crate::AttnPrepArgs) -> Result<()> {
        self.enter()?;
        self.attn_prep_impl(a)
    }

    fn geglu_rows(&mut self, gu: View, y: View, n_tok: usize, dim: usize) -> Result<()> {
        self.enter()?;
        self.geglu_rows_impl(gu, y, n_tok, dim)
    }

    fn round_q8(&mut self, x: View, n: usize, block: usize) -> Result<()> {
        self.enter()?;
        self.round_q8_impl(x, n, block)
    }

    fn linear_kquant_q8(&mut self, w: &KqMat, x: View, y: View, n_tok: usize, block: usize) -> Result<()> {
        self.enter()?;
        if block == 32 {
            // one warp per block of 32 where the kernels stage the activations
            return self.linear_kquant_q8_impl(w, x, y, n_tok, true);
        }
        // any other block: round a scratch copy with the separate kernel
        let n = n_tok * w.cols;
        if block == 0 || w.cols % block != 0 {
            return Err(crate::Error::Shape("linear_kquant_q8: the block must divide the matrix's columns".into()));
        }
        if n == 0 {
            return Ok(());
        }
        let tmp: View = self.scratch("kq_q8_x", n * 4)?.into();
        self.copy(x, tmp, n * 4)?;
        self.round_q8_impl(tmp, n, block)?;
        self.linear_kquant_impl(w, tmp, y, n_tok)
    }

    // ---- one-token products that finish their rows in the CTA (`kq_rows`)
    fn linear_kquant_multi(&mut self, mats: &[(&KqMat, View)], x: View, n_tok: usize, q8: Option<usize>) -> Result<()> {
        self.enter()?;
        let ws: Vec<&KqMat> = mats.iter().map(|m| m.0).collect();
        if n_tok == 1 && matches!(q8, None | Some(32)) && self.kq_rows_ok(&ws) {
            return self.kq_rows_launch(mats, x, q8.is_some(), false);
        }
        if q8 == Some(32) && n_tok >= self.opts.kq_i8_min_tokens && n_tok > 1 {
            // integer tensor-core kernels: one activation record for all
            // the matrices planned with the same fragment count
            let mut have = None;
            for (w, y) in mats {
                self.linear_kq_i8_shared(w, x, *y, n_tok, &mut have)?;
            }
            return Ok(());
        }
        for (w, y) in mats {
            match q8 {
                Some(block) => self.linear_kquant_q8(w, x, *y, n_tok, block)?,
                None => self.linear_kquant(w, x, *y, n_tok)?,
            }
        }
        Ok(())
    }

    fn ffn_geglu_kquant(&mut self, gu: &KqMat, x: View, tmp: View, act: View, n_tok: usize, q8: Option<usize>) -> Result<()> {
        self.enter()?;
        if gu.rows % 2 != 0 {
            return Err(crate::Error::Shape("ffn_geglu_kquant: the stacked matrix needs an even number of rows".into()));
        }
        if n_tok == 1 && matches!(q8, None | Some(32)) && gu.rows % 64 == 0 && self.kq_rows_ok(&[gu]) {
            // gate and up rows of a chunk in one CTA, GEGLU in its tail
            self.ptr_f32(tmp, gu.rows)?;
            return self.kq_rows_launch(&[(gu, act)], x, q8.is_some(), true);
        }
        match q8 {
            Some(block) => self.linear_kquant_q8(gu, x, tmp, n_tok, block)?,
            None => self.linear_kquant(gu, x, tmp, n_tok)?,
        }
        self.geglu_rows(tmp, act, n_tok, gu.rows / 2)
    }
}
