//! `impl Backend for NvBackend`: host-side argument checking and kernel
//! launches. The kernels themselves are in `kernels/*.ptx`.

use std::ffi::c_void;

use super::{cu, Arg, NvBackend, PtqLayout};
use crate::ptq::{self, BLOCK_BYTES, QK};
use crate::{AttnArgs, Backend, Buf, DType, Error, GdnArgs, NormKind, PtqMat, Result, View};

fn shape(msg: impl Into<String>) -> Error {
    Error::Shape(msg.into())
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
        cu!(self, (self.cu.mem_free)(d.ptr));
        Ok(())
    }

    fn size_of(&self, buf: Buf) -> Result<usize> {
        Ok(self.dev(buf)?.size)
    }

    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()> {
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

    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()> {
        self.enter()?;
        if out.is_empty() {
            return Ok(());
        }
        let p = self.ptr(src, out.len())?;
        cu!(self, (self.cu.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, p, out.len()));
        Ok(())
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

    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        if cols % QK != 0 || rows == 0 || data.len() != ptq::mat_bytes(rows, cols) {
            return Err(shape(format!("ptq1_0 {}x{}: {} bytes", rows, cols, data.len())));
        }
        let layout = self.opts.ptq_layout;
        let buf = self.alloc_raw(data.len(), false)?;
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
        self.linear_ptq1_0_impl(w, x, &[(w.rows, y)], n_tok)
    }

    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_ptq1_0_impl(w, x, outs, n_tok)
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
        let block = if cols < 4096 { 128 } else if n_tok == 1 { 1024 } else { 256 };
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
        // one thread per channel, sequential over tokens
        self.launch_1d("conv_silu", ch, 128, &args)
    }

    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()> {
        self.enter()?;
        self.gdn_delta_impl(a)
    }
}
