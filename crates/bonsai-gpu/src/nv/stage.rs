//! Asynchronous host -> device uploads through a pinned staging ring, and
//! the raw handles the two-device backend (`crate::nv2`) needs. Nothing here
//! is used by the single-device path.

use std::ffi::c_void;

use super::ffi::*;
use super::{cu, NvBackend};
use crate::{Result, View};

/// Size of the staging ring; uploads larger than half of it go synchronously.
const STAGE_BYTES: usize = 64 << 20;

pub(crate) struct Stage {
    pub ptr: *mut c_void,
    used: usize,
}

impl Default for Stage {
    fn default() -> Self {
        Stage { ptr: std::ptr::null_mut(), used: 0 }
    }
}

impl Stage {
    /// The device has drained: the whole ring is free again.
    pub(crate) fn reset(&mut self) {
        self.used = 0;
    }
}

impl NvBackend {
    /// The driver context of this backend.
    pub(crate) fn raw_ctx(&self) -> CUcontext {
        self.ctx
    }

    /// [`Backend::upload`](crate::Backend::upload) that does not wait for the
    /// device: the bytes are copied to pinned memory and the transfer is
    /// queued behind the ops already issued. (A synchronous upload waits for
    /// the device to drain, which would stall the other device's feed.)
    pub(crate) fn upload_staged(&mut self, dst: View, data: &[u8]) -> Result<()> {
        if data.len() > STAGE_BYTES / 2 {
            return self.upload_impl(dst, data);
        }
        self.enter()?;
        if data.is_empty() {
            return Ok(());
        }
        let p = self.ptr(dst, data.len())?;
        if self.stage.ptr.is_null() {
            let mut h = std::ptr::null_mut();
            cu!(self, (self.cu.mem_alloc_host)(&mut h, STAGE_BYTES));
            self.stage.ptr = h;
        }
        if self.stage.used + data.len() > STAGE_BYTES {
            // queued transfers may still read the ring: drain before reuse
            cu!(self, (self.cu.ctx_synchronize)());
            self.stage.used = 0;
        }
        let at = unsafe { (self.stage.ptr as *mut u8).add(self.stage.used) };
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), at, data.len()) };
        self.stage.used += (data.len() + 63) & !63;
        cu!(self, (self.cu.memcpy_htod_async)(p, at as *const c_void, data.len(), std::ptr::null_mut()));
        Ok(())
    }
}
