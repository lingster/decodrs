//! [`QFmt`]: the GGUF weight formats a [`crate::QMat`] can hold, their
//! on-disk block geometry, their scale units, and the device image each one
//! is stored as (`super` has the cell layouts).

use super::{GROUP, TILE};

/// Weight format of a [`crate::QMat`]: the format of the bytes given to
/// `load_qmat` (the backend chooses the image it keeps, [`QFmt::image`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QFmt {
    /// ggml type 8
    Q8_0,
    /// ggml type 40
    Nvfp4,
    /// ggml type 42: 64 weights, one f16 scale, 2-bit codes -1..2
    Q2_0,
    /// ggml type 2
    Q4_0,
    /// ggml type 6
    Q5_0,
    /// ggml type 20
    Iq4Nl,
    /// ggml type 39 (MXFP4: 32 weights, 1B E8M0 exp + 16B E2M1 nibbles)
    Mxfp4,
    /// ggml type 10
    Q2K,
    /// ggml type 11
    Q3K,
    /// ggml type 12
    Q4K,
    /// ggml type 13
    Q5K,
    /// ggml type 14
    Q6K,
    /// ggml type 23
    Iq4Xs,
    /// ggml type 18 (coder experts)
    Iq3Xxs,
    /// ggml type 22 (coder experts)
    Iq2S,
    /// ggml type 21 (coder experts)
    Iq3S,
}

/// Every format, for tests and tables.
pub const ALL: [QFmt; 16] = [QFmt::Q8_0, QFmt::Nvfp4, QFmt::Q2_0, QFmt::Q4_0, QFmt::Q5_0, QFmt::Iq4Nl, QFmt::Mxfp4, QFmt::Q2K, QFmt::Q3K, QFmt::Q4K, QFmt::Q5K, QFmt::Q6K, QFmt::Iq4Xs, QFmt::Iq3Xxs, QFmt::Iq2S, QFmt::Iq3S];

/// Section sizes of a code-plane cell ([`super::kquant`]), per lane (row):
/// code planes of 16 bytes (low bits, then high bits), then 8 bytes of
/// sub-scales (and mins) or of four f16 unit scales, then (K formats) 4
/// bytes holding `d` and `dmin` (f16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KCell {
    /// low-bit planes (2 bits per column: 2 planes, 4 bits: 4)
    pub lo: usize,
    /// high-bit planes (0, 1 or 2)
    pub hi: usize,
    /// a `d` section follows the meta (K formats: integer sub-scales times
    /// d); without it the meta holds the unit scales as f16
    pub dsec: bool,
}

impl KCell {
    pub fn lo_bits(self) -> usize {
        self.lo
    }
    pub fn hi_bits(self) -> usize {
        self.hi
    }
    /// Byte offset of the meta section (8 bytes per lane) in a cell.
    pub fn meta_off(self) -> usize {
        (self.lo + self.hi) * 16 * TILE
    }
    /// Byte offset of the `d` / `dmin` section (4 bytes per lane).
    pub fn d_off(self) -> usize {
        self.meta_off() + 8 * TILE
    }
    pub fn cell_bytes(self) -> usize {
        self.d_off() + if self.dsec { 4 * TILE } else { 0 }
    }
}

impl QFmt {
    /// The format of a ggml type number, if a `QMat` can hold it.
    pub fn from_ggml(t: u32) -> Option<QFmt> {
        ALL.into_iter().find(|f| f.ggml_type() == t)
    }

    pub fn ggml_type(self) -> u32 {
        match self {
            QFmt::Q8_0 => 8,
            QFmt::Nvfp4 => 40,
            QFmt::Q2_0 => 42,
            QFmt::Q4_0 => 2,
            QFmt::Q5_0 => 6,
            QFmt::Iq4Nl => 20,
            QFmt::Mxfp4 => 39,
            QFmt::Q2K => 10,
            QFmt::Q3K => 11,
            QFmt::Q4K => 12,
            QFmt::Q5K => 13,
            QFmt::Q6K => 14,
            QFmt::Iq4Xs => 23,
            QFmt::Iq3Xxs => 18,
            QFmt::Iq2S => 22,
            QFmt::Iq3S => 21,
        }
    }

    /// Weights per on-disk block.
    pub fn block(self) -> usize {
        match self {
            QFmt::Q8_0 | QFmt::Q4_0 | QFmt::Q5_0 | QFmt::Iq4Nl | QFmt::Mxfp4 => 32,
            QFmt::Nvfp4 | QFmt::Q2_0 => 64,
            QFmt::Q2K | QFmt::Q3K | QFmt::Q4K | QFmt::Q5K | QFmt::Q6K | QFmt::Iq4Xs | QFmt::Iq3Xxs | QFmt::Iq2S | QFmt::Iq3S => 256,
        }
    }

    /// Bytes per on-disk block.
    pub fn block_bytes(self) -> usize {
        match self {
            QFmt::Q8_0 => 34,
            QFmt::Nvfp4 => 36,
            QFmt::Q2_0 | QFmt::Q4_0 | QFmt::Iq4Nl => 18,
            QFmt::Mxfp4 => 17,
            QFmt::Q5_0 => 22,
            QFmt::Q2K => 84,
            QFmt::Q3K => 110,
            QFmt::Q4K => 144,
            QFmt::Q5K => 176,
            QFmt::Q6K => 210,
            QFmt::Iq4Xs => 136,
            QFmt::Iq3Xxs => 98,
            QFmt::Iq2S => 82,
            QFmt::Iq3S => 110,
        }
    }

    /// Columns per weight scale (the unit of the integer dot).
    pub fn unit(self) -> usize {
        match self {
            QFmt::Nvfp4 | QFmt::Q2K | QFmt::Q3K | QFmt::Q6K | QFmt::Iq2S => 16,
            _ => 32,
        }
    }

    /// The format subtracts a per-unit minimum (`w = scale * code - min`).
    pub fn has_min(self) -> bool {
        matches!(self, QFmt::Q2K | QFmt::Q4K | QFmt::Q5K)
    }

    /// The device image the NVIDIA backend keeps (every format has its own
    /// today; a format converted exactly to another's image would map here).
    pub fn image(self) -> QFmt {
        self
    }

    /// Sections of a code-plane cell (`None`: another image).
    pub fn kcell(self) -> Option<KCell> {
        let (lo, hi, dsec) = match self {
            QFmt::Q2K => (2, 0, true),
            QFmt::Q3K => (2, 1, true),
            QFmt::Q4K | QFmt::Iq4Xs => (4, 0, true),
            QFmt::Q5K => (4, 1, true),
            QFmt::Q6K => (4, 2, true),
            QFmt::Q4_0 | QFmt::Iq4Nl | QFmt::Mxfp4 => (4, 0, false),
            QFmt::Q5_0 => (4, 1, false),
            _ => return None,
        };
        Some(KCell { lo, hi, dsec })
    }

    /// Bytes of one device cell (32 rows x 128 columns) of the image.
    pub fn cell_bytes(self) -> usize {
        match self.image() {
            QFmt::Q8_0 => 4352,
            QFmt::Nvfp4 => 2304,
            QFmt::Q2_0 => 1152,
            QFmt::Iq3Xxs | QFmt::Iq2S | QFmt::Iq3S => super::iqgrid::cell_bytes(self),
            f => f.kcell().expect("code-plane image").cell_bytes(),
        }
    }

    /// Columns of a matrix must be a multiple of this.
    pub fn col_multiple(self) -> usize {
        self.block().max(GROUP)
    }

    /// On-disk bytes of one row of `cols` weights.
    pub fn row_bytes(self, cols: usize) -> usize {
        cols / self.block() * self.block_bytes()
    }
    /// On-disk bytes of `n_mat` matrices of `rows x cols`.
    pub fn mat_bytes(self, rows: usize, cols: usize, n_mat: usize) -> usize {
        n_mat * rows * self.row_bytes(cols)
    }
    /// Device bytes of one matrix (rows rounded up to whole tiles).
    pub fn device_mat_bytes(self, rows: usize, cols: usize) -> usize {
        rows.div_ceil(TILE) * (cols / GROUP) * self.cell_bytes()
    }
}
