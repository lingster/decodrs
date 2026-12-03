//! The controller, conv and element-wise calls of `tests/ink_glue_poison.rs`
//! with guarded inputs, NaN-filled outputs and poisoned registers.
use super::ink::{get, Bufs};
use super::Poison;
use decodrs_gpu::ink::{ConvIn, ConvState, InkControl, InkConv};

/// Object-safe runners on either backend.
pub trait PoisonCtl {
    #[allow(clippy::too_many_arguments)]
    fn controls(&mut self, cur: &[f32], cs: usize, msgs: &[Vec<f32>], ms: usize, ws: &[[Vec<f32>; 3]], post: &[f32], n: usize, rank: usize, r: usize) -> Vec<f32>;
    #[allow(clippy::too_many_arguments)]
    fn conv(&mut self, spans: &[(usize, usize)], x: &[f32], w: &[f32], k: usize, taps: &[f32], res: &[f32], state: &[f32], ch: usize) -> Vec<f32>;
    fn elementwise(&mut self, x: &[f32], gu: &[f32], r: usize) -> Vec<f32>;
}

impl<B: Poison> PoisonCtl for B {
    fn controls(&mut self, cur: &[f32], cs: usize, msgs: &[Vec<f32>], ms: usize, ws: &[[Vec<f32>; 3]], post: &[f32], n: usize, rank: usize, r: usize) -> Vec<f32> {
        let mut b = Bufs::default();
        let cur = b.guarded(self, cur);
        let post = b.guarded(self, post);
        let a: Vec<InkControl> = msgs
            .iter()
            .zip(ws)
            .map(|(m, w)| InkControl {
                n_rows: r,
                n,
                rank,
                cur,
                cur_stride: cs,
                msg: b.guarded(self, m),
                msg_stride: ms,
                down: b.guarded(self, &w[0]),
                gain: b.guarded(self, &w[1]),
                forget: b.guarded(self, &w[2]),
                out: b.nan_out(self, r * n),
                eps: 1e-6,
                post: Some(post),
                post_eps: 1e-6,
            })
            .collect();
        self.poison();
        self.ink_control(&a).unwrap();
        let y = a.iter().flat_map(|c| get(self, c.out, r * n)).collect();
        b.free(self);
        y
    }

    fn conv(&mut self, spans: &[(usize, usize)], x: &[f32], w: &[f32], k: usize, taps: &[f32], res: &[f32], state: &[f32], ch: usize) -> Vec<f32> {
        let mut b = Bufs::default();
        let rows = super::ink::rows(self, &mut b, spans);
        let r = rows.n_rows;
        let xin = if k == 0 { ConvIn::Plain(b.guarded(self, &x[..r * ch])) } else { ConvIn::Weighted { src: b.guarded(self, &x[..r * k * ch]), w: b.guarded(self, &w[..r * k]), k } };
        // 3 state blocks of 3 rows, reversed order, between guards
        let pool = b.guarded(self, state);
        let state = ConvState { pool, blocks: b.u32(self, &[2, 0, 1]), block_bytes: 3 * ch * 4, off: 0 };
        let y = b.nan_out(self, r * ch);
        let a = InkConv { rows: &rows, x: xin, taps: b.guarded(self, taps), state, res: Some(b.guarded(self, &res[..r * ch])), y, channels: ch, n_conv: 4 };
        self.poison();
        self.ink_conv(&a).unwrap();
        let mut out = get(self, y, r * ch);
        out.extend(get(self, pool, 9 * ch));
        b.free(self);
        out
    }

    fn elementwise(&mut self, x: &[f32], gu: &[f32], r: usize) -> Vec<f32> {
        let mut b = Bufs::default();
        let (xv, y) = (b.guarded(self, x), b.nan_out(self, r * 1000));
        let (gv, z) = (b.guarded(self, gu), b.nan_out(self, r * 8 * 36));
        self.poison();
        self.ink_softcap(xv, 1024, y, r, 1000, 30.0).unwrap();
        self.poison();
        self.ink_situ(gv, z, r * 8, 36, 4.0, 25.0).unwrap();
        let mut out = get(self, y, r * 1000);
        out.extend(get(self, z, r * 8 * 36));
        b.free(self);
        out
    }
}
