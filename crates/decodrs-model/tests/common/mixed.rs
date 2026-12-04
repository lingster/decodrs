#![allow(dead_code)]
//! A test-only backend for validating device ops one at a time inside the
//! whole `qwen4exp` pass: [`Mixed`] runs everything on a device backend
//! `D`, except a [`Qwen4Ops`] op that `D` does not have yet (it returns
//! `Error::Unavailable`) or that `DECODRS_Q4_CPU_OPS` names (comma list of
//! `mix,mix_q,router,ple,gdn,attn_prep,select,attention`, or `all`; `mix_q` is
//! the whole quantized mixer with exact f32 projections, on host copies of
//! its matrices kept at load): that one runs
//! as its CPU definition on host copies of the buffers it touches (whole
//! buffers, downloaded before the op; the ones it writes uploaded after).
//! Slow for big pools: give the pass a small budget.

use std::collections::HashMap;

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::q4::Qwen4Ops;
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{AttnArgs, Backend, Buf, DType, Error, GdnArgs, NormKind, PtqMat, QLinear, QMat, Result, View};

pub struct Mixed<D: Qwen4Ops> {
    pub d: D,
    pub cpu: CpuBackend,
    /// device buffer -> its host copy
    shadow: HashMap<Buf, Buf>,
    /// device buffers the running CPU op writes
    written: Vec<Buf>,
    /// ops forced onto the CPU
    force: Vec<String>,
    /// (op, ran on the device) of every call, for the report
    pub log: HashMap<&'static str, (usize, usize)>,
    /// device matrix -> its CPU twin (the mixers' matrices, when `mix_q` is forced)
    pub qhost: HashMap<Buf, QMat>,
}

/// The largest matrix (elements) kept as a CPU twin: a mixer's projection.
const MIX_Q_MAX: usize = 264 * 8192;

impl<D: Qwen4Ops> Mixed<D> {
    pub fn new(d: D) -> Self {
        let force = std::env::var("DECODRS_Q4_CPU_OPS").map(|s| s.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default();
        Mixed { d, cpu: CpuBackend::new(), shadow: HashMap::new(), written: Vec::new(), force, log: HashMap::new(), qhost: HashMap::new() }
    }

    /// Force `ops` onto their CPU definitions from now on (replaces
    /// `DECODRS_Q4_CPU_OPS`).
    pub fn set_forced(&mut self, ops: &[&str]) {
        self.force = ops.iter().map(|s| s.to_string()).collect();
    }

    /// Which ops ran where: `op: device calls / cpu calls`.
    pub fn report(&self) -> String {
        let mut v: Vec<String> = self.log.iter().map(|(k, (d, c))| format!("{k}: {d} on device / {c} on CPU")).collect();
        v.sort();
        v.join(", ")
    }

    /// `DECODRS_Q4_CHECK_OPS`: ops (that write no buffer they read:
    /// `select`, `attention`) whose device result is compared with the CPU
    /// definition on the same inputs after every call (after call
    /// `DECODRS_Q4_CHECK_FROM`, counted from 1 per op).
    fn checked(&self, op: &str) -> bool {
        std::env::var("DECODRS_Q4_CHECK_OPS").is_ok_and(|v| v.split(',').any(|x| x.trim() == op))
    }

    /// Run the CPU definition on host copies taken after the device op and
    /// report where the written buffers differ (device stays as it is).
    fn check<A>(&mut self, op: &'static str, a: &A, map: impl FnOnce(&mut Self, &A) -> Result<()>) -> Result<()> {
        self.written.clear();
        map(self, a)?;
        let call = self.log[op].0;
        for b in std::mem::take(&mut self.written) {
            let n = self.d.size_of(b)?;
            let (mut dv, mut hv) = (vec![0u8; n], vec![0u8; n]);
            self.d.download(b.at(0), &mut dv)?;
            self.cpu.download(self.shadow[&b].at(0), &mut hv)?;
            let (mut words, mut worst, mut at, mut scale) = (0usize, 0f32, 0usize, 0f32);
            for (i, (x, y)) in dv.chunks_exact(4).zip(hv.chunks_exact(4)).enumerate() {
                if x != y {
                    words += 1;
                    let (x, y) = (f32::from_le_bytes(x.try_into().unwrap()), f32::from_le_bytes(y.try_into().unwrap()));
                    if (x - y).abs() > worst {
                        (worst, at) = ((x - y).abs(), i);
                    }
                }
                scale = scale.max(f32::from_le_bytes(y.try_into().unwrap()).abs());
            }
            if words > 0 {
                eprintln!("check {op} call {call}: {words} words differ; as f32 max |d| {worst:.3e} at word {at} (CPU values up to {scale:.3e})");
            }
        }
        Ok(())
    }

    /// `op` is forced by name (`all` does not count).
    pub fn named(&self, op: &str) -> bool {
        self.force.iter().any(|f| f == op)
    }

    pub fn forced(&self, op: &str) -> bool {
        self.force.iter().any(|f| f == op || f == "all")
    }

    /// `DECODRS_Q4_SEL_DUMP=file`: append the pool ids the device selected for
    /// the call's last row (`n_top` u32, ascending; meaningless while the
    /// row is dense), one line per `q4_select` call.
    pub fn dump_sel(&mut self, n_rows: usize, n_top: usize, sel: View) -> Result<()> {
        let Ok(path) = std::env::var("DECODRS_Q4_SEL_DUMP") else { return Ok(()) };
        let mut b = vec![0u8; n_top * 4];
        self.d.download(sel.add_f32((n_rows - 1) * n_top), &mut b)?;
        let ids: Vec<String> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]).to_string()).collect();
        let line = format!("rows {n_rows}: {}\n", ids.join(" "));
        use std::io::Write;
        std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(line.as_bytes())).map_err(|e| Error::Unavailable(e.to_string()))
    }

    /// The host copy of `v`, refreshed from the device.
    pub fn r(&mut self, v: View) -> Result<View> {
        let n = self.d.size_of(v.buf)?;
        let h = match self.shadow.get(&v.buf) {
            Some(&h) => h,
            None => {
                let h = self.cpu.alloc(n)?;
                self.shadow.insert(v.buf, h);
                h
            }
        };
        let mut bytes = vec![0u8; n];
        self.d.download(v.buf.at(0), &mut bytes)?;
        self.cpu.upload(h.at(0), &bytes)?;
        Ok(h.at(v.off))
    }

    /// [`Self::r`] of a view the op writes.
    pub fn w(&mut self, v: View) -> Result<View> {
        if !self.written.contains(&v.buf) {
            self.written.push(v.buf);
        }
        self.r(v)
    }

    /// Run `dev` on the device, or `cpu` (built from host copies by `map`) on the CPU.
    pub fn run<A>(&mut self, op: &'static str, a: &A, dev: impl FnOnce(&mut D, &A) -> Result<()>, map: impl FnOnce(&mut Self, &A) -> Result<()>) -> Result<()> {
        if !self.forced(op) {
            match dev(&mut self.d, a) {
                Err(Error::Unavailable(_)) => {}
                r => {
                    if self.log.get(op).is_none() {
                        eprintln!("mixed: {op} runs on the device");
                    }
                    self.log.entry(op).or_default().0 += 1;
                    let from = std::env::var("DECODRS_Q4_CHECK_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize);
                    if r.is_ok() && self.checked(op) && self.log[op].0 > from {
                        self.check(op, a, map)?;
                    }
                    return r;
                }
            }
        }
        if self.log.get(op).is_none() {
            eprintln!("mixed: {op} runs as its CPU definition");
        }
        self.log.entry(op).or_default().1 += 1;
        self.written.clear();
        map(self, a)?;
        for b in std::mem::take(&mut self.written) {
            let n = self.d.size_of(b)?;
            let mut bytes = vec![0u8; n];
            self.cpu.download(self.shadow[&b].at(0), &mut bytes)?;
            self.d.upload(b.at(0), &bytes)?;
        }
        Ok(())
    }
}

#[rustfmt::skip]
impl<D: Qwen4Ops> Backend for Mixed<D> {
    fn name(&self) -> &'static str { "mixed" }
    fn alloc(&mut self, bytes: usize) -> Result<Buf> { self.d.alloc(bytes) }
    fn free(&mut self, buf: Buf) -> Result<()> {
        if let Some(h) = self.shadow.remove(&buf) { self.cpu.free(h)?; }
        self.d.free(buf)
    }
    fn size_of(&self, buf: Buf) -> Result<usize> { self.d.size_of(buf) }
    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()> { self.d.upload(dst, data) }
    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()> { self.d.download(src, out) }
    fn copy(&mut self, src: View, dst: View, bytes: usize) -> Result<()> { self.d.copy(src, dst, bytes) }
    fn zero(&mut self, dst: View, bytes: usize) -> Result<()> { self.d.zero(dst, bytes) }
    fn sync(&mut self) -> Result<()> { self.d.sync() }
    fn mem_info(&self) -> Result<(usize, usize)> { self.d.mem_info() }
    fn reserve_weights(&mut self, bytes: usize) -> Result<()> { self.d.reserve_weights(bytes) }
    fn place_hint(&mut self, part: usize, parts: usize) -> Result<()> { self.d.place_hint(part, parts) }
    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> { self.d.load_ptq1_0(data, rows, cols) }
    fn linear_ptq1_0(&mut self, w: &PtqMat, x: View, y: View, n: usize) -> Result<()> { self.d.linear_ptq1_0(w, x, y, n) }
    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n: usize) -> Result<()> { self.d.linear_ptq1_0_split(w, x, outs, n) }
    fn linear_dense(&mut self, w: View, t: DType, rows: usize, cols: usize, x: View, y: View, n: usize) -> Result<()> { self.d.linear_dense(w, t, rows, cols, x, y, n) }
    fn embed_ptq1_0(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()> { self.d.embed_ptq1_0(table, cols, ids, y) }
    fn hadamard(&mut self, x: View, y: View, n: usize, width: usize, block: usize, signs: Option<View>, after: bool) -> Result<()> { self.d.hadamard(x, y, n, width, block, signs, after) }
    fn norm(&mut self, k: NormKind, x: View, xs: usize, y: View, g: usize, dim: usize, w: Option<View>, eps: f32) -> Result<()> { self.d.norm(k, x, xs, y, g, dim, w, eps) }
    fn add(&mut self, a: View, b: View, y: View, n: usize) -> Result<()> { self.d.add(a, b, y, n) }
    fn silu_mul(&mut self, g: View, x: View, y: View, n: usize) -> Result<()> { self.d.silu_mul(g, x, y, n) }
    fn sigmoid_mul(&mut self, g: View, gs: usize, x: View, y: View, n: usize, dim: usize) -> Result<()> { self.d.sigmoid_mul(g, gs, x, y, n, dim) }
    fn rope(&mut self, x: View, cs: View, n: usize, nh: usize, hd: usize, nr: usize) -> Result<()> { self.d.rope(x, cs, n, nh, hd, nr) }
    fn store_f16(&mut self, x: View, dst: View, n: usize) -> Result<()> { self.d.store_f16(x, dst, n) }
    fn regroup_heads(&mut self, x: View, y: View, n: usize, hd: usize, nk: usize, rep: usize) -> Result<()> { self.d.regroup_heads(x, y, n, hd, nk, rep) }
    fn attention(&mut self, a: &AttnArgs) -> Result<()> { self.d.attention(a) }
    fn conv_silu(&mut self, x: View, st: View, k: View, y: View, n: usize, ch: usize, ks: usize) -> Result<()> { self.d.conv_silu(x, st, k, y, n, ch, ks) }
    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()> { self.d.gdn_delta(a) }
    fn set_verify_uploads(&mut self, on: bool) { self.d.set_verify_uploads(on) }
    fn set_upload_label(&mut self, l: &str) { self.d.set_upload_label(l) }
    fn upload_verified(&mut self, dst: View, data: &[u8], what: &str) -> Result<()> { self.d.upload_verified(dst, data, what) }
    fn verify_resident(&mut self) -> Result<(usize, Vec<String>)> { self.d.verify_resident() }
    fn load_qmat(&mut self, f: QFmt, data: &[u8], rows: usize, cols: usize, n: usize, s: Option<&[f32]>) -> Result<QMat> {
        let w = self.d.load_qmat(f, data, rows, cols, n, s)?;
        if n == 1 && rows * cols <= MIX_Q_MAX && self.named("mix_q") {
            let h = self.cpu.load_qmat(f, data, rows, cols, n, s)?;
            assert!(self.qhost.insert(w.buf, h).is_none(), "one buffer per matrix");
        }
        Ok(w)
    }
    fn linear_q(&mut self, w: &QMat, x: View, y: View, n: usize) -> Result<()> { self.d.linear_q(w, x, y, n) }
    fn linear_q_many(&mut self, ops: &[QLinear], n: usize) -> Result<()> { self.d.linear_q_many(ops, n) }
    fn linear_q_experts(&mut self, w: &QMat, x: View, ps: bool, ids: View, k: usize, y: View, n: usize) -> Result<()> { self.d.linear_q_experts(w, x, ps, ids, k, y, n) }
    fn load_qmat_glu(&mut self, f: QFmt, g: &[u8], u: &[u8], nff: usize, cols: usize, n: usize) -> Result<QMat> { self.d.load_qmat_glu(f, g, u, nff, cols, n) }
    fn linear_q_experts_glu(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n: usize) -> Result<()> { self.d.linear_q_experts_glu(w, x, ids, k, act, n) }
    fn linear_q_glu(&mut self, w: &QMat, x: View, act: View, n: usize) -> Result<()> { self.d.linear_q_glu(w, x, act, n) }
    fn linear_q_glu_down(&mut self, g: &QMat, u: &QMat, dn: &QMat, x: View, gu: View, y: View, n: usize) -> Result<()> { self.d.linear_q_glu_down(g, u, dn, x, gu, y, n) }
    fn top_candidates(&mut self, x: View, n: usize, k: usize) -> Result<Vec<(u32, f32)>> { self.d.top_candidates(x, n, k) }
    fn argmax(&mut self, x: View, n: usize) -> Result<u32> { self.d.argmax(x, n) }
    fn top_candidates_rows(&mut self, x: View, n: usize, k: usize, r: usize) -> Result<Vec<Vec<(u32, f32)>>> { self.d.top_candidates_rows(x, n, k, r) }
}
