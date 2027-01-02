//! Record activations of [`Qwen4Batch`](super::batch::Qwen4Batch) passes to
//! safetensors shards (`docs/recording-activations.md`).
//!
//! Each shard holds one tensor `L{block}.{name}` `[rows][width]` per recorded
//! point, and `token`, `doc`, `pos` (`[rows]` i32) naming every row. Values
//! are f16, except the streams (f32: un-normalised, and their small parts
//! matter) and `moe_ids` (i32).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use decodrs_gpu::host::f32_to_f16;

use super::batch::{TraceFilter, Tracer};

/// Checkpoint names a [`Recorder`] accepts.
pub const POINTS: [&str; 8] = ["hc_mixed_attn", "attn_out", "hc_mixed_ffn", "moe_ids", "moe_wts", "streams_in", "streams_out", "ple_out"];

#[derive(Default)]
struct Column {
    width: usize,
    bytes: Vec<u8>,
    /// Finite values that do not fit in f16.
    overflow: usize,
}

type Columns = Arc<Mutex<BTreeMap<(usize, &'static str), Column>>>;

fn dtype(name: &str) -> (&'static str, usize) {
    match name {
        "moe_ids" => ("I32", 4),
        "streams_in" | "streams_out" | "ple_out" => ("F32", 4),
        _ => ("F16", 2),
    }
}

/// One row of a pass.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub token: u32,
    pub doc: u32,
    pub pos: u32,
}

pub struct Recorder {
    dir: PathBuf,
    points: Vec<(usize, String)>,
    shard_rows: usize,
    shard: usize,
    /// Rows of the pass being evaluated.
    n: Arc<Mutex<usize>>,
    rows: Vec<Row>,
    cols: Columns,
}

impl Recorder {
    /// Record `points` (`(block, name)`) into `dir`, a new shard every `shard_rows` rows.
    pub fn new(dir: impl Into<PathBuf>, points: Vec<(usize, String)>, shard_rows: usize) -> Result<Self, String> {
        if let Some((_, n)) = points.iter().find(|(_, n)| !POINTS.contains(&n.as_str())) {
            return Err(format!("unknown point '{n}' (one of {})", POINTS.join(", ")));
        }
        if points.is_empty() || shard_rows == 0 {
            return Err("nothing to record".into());
        }
        let dir = dir.into();
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(Recorder { dir, points, shard_rows, shard: 0, n: Arc::default(), rows: Vec::new(), cols: Arc::default() })
    }

    /// For `Qwen4Batch::set_trace_filter`.
    pub fn filter(&self) -> Box<TraceFilter> {
        let p = self.points.clone();
        Box::new(move |il, name| p.iter().any(|(l, n)| *l == il && n == name))
    }

    /// For `Qwen4Batch::set_trace`.
    pub fn tracer(&self) -> Box<Tracer> {
        let (cols, n) = (self.cols.clone(), self.n.clone());
        let want = self.filter();
        Box::new(move |il, name, data: &[f32]| {
            if !want(il, name) {
                return;
            }
            let mut cols = cols.lock().unwrap();
            let c = cols.entry((il, name)).or_default();
            c.width = data.len() / (*n.lock().unwrap()).max(1);
            if dtype(name).0 == "F16" {
                for &x in data {
                    let h = f32_to_f16(x);
                    c.overflow += (x.is_finite() && h & 0x7fff == 0x7c00) as usize;
                    c.bytes.extend_from_slice(&h.to_le_bytes());
                }
            } else {
                // moe_ids arrive as the bit patterns of u32 ids: kept as they are
                data.iter().for_each(|x| c.bytes.extend_from_slice(&x.to_le_bytes()));
            }
        })
    }

    /// Name the rows of the next pass, in entry order.
    pub fn begin_pass(&mut self, rows: impl IntoIterator<Item = Row>) {
        let before = self.rows.len();
        self.rows.extend(rows);
        *self.n.lock().unwrap() = self.rows.len() - before;
    }

    /// After the pass: check that every point arrived, and write a full shard.
    pub fn end_pass(&mut self) -> Result<(), String> {
        {
            let cols = self.cols.lock().unwrap();
            for (il, name) in &self.points {
                let c = cols.iter().find(|((l, n), _)| l == il && n == name).map(|(_, c)| c);
                let c = c.ok_or_else(|| format!("block {il} has no '{name}' (ple_out: n-gram block only; streams_out: last block only)"))?;
                if c.bytes.len() != self.rows.len() * c.width * dtype(name).1 {
                    return Err(format!("L{il}.{name}: {} bytes for {} rows", c.bytes.len(), self.rows.len()));
                }
                if c.overflow > 0 {
                    return Err(format!("L{il}.{name}: {} values do not fit in f16", c.overflow));
                }
            }
        }
        if self.rows.len() >= self.shard_rows { self.flush() } else { Ok(()) }
    }

    /// Write the rows held, if any. Call once at the end.
    pub fn flush(&mut self) -> Result<(), String> {
        let n = self.rows.len();
        if n == 0 {
            return Ok(());
        }
        let cols = std::mem::take(&mut *self.cols.lock().unwrap());
        let int = |f: fn(&Row) -> u32| self.rows.iter().flat_map(|r| f(r).to_le_bytes()).collect::<Vec<u8>>();
        // 4-byte tensors first: every tensor stays aligned to its element
        let mut t: Vec<(String, &str, String, Vec<u8>)> = vec![
            ("token".into(), "I32", format!("[{n}]"), int(|r| r.token)),
            ("doc".into(), "I32", format!("[{n}]"), int(|r| r.doc)),
            ("pos".into(), "I32", format!("[{n}]"), int(|r| r.pos)),
        ];
        t.extend(cols.into_iter().map(|((il, name), c)| (format!("L{il}.{name}"), dtype(name).0, format!("[{n},{}]", c.width), c.bytes)));
        t.sort_by_key(|x| x.1 == "F16");
        let (mut head, mut at) = (String::from("{\"__metadata__\":{\"format\":\"pt\"}"), 0);
        for (name, ty, shape, b) in &t {
            head += &format!(",\"{name}\":{{\"dtype\":\"{ty}\",\"shape\":{shape},\"data_offsets\":[{at},{}]}}", at + b.len());
            at += b.len();
        }
        head.push('}');
        head += &" ".repeat(head.len().next_multiple_of(8) - head.len());
        let path = self.dir.join(format!("acts-{:05}.safetensors", self.shard));
        let write = || -> std::io::Result<()> {
            // never overwrite an earlier recording
            let mut f = std::io::BufWriter::new(std::fs::File::create_new(&path)?);
            f.write_all(&(head.len() as u64).to_le_bytes())?;
            f.write_all(head.as_bytes())?;
            t.iter().try_for_each(|x| f.write_all(&x.3))?;
            f.flush()
        };
        write().map_err(|e| format!("{}: {e}", path.display()))?;
        self.shard += 1;
        self.rows.clear();
        Ok(())
    }
}
