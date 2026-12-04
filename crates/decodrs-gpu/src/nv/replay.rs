//! The recorded pass ("pass replay"): with it on, [`NvBackend::launch`]
//! does not call `cuLaunchKernel` but appends the launch to a list; the
//! list is flushed before any other stream-ordered driver call (a copy, a
//! memset, an event, a sync, a free: the `cu!` macro does it), so the
//! device sees the same operations in the same order. A flush replays the
//! list as one driver-API graph: the first time a sequence of kernels and
//! shapes is seen, it is built and instantiated; later flushes of the same
//! sequence update the arguments that changed
//! (`cuGraphExecKernelNodeSetParams`) and relaunch the instantiated graph.
//!
//! Determinism: a replay runs the same kernels, grids and argument values,
//! in the same stream order, as the direct launches would; the results are
//! the same bits (tests/pass_replay.rs). The models' op calls do not change.

use super::graph::{GraphChain, Launch};
use super::{Arg, NvBackend};
use crate::Result;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// Shorter sequences are launched directly (a graph launch costs about as
/// much as a few kernel launches).
const MIN_GRAPH: usize = 4;
/// Instantiated graphs kept (by sequence of kernels and shapes).
const CACHE_MAX: usize = 64;

/// State of the recorded pass.
#[derive(Default)]
pub struct Replay {
    pending: Vec<Launch>,
    cache: HashMap<u64, GraphChain>,
    pub stats: ReplayStats,
}

/// What the recorder did (for measurements and tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplayStats {
    /// flushes replayed from an instantiated graph
    pub replays: u64,
    /// graphs built and instantiated
    pub builds: u64,
    /// kernel nodes whose arguments were updated before a replay
    pub updated_nodes: u64,
    /// launches issued directly (short flushes)
    pub direct: u64,
}

/// Whether a driver call must see the deferred launches first: everything
/// stream-ordered or synchronising, not the launch / graph / attribute /
/// context calls the recorder itself makes.
pub(crate) fn orders_stream(call: &str) -> bool {
    !(call.contains("launch_kernel") || call.contains("graph_") || call.contains("func_set_attribute") || call.contains("module_get_function") || call.contains("ctx_set_current") || call.contains("mem_get_info"))
}

fn signature(ls: &[Launch]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for l in ls {
        (l.name, l.grid, l.block, l.smem, l.args.len()).hash(&mut h);
    }
    ls.len().hash(&mut h);
    h.finish()
}

impl NvBackend {
    /// Turn the recorded pass on or off (off flushes what is pending).
    pub fn set_pass_replay(&mut self, on: bool) -> Result<()> {
        self.flush_deferred()?;
        self.replay = if on { Some(Replay::default()) } else { None };
        Ok(())
    }

    /// What the recorder did so far (`None`: off).
    pub fn replay_stats(&self) -> Option<ReplayStats> {
        self.replay.as_ref().map(|r| r.stats)
    }

    /// Record a launch instead of issuing it (`true`), when on.
    pub(crate) fn defer_launch(&mut self, name: &'static str, grid: (u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<bool> {
        if self.replay.is_none() {
            return Ok(false);
        }
        self.func(name)?;
        let l = Launch::new(name, grid, block, smem, args);
        self.replay.as_mut().unwrap().pending.push(l);
        Ok(true)
    }

    /// Issue the deferred launches (a replayed graph, or directly).
    pub(crate) fn flush_deferred(&mut self) -> Result<()> {
        let Some(rep) = self.replay.as_mut() else { return Ok(()) };
        if rep.pending.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut rep.pending);
        // the launches go out with the recorder off (no recursion)
        let mut rep = self.replay.take().unwrap();
        let r = self.issue(&mut rep, pending);
        self.replay = Some(rep);
        r
    }

    fn issue(&mut self, rep: &mut Replay, pending: Vec<Launch>) -> Result<()> {
        if pending.len() < MIN_GRAPH {
            rep.stats.direct += pending.len() as u64;
            for l in &pending {
                let args: Vec<Arg> = l.args.iter().map(|v| Arg::Ptr(*v)).collect();
                self.launch(l.name, l.grid, l.block, l.smem, &args)?;
            }
            return Ok(());
        }
        let key = signature(&pending);
        if let Some(mut g) = rep.cache.remove(&key) {
            for (i, l) in pending.into_iter().enumerate() {
                if g.launches[i].args != l.args {
                    self.graph_set_args(&mut g, i, l)?;
                    rep.stats.updated_nodes += 1;
                }
            }
            self.graph_replay(&g)?;
            rep.stats.replays += 1;
            rep.cache.insert(key, g);
            return Ok(());
        }
        let g = self.graph_chain(pending)?;
        self.graph_replay(&g)?;
        rep.stats.builds += 1;
        if rep.cache.len() >= CACHE_MAX {
            // drop an arbitrary entry (its graph may still run: destroy after a sync)
            let k = *rep.cache.keys().next().unwrap();
            let old = rep.cache.remove(&k).unwrap();
            self.graph_free(old)?;
        }
        rep.cache.insert(key, g);
        Ok(())
    }
}
