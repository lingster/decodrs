//! Replay a synthetic burst of subagents against the fake model with an
//! assumed cost model, to explore the design's open questions (page size,
//! checkpoint count, row caps). **Simulation, not measurement.**
//!
//! ```text
//! cargo run --release -p decodrs-sched --example sim -- --n 6 --prefix 15000 --page 256
//! ```
//!
//! Each of `n` subagents sends `prefix` shared tokens (system prompt and
//! tools, ending with a message boundary), `private` tokens of its own and
//! the generation prefix, and generates `output` tokens. With `--rounds R`
//! each comes back `--tool-s` seconds after finishing with its conversation
//! plus a `tool`-token tool result, R times in all.
//!
//! Cost model: a pass of `r` rows takes `a + b * r` seconds; page and state
//! copies run at `copy-gbs` GB/s. The defaults put a one-row pass at 10.75 ms
//! (93 tok/s decode today) and a 256-row pass at 202 ms (1,262 tok/s prefill
//! today). Memory defaults are design section 3: 69,632 B of KV per position
//! (16 layers x K+V x 1024 f16 + 4 KiB for the draft head), 156.9 MB of
//! recurrent state, and a pool equal to today's largest single context
//! (40,018 positions + one state).

use std::sync::{Arc, Mutex};

use decodrs_api::GenParams;
use decodrs_sched::fake::{is_eog, CostModel, FakeBatchForward, FakeConfig, BND, EOG};
use decodrs_sched::{BatchForward, Clock, Finished, SchedConfig, Scheduler, TokenSink, VirtualClock};

struct Args {
    n: usize,
    prefix: usize,
    private: usize,
    output: usize,
    rounds: usize,
    tool: usize,
    tool_s: f64,
    page: usize,
    a: f64,
    b: f64,
    copy_gbs: f64,
    budget: u64,
    pos_bytes: u64,
    state_bytes: u64,
    chunk: usize,
    row_cap: usize,
    mixed_cap: usize,
    draft_below: usize,
    max_live: usize,
    interval: usize,
    max_ckpt: usize,
    min_gain: usize,
    no_cache: bool,
    no_state: bool,
}

impl Default for Args {
    fn default() -> Self {
        let pos_bytes = 65_536 + 4_096;
        let state_bytes = 156_913_664;
        Self {
            n: 6,
            prefix: 15_000,
            private: 500,
            output: 200,
            rounds: 1,
            tool: 300,
            tool_s: 2.0,
            page: 256,
            a: 0.010,
            b: 0.000_754,
            copy_gbs: 400.0,
            budget: 40_018 * (65_792 + 4_096) + state_bytes,
            pos_bytes,
            state_bytes,
            chunk: 256,
            row_cap: 256,
            mixed_cap: 64,
            draft_below: 4,
            max_live: 16,
            interval: 4096,
            max_ckpt: 64,
            min_gain: 256,
            no_cache: false,
            no_state: false,
        }
    }
}

fn parse() -> Args {
    let mut a = Args::default();
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let k = v[i].trim_start_matches("--").to_string();
        let mut val = || {
            i += 1;
            v.get(i).unwrap_or_else(|| panic!("--{k} needs a value")).clone()
        };
        match k.as_str() {
            "n" => a.n = val().parse().unwrap(),
            "prefix" => a.prefix = val().parse().unwrap(),
            "private" => a.private = val().parse().unwrap(),
            "output" => a.output = val().parse().unwrap(),
            "rounds" => a.rounds = val().parse().unwrap(),
            "tool" => a.tool = val().parse().unwrap(),
            "tool-s" => a.tool_s = val().parse().unwrap(),
            "page" => a.page = val().parse().unwrap(),
            "a" => a.a = val().parse().unwrap(),
            "b" => a.b = val().parse().unwrap(),
            "copy-gbs" => a.copy_gbs = val().parse().unwrap(),
            "budget" => a.budget = val().parse().unwrap(),
            "chunk" => a.chunk = val().parse().unwrap(),
            "row-cap" => a.row_cap = val().parse().unwrap(),
            "mixed-cap" => a.mixed_cap = val().parse().unwrap(),
            "draft-below" => a.draft_below = val().parse().unwrap(),
            "max-live" => a.max_live = val().parse().unwrap(),
            "interval" => a.interval = val().parse().unwrap(),
            "max-ckpt" => a.max_ckpt = val().parse().unwrap(),
            "min-gain" => a.min_gain = val().parse().unwrap(),
            "no-cache" => a.no_cache = true,
            "no-state" => a.no_state = true,
            "help" | "h" => {
                println!("see the source header for options");
                std::process::exit(0);
            }
            _ => panic!("unknown option --{k}"),
        }
        i += 1;
    }
    a
}

#[derive(Default)]
struct Slot {
    tokens: Vec<u32>,
    done: Option<Finished>,
}

struct Sink(Arc<Mutex<Slot>>);

impl TokenSink for Sink {
    fn token(&mut self, t: u32) -> bool {
        self.0.lock().unwrap().tokens.push(t);
        true
    }
    fn done(&mut self, r: Result<Finished, String>) {
        self.0.lock().unwrap().done = Some(r.expect("request failed"));
    }
}

/// Next arrival time, prompt, rounds sent, the running turn.
type Agent = (f64, Vec<u32>, usize, Option<Arc<Mutex<Slot>>>);

fn toks(seed: u64, n: usize) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            2 + (x % 42) as u32
        })
        .collect()
}

fn main() {
    let a = parse();
    let clock = Arc::new(VirtualClock::default());
    let fc = FakeConfig {
        n_vocab: 48,
        n_ctx: 131_072,
        max_rows: a.row_cap,
        page_size: a.page,
        page_bytes: a.page as u64 * a.pos_bytes,
        state_bytes: if a.no_state { 0 } else { a.state_bytes },
        budget_bytes: a.budget,
        draft_accuracy: Some(70),
        eog_every: 0,
    };
    let (fake, log) = FakeBatchForward::new(fc);
    log.lock().unwrap().keep_passes = false;
    let mut fake = fake.with_cost(CostModel { pass_s: a.a, row_s: a.b, copy_bytes_per_s: a.copy_gbs * 1e9 }, clock.clone());
    let cfg = SchedConfig {
        prefill_chunk: a.chunk,
        row_cap: a.row_cap,
        mixed_row_cap: a.mixed_cap,
        draft_below: a.draft_below,
        max_live: a.max_live,
        snapshot_interval: a.interval,
        tail_window: 32,
        min_finish_save: 64,
        branch_min_gain: a.min_gain,
        max_checkpoints: a.max_ckpt,
        decode_reserve: a.output.max(1),
        boundary: vec![EOG, BND],
        check_invariants: false,
        prefill_first: false,
    };
    let mut s = Scheduler::new(fake.caps(), cfg, Arc::new(is_eog), clock.clone());
    let mut shared = toks(1, a.prefix.saturating_sub(1));
    shared.push(BND);
    let params = GenParams { max_tokens: a.output, temperature: 0.0, cache_prompt: !a.no_cache, draft: true, ..Default::default() };
    // per subagent: (next arrival time, prompt, round, its slot)
    let mut agents: Vec<Agent> = (0..a.n)
        .map(|i| {
            let mut p = shared.clone();
            p.extend(toks(100 + i as u64, a.private));
            p.push(BND);
            p.extend([45, 46, 47]);
            (0.0, p, 0, None)
        })
        .collect();
    let mut finished: Vec<Finished> = Vec::new();
    loop {
        let now = clock.now();
        for (i, ag) in agents.iter_mut().enumerate() {
            // a finished turn: come back with a tool result
            if let Some(slot) = &ag.3 {
                let mut sl = slot.lock().unwrap();
                if let Some(f) = sl.done.take() {
                    finished.push(f);
                    ag.1.extend(&sl.tokens);
                    ag.1.push(BND);
                    ag.1.extend(toks(1000 + (i * 100 + ag.2) as u64, a.tool));
                    ag.1.push(BND);
                    ag.1.extend([45, 46, 47]);
                    ag.0 = now + a.tool_s;
                    drop(sl);
                    ag.3 = None;
                }
            }
            if ag.3.is_none() && ag.2 < a.rounds && ag.0 <= now {
                let slot = Arc::new(Mutex::new(Slot::default()));
                s.submit(ag.1.clone(), params.clone(), Box::new(Sink(slot.clone()))).expect("valid");
                ag.3 = Some(slot);
                ag.2 += 1;
            }
        }
        if s.is_idle() {
            let next = agents.iter().filter(|g| g.3.is_none() && g.2 < a.rounds).map(|g| g.0).fold(f64::INFINITY, f64::min);
            if next.is_infinite() {
                break;
            }
            clock.advance((next - now).max(0.0));
            continue;
        }
        s.step(&mut fake);
    }
    let st = s.stats().clone();
    let total = clock.now();
    let l = log.lock().unwrap();
    println!("SIMULATION (assumed cost model a={} s + b={} s/row; not a measurement)", a.a, a.b);
    println!(
        "subagents {} x rounds {}, shared prefix {}, private {}, output {}, page {} positions ({:.1} MB), pool {:.2} GB, state {:.1} MB",
        a.n,
        a.rounds,
        a.prefix,
        a.private,
        a.output,
        a.page,
        (a.page as u64 * a.pos_bytes) as f64 / 1e6,
        a.budget as f64 / 1e9,
        if a.no_state { 0.0 } else { a.state_bytes as f64 / 1e6 }
    );
    println!("total time            {total:.2} s");
    let gen: usize = finished.iter().map(|f| f.stats.completion_tokens).sum();
    println!("generated tokens      {gen} ({:.1} tok/s over the task)", gen as f64 / total);
    println!("passes                {} (prefill rows {}, decode rows {}, draft rows {}, accepted {})", st.passes, st.prefill_rows, st.decode_rows, st.draft_rows, st.drafts_accepted);
    println!("cache hit rate        {:.1}% ({} of {} prompt tokens)", 100.0 * st.cached_tokens as f64 / st.prompt_tokens.max(1) as f64, st.cached_tokens, st.prompt_tokens);
    println!("peak memory           {:.2} GB of {:.2} GB (fake's view {:.2} GB)", s.allocator().peak_bytes() as f64 / 1e9, a.budget as f64 / 1e9, l.peak_bytes as f64 / 1e9);
    println!("checkpoints           made {}, peak held {}, held at end {}, evicted {}", st.checkpoints_made, st.peak_checkpoints, s.tree().len(), st.evictions);
    println!("live peak / waits     {} / {} prefix waits, {} preemptions, page copies {}, state copies {}", st.peak_live, st.prefix_waits, st.preemptions, l.page_copies, l.state_copies);
    let ttft: Vec<f64> = finished.iter().filter_map(|f| f.counters.ttft_s).collect();
    let q: Vec<f64> = finished.iter().map(|f| f.counters.queue_s).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let max = |v: &[f64]| v.iter().cloned().fold(0.0, f64::max);
    println!("ttft mean / max       {:.2} / {:.2} s; queue mean / max {:.2} / {:.2} s", mean(&ttft), max(&ttft), mean(&q), max(&q));
    println!("rows per pass         (rows: passes)");
    let buckets = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 255), (256, usize::MAX)];
    for (lo, hi) in buckets {
        let c: usize = st.rows_hist.iter().enumerate().filter(|(r, _)| *r >= lo && *r <= hi).map(|(_, c)| c).sum();
        if c > 0 {
            let label = if hi == usize::MAX { format!("{lo}+") } else if lo == hi { format!("{lo}") } else { format!("{lo}-{hi}") };
            println!("  {label:>8}: {c}");
        }
    }
}
