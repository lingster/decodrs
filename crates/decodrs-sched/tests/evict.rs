//! Eviction order under the measured agentic workload (`common::agentbench`):
//! a run must not lose prefixes it still needs, neither to its own
//! checkpoints nor to those a finished run left in the pool.

mod common;

use common::agentbench::{run, scheduler};

#[test]
fn a_second_run_evaluates_no_more_than_the_first() {
    // The first run leaves the pool full of checkpoints the second (another
    // salt) cannot use: they must go before the second run's own.
    let (mut s, mut fake) = scheduler();
    let first = run(&mut s, &mut fake, 1);
    let second = run(&mut s, &mut fake, 2);
    eprintln!("first run: {} evaluated: {}", first.evaluated(), first.report());
    eprintln!("second run: {} evaluated: {}", second.evaluated(), second.report());
    assert!(second.evaluated() <= first.evaluated(), "second run evaluated {} prompt tokens, the first {}", second.evaluated(), first.evaluated());
}

#[test]
fn a_conversation_resumes_after_its_subagents_ran() {
    // The lead agent's conversation is idle while six subagents take five
    // turns each. Its next request must not start from position 0: what the
    // pool gave up of it is at most its last turn.
    let (mut s, mut fake) = scheduler();
    let r = run(&mut s, &mut fake, 1);
    eprintln!("{} evaluated: {}", r.evaluated(), r.report());
    let (resumed, last_turn) = (r.turn("lead.2").cached, r.turn("lead.0").prompt_len);
    assert!(resumed + 1 >= last_turn, "lead.2 resumed at {resumed}: {}", r.report());
    // and no subagent turn starts over either
    for t in r.0.iter().filter(|t| t.name.starts_with("sub") && !t.name.ends_with(".0")) {
        assert!(t.cached >= 11851, "{} resumed at {}", t.name, t.cached);
    }
}
