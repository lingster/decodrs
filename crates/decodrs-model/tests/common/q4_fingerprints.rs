#![allow(dead_code)]
//! Recorded logit fingerprints of the real-file gates (one tracked fixture
//! per build): a run whose bits differ from the record prints a loud line
//! naming the prompt and both values, and fails when
//! `DECODRS_Q4_STRICT_FINGERPRINTS=1` (regression runs set it; by default a
//! kernel change that moves bits only warns, and updates the fixture
//! deliberately). The gates' tolerances do not catch a silently corrupted
//! run (docs/qwen4-35b-accuracy.md); equal bits do.

use std::sync::OnceLock;

use serde_json::Value;

fn recorded(kind: &str) -> &'static Value {
    static F: OnceLock<[Value; 3]> = OnceLock::new();
    let all = F.get_or_init(|| {
        [
            include_str!("../fixtures/qwen4exp/fingerprints_general.json"),
            include_str!("../fixtures/qwen4exp/fingerprints_coder.json"),
            include_str!("../fixtures/qwen4_35b/fingerprints.json"),
        ]
        .map(|s| serde_json::from_str(s).unwrap())
    });
    &all[if kind.starts_with("coder_") { 1 } else if kind.starts_with("a3b_") { 2 } else { 0 }]
}

/// Compare the fingerprint of `name`'s logits on `backend` with the record.
pub fn check(kind: &str, name: &str, backend: &str, fp: u64) {
    let r = recorded(kind);
    if r["backend"].as_str() != Some(backend) {
        return;
    }
    let Some(want) = r["prompts"][name].as_str() else {
        eprintln!("{name}: no recorded fingerprint ({kind})");
        return;
    };
    let got = format!("{fp:016x}");
    if got != want {
        eprintln!("FINGERPRINT MISMATCH: {name} ({kind}, {backend}): recorded {want}, this run {got}");
        assert!(!std::env::var("DECODRS_Q4_STRICT_FINGERPRINTS").is_ok_and(|v| v == "1"), "{name}: fingerprint {got} != recorded {want} (DECODRS_Q4_STRICT_FINGERPRINTS=1)");
    }
}
