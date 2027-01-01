//! Recorded activations (`qwen4::record`) against the CPU reference's own
//! trace, on the tiny random models: every row of every shard, over chunked
//! passes.

mod common;

use std::collections::BTreeMap;

use common::q4_driver::{tiny_options, Driver};
use common::qwen4_tiny::{tiny_qwen4, tiny_qwen4_a3b, VOCAB};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::host::f16_to_f32;
use decodrs_model::inkling::TraceItem;
use decodrs_model::qwen4::batch::Qwen4Batch;
use decodrs_model::qwen4::record::{Recorder, Row};
use decodrs_model::qwen4::Qwen4Model;

/// `name -> (width, values)` of one shard, appended to `out`.
fn read(path: &std::path::Path, out: &mut BTreeMap<String, Vec<f32>>) -> usize {
    let b = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let h: serde_json::Value = serde_json::from_slice(&b[8..8 + n]).unwrap();
    let mut end = 0;
    for (k, v) in h.as_object().unwrap().iter().filter(|(k, _)| *k != "__metadata__") {
        let at = |i: usize| v["data_offsets"][i].as_u64().unwrap() as usize;
        end = end.max(at(1));
        let d = &b[8 + n + at(0)..8 + n + at(1)];
        let e = out.entry(k.clone()).or_default();
        match v["dtype"].as_str().unwrap() {
            "F16" => e.extend(d.chunks_exact(2).map(|x| f16_to_f32(u16::from_le_bytes(x.try_into().unwrap())))),
            "F32" => e.extend(d.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap()))),
            _ => e.extend(d.chunks_exact(4).map(|x| i32::from_le_bytes(x.try_into().unwrap()) as f32)),
        }
    }
    assert_eq!(8 + n + end, b.len());
    h["token"]["shape"][0].as_u64().unwrap() as usize
}

fn check(path: std::path::PathBuf, tag: &str) {
    let m = Qwen4Model::load(&path).unwrap();
    let (nl, k) = (m.hparams().n_layer, m.hparams().n_expert_used);
    let toks: Vec<u32> = (0..40u32).map(|i| (i * 37 + 5) % VOCAB as u32).collect();
    let mut want: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut st = m.new_state();
    st.f16_cache = true;
    let mut cb = |it: TraceItem<'_>| {
        let Some(il) = it.slot else { return };
        match it.name {
            "l_last" if il + 1 == nl => want.insert(format!("L{il}.streams_out"), it.data.to_vec()),
            "l_last" | "ple_out" => want.insert(format!("L{}.streams_in", il + (it.name == "l_last") as usize), it.data.to_vec()),
            "hc_mixed_attn" | "attn_out" | "hc_mixed_ffn" => want.insert(format!("L{il}.{}", it.name), it.data.to_vec()),
            _ => None,
        };
    };
    m.eval_traced(&mut st, &toks, Some(&mut cb));

    let mut points: Vec<(usize, String)> = want.keys().map(|k| k[1..].split_once('.').unwrap()).map(|(l, n)| (l.parse().unwrap(), n.to_string())).collect();
    points.extend((0..nl).flat_map(|l| [(l, "moe_ids".to_string()), (l, "moe_wts".to_string())]));
    let dir = std::env::temp_dir().join(format!("decodrs-record-{tag}-{}", std::process::id()));
    let mut rec = Recorder::new(&dir, points, 16).unwrap();
    let mut d = Driver::new(Qwen4Batch::load(&path, CpuBackend::new(), &tiny_options()).unwrap());
    d.b.set_trace_filter(Some(rec.filter()));
    d.b.set_trace(Some(rec.tracer()));
    let mut s = d.open(0);
    for c in toks.chunks(7) {
        let p0 = s.pos;
        rec.begin_pass(c.iter().enumerate().map(|(i, &token)| Row { token, doc: 3, pos: (p0 + i) as u32 }));
        d.pass(&mut [(&mut s, c)]);
        rec.end_pass().unwrap();
    }
    rec.flush().unwrap();

    let mut got = BTreeMap::new();
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).collect();
    files.sort();
    assert_eq!(files.iter().map(|f| read(f, &mut got)).collect::<Vec<_>>(), [21, 19]);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(got["token"], toks.iter().map(|&t| t as f32).collect::<Vec<_>>());
    assert_eq!(got["pos"], (0..40).map(|t| t as f32).collect::<Vec<_>>());
    assert!(got["doc"].iter().all(|&x| x == 3.0));
    for (name, w) in &want {
        let g = &got[name];
        assert_eq!(g.len(), w.len(), "{name}");
        let (d, n) = g.iter().zip(w).fold((0f64, 0f64), |(d, n), (a, b)| (d + ((a - b) as f64).powi(2), n + (*b as f64).powi(2)));
        assert!((d / n).sqrt() < 2e-3, "{name}: relative rms difference {}", (d / n).sqrt());
    }
    for l in 0..nl {
        assert!(got[&format!("L{l}.moe_ids")].iter().all(|&e| e >= 0.0 && e < m.hparams().n_expert as f32));
        for w in got[&format!("L{l}.moe_wts")].chunks_exact(k) {
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 5e-3 && w.is_sorted_by(|a, b| a >= b), "{w:?}");
        }
    }
}

#[test]
fn recorded_rows_equal_the_reference_trace() {
    check(tiny_qwen4(5), "dense");
}

#[test]
fn a3b_recorded_rows_equal_the_reference_trace() {
    check(tiny_qwen4_a3b(5), "a3b");
}
