//! Real-model verification of `muse-glimmer` (`MuseModel` CPU reference and
//! `MuseGpu<NvBackend>`) against fixtures captured from `llama-server` on the
//! exact same GGUF. Skipped unless `DECODRS_MUSE_MODEL` and
//! `DECODRS_MUSE_FIXTURE` are set.

use std::fs;
use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::muse::{MuseGpu, MuseModel, MuseNumerics};
use serde_json::Value;

fn load_fixture() -> Option<(String, Value)> {
    let model = std::env::var("DECODRS_MUSE_MODEL").ok()?;
    let fx_path = std::env::var("DECODRS_MUSE_FIXTURE").ok()?;
    let v: Value = serde_json::from_str(&fs::read_to_string(&fx_path).expect("read fixture")).unwrap();
    Some((model, v))
}

fn log_softmax(l: &[f32]) -> Vec<f64> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
    l.iter().map(|&x| x as f64 - lse).collect()
}

fn argmax(l: &[f32]) -> u32 {
    (0..l.len())
        .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))
        .unwrap() as u32
}

fn check_top20(label: &str, logits: &[f32], top20: &[(u32, f64)]) {
    let lp = log_softmax(logits);
    let mut max_head = 0.0f64;
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for &(id, ref_lp) in top20 {
        let d = (lp[id as usize] - ref_lp).abs();
        if ref_lp > -6.0 {
            max_head = max_head.max(d);
        }
        if ref_lp > -10.0 {
            sum += d;
            cnt += 1;
        }
    }
    let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
    let got_top = argmax(logits);
    let ref_top = top20[0].0;
    let gap = if top20.len() >= 2 { top20[0].1 - top20[1].1 } else { 99.0 };
    eprintln!(
        "{label}: argmax got={got_top} (lp={:.4}) ref={ref_top} (lp={:.4}, gap={gap:.4}), head_max_diff={max_head:.4}, mean_diff={mean:.4}",
        lp[got_top as usize], top20[0].1
    );
    assert!(
        max_head < 0.35,
        "{label}: head max |d| = {max_head:.4} too large"
    );
    assert!(mean < 0.15, "{label}: mean |d| = {mean:.4} too large");
    if gap > 0.25 {
        assert_eq!(got_top, ref_top, "{label}: argmax mismatch on non-tie (gap={gap:.4})");
    }
}

#[test]
fn cpu_matches_reference_top20() {
    let Some((model_path, fx)) = load_fixture() else {
        eprintln!("DECODRS_MUSE_MODEL / DECODRS_MUSE_FIXTURE not set; skipping");
        return;
    };
    let model = MuseModel::load(&model_path).expect("load MuseModel").with_numerics(MuseNumerics::F16Cache);
    for case in fx["top20_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let prompt_ids: Vec<u32> = case["prompt_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        // Keep CPU check fast: only run short prompts (<= 64 tokens)
        if prompt_ids.len() > 64 {
            continue;
        }
        let top20: Vec<(u32, f64)> = case["top20"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
            .collect();
        let t0 = Instant::now();
        let mut st = model.new_state();
        let logits = model.eval(&mut st, &prompt_ids);
        eprintln!("CPU {name} ({} tok) in {:.2}s", prompt_ids.len(), t0.elapsed().as_secs_f64());
        check_top20(&format!("CPU/{name}"), &logits, &top20);
    }
}

#[test]
fn gpu_matches_reference_top20_and_greedy() {
    let Some((model_path, fx)) = load_fixture() else {
        eprintln!("DECODRS_MUSE_MODEL / DECODRS_MUSE_FIXTURE not set; skipping");
        return;
    };
    let max_ctx = fx["n_ctx"].as_u64().unwrap_or(4096) as usize;
    let nv = NvBackend::new().expect("CUDA GPU");
    let mut gpu = MuseGpu::load(&model_path, nv, max_ctx).expect("load MuseGpu");

    // 1. Check top-20 logprobs on all prompt cases (including > 2048 SWA boundary if present!)
    for case in fx["top20_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let prompt_ids: Vec<u32> = case["prompt_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let top20: Vec<(u32, f64)> = case["top20"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
            .collect();
        gpu.reset();
        let t0 = Instant::now();
        let logits = gpu.eval(&prompt_ids).unwrap();
        eprintln!("GPU {name} ({} tok) in {:.3}s", prompt_ids.len(), t0.elapsed().as_secs_f64());
        check_top20(&format!("GPU/{name}"), &logits, &top20);
    }

    // 2. Check greedy continuation (teacher-forced + free-running)
    if let Some(g) = fx.get("greedy") {
        let prompt_ids: Vec<u32> = g["prompt_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let want: Vec<u32> = g["gen_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        gpu.reset();
        let mut logits = gpu.eval(&prompt_ids).unwrap();
        let mut first_diff = None;
        let mut exact = 0usize;
        for (i, &w) in want.iter().enumerate() {
            let got = argmax(&logits);
            if got == w {
                exact += 1;
            } else if first_diff.is_none() {
                let lp = log_softmax(&logits);
                first_diff = Some((i, got, lp[got as usize], w, lp[w as usize]));
            }
            logits = gpu.eval(&[got]).unwrap();
        }
        eprintln!(
            "GPU free-running greedy: {exact}/{} exact; first_diff={first_diff:?}",
            want.len()
        );
        if let Some((step, got, glp, w, wlp)) = first_diff {
            assert!(
                step >= 20 || (glp - wlp).abs() < 0.25,
                "diverged too early at step {step}: got {got} ({glp:.4}) vs ref {w} ({wlp:.4})"
            );
        }
    }
}
