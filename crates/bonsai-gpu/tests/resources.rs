//! Resource gate: registers per thread, shared memory per CTA and stack use
//! of every kernel, read back from the assembled cubins that are embedded in
//! the library, must stay within the budgets declared here.
//!
//! Why this matters on the RTX 3080: an SM has 65536 registers, 100 KiB of
//! shared memory and room for 48 warps. Registers/thread and shared/CTA
//! decide how many CTAs are resident per SM, i.e. how much DRAM latency the
//! kernel can hide. A careless edit that pushes ptq_matvec from 40 to 43
//! registers silently drops it from 3 to 2 resident CTAs per SM.
//!
//! The numbers come from our own ELF reader (`nv::cubin`); when
//! `cuobjdump` is installed (`CUOBJDUMP`, default /opt/cuda/bin/cuobjdump)
//! its `-res-usage` report must agree with it.

use bonsai_gpu::nv::cubin::{resource_usage, KernelRes};
use bonsai_gpu::nv::MODULES;
use std::process::Command;

/// (kernel, max registers/thread, max static shared bytes/CTA). Stack must be 0 everywhere.
const BUDGETS: &[(&str, u32, u32)] = &[
    // --- hot kernels: budgets are occupancy cliffs, not "current value + slack" ---
    // decode mat-vec: 3 CTAs x 512 threads per SM need <= 42 regs (65536/1536)
    // and <= 33 KiB shared each (3 x 31.6 KiB < 100 KiB)
    ("ptq_matvec", 42, 32 * 1024),
    // tensor-core batch kernel: 4 CTAs x 256 threads per SM need <= 64 regs
    // (65536/1024) and <= 24 KiB shared each
    ("ptq_mma", 64, 16 * 1024),
    // integer tensor-core batch kernel: one CTA per SM of up to 24 warps
    // (22 compute + 2 copiers) needs <= 80 regs (65536 / 768, allocated in
    // eights); its shared
    // memory is dynamic (ring: two plane records + the CTA's weights, 55 KiB
    // for P = 4).
    ("ptq_s4_p3", 80, 0),
    ("ptq_s4_p4", 80, 0),
    ("act_s4_p3", 42, 0),
    ("act_s4_p4", 42, 0),
    // two-column decode mat-vec: its 63 KiB of (dynamic) shared memory allow
    // one CTA per SM whatever the registers; 85 keeps CTAs of up to 768
    // threads legal (the plans use 256 and 512)
    ("ptq_matvec2", 85, 0),
    ("ptq_reduce_n", 42, 0),
    // speculative-tail gdn / conv: same budgets as the kernels they mirror
    ("gdn_delta_spec", 64, 0),
    ("conv_silu_spec", 42, 0),
    // MTP head 6-bit mat-vec, 256-thread CTAs: 5 per SM need <= 51 regs for
    // one and two columns; the 8-column (prefill) variant is compute bound
    // and may use 85 (3 per SM)
    ("q6_matvec1", 51, 0),
    ("q6_matvec2", 51, 0),
    ("q6_matvec8", 85, 0),
    ("argmax_part", 42, 512),
    ("argmax_final", 42, 512),
    ("select_ge", 42, 0),
    // attention: 256-thread CTAs at full 48-warp occupancy need <= 42 regs
    ("attention", 42, 2048),
    // K/V-sharing variant: 6 accumulators and 16 K/V elements per thread;
    // full occupancy (6 CTAs x 256 threads per SM) needs <= 42 regs and
    // <= 16 KiB shared each (6 x 14.3 KiB < 100 KiB)
    ("attention_g", 42, 16 * 1024),
    // tensor-core attention: one CTA of up to 7 warps per SM (its shared
    // memory, ~96 KiB, is dynamic); 128 f32 accumulators per thread, and the
    // copier holds a block of K and V rows in registers. 7 x 32 threads fit
    // an SM up to 292 registers each, i.e. always.
    ("attn_mma", 255, 0),
    // its sliding-window entry: ptxas keeps a block's 32 V fragments in
    // registers ahead of their mma here (222); launched with at most 4
    // compute + 4 copier warps, 256 threads, which fit an SM at any count
    ("attn_mma_win", 255, 0),
    // two-query variant: 12 accumulators; its 28.6 KiB of shared memory
    // allow 3 CTAs x 256 threads per SM, which need <= 85 regs
    ("attention_g2", 85, 30 * 1024),
    // gdn: one 128-thread CTA per head (shared memory is dynamic, 66 KiB at
    // launch, so one CTA per SM); anything <= 64 regs keeps it trivially resident
    ("gdn_delta", 64, 0),
    // batched gdn: 4 state rows per warp in registers; 3 CTAs x 256 threads
    // per SM (204 slots for the model's 192 CTAs: one wave) need <= 85 regs
    // and <= 33 KiB shared each
    ("gdn_rows", 85, 21 * 1024),
    ("gdn_prep", 42, 0),
    // --- glue kernels: full occupancy (<= 42 regs), tiny or no shared memory ---
    ("ptq_reduce", 42, 0),
    ("xh_prepare", 42, 0),
    ("attn_merge", 42, 0),
    ("group_norm", 42, 128),
    ("hadamard", 42, 4096),
    // fused norm + fold / gate + fold: block + 32 partial sums in shared memory
    ("norm_hadamard", 42, 4224),
    ("gated_fold", 42, 4224),
    ("embed_ptq1_0", 42, 0),
    ("linear_dense", 42, 128),
    ("linear_dense_b", 42, 1024),
    ("conv_silu", 42, 0),
    // batch glue: no shared memory; conv_silu_b keeps 23 inputs and 8 taps
    // of its 16 tokens in registers (2 CTAs x 128 threads would fit 255)
    ("conv_silu_b", 64, 0),
    ("conv_carry", 42, 0),
    // in-register folds: a block (32 values) and one operand (32) per lane
    ("norm_hadamard_b", 96, 8 * 4224 + 32),
    ("gated_fold_b", 96, 4 * 4224),
    // 512-thread CTAs with a 32 KiB tile and 48 values in registers (a
    // chunk's 16 weights, 16 tokens of x, 16 accumulators): 2 per SM need <= 64
    ("linear_dense_t", 64, 32768),
    ("add_f32", 42, 0),
    ("silu_mul", 42, 0),
    ("sigmoid_mul", 42, 0),
    ("store_f16", 42, 0),
    ("regroup_heads", 42, 0),
    ("rope", 42, 0),
    // --- Gemma 4 (K-quant) ---
    // K-quant decode mat-vec, one row per thread, CTAs of up to 256 threads
    // (shared memory is dynamic: two activation buffers, 2 KiB per column).
    // 40 warps per SM (5 CTAs of 256) need <= 51 regs. The first version
    // (an int -> float convert per weight) sat at 40-41, i.e. 48 warps;
    // without the convert the kernels need 43-49 and are faster all the
    // same (ledger: kq*_matvec_model), so their cliff is this one.
    ("kq4_matvec1", 51, 0),
    ("kq4_matvec2", 51, 0),
    ("kq5_matvec1", 51, 0),
    ("kq5_matvec2", 51, 0),
    ("kq6_matvec1", 51, 0),
    ("kq6_matvec2", 51, 0),
    // 8 columns (the exact path on batches) is compute bound: 32 warps per
    // SM need <= 64 regs
    ("kq4_matvec8", 64, 0),
    ("kq5_matvec8", 64, 0),
    ("kq6_matvec8", 64, 0),
    // K-quant tensor-core batch kernel: 256-thread CTAs with a 32 KiB tile;
    // two per SM (16 warps keep the tensor cores busy: 8 independent
    // accumulator sets per warp) need <= 127 regs and <= 48 KiB shared each
    ("kq4_mma", 127, 32768),
    ("kq5_mma", 127, 32768),
    ("kq6_mma", 127, 32768),
    // K-quant integer tensor-core batch kernel (linear_kquant_q8): one CTA
    // per SM (its ring is dynamic shared memory, 72 KiB) of 16 compute
    // warps + 2 copiers = 576 threads, launchable up to 96 regs (measured:
    // 576 threads at 101 regs and 544 threads at 112 regs are refused, 512
    // threads at 112 regs are not)
    ("kq4_i8", 96, 0),
    ("kq5_i8", 96, 0),
    ("kq6_i8", 96, 0),
    ("kq8_act", 64, 0),
    // one-token mat-vec that finishes its rows in the CTA: three formats x
    // (f32, 8-bit integer activations) in one entry, CTAs of 32..512 threads
    // (1..16 k-splits; the launcher caps them). Bandwidth-bound: at 50
    // registers (a single-format entry, 40 resident warps per SM instead of
    // 32) it was not faster (ledger). 64 keeps two 512-thread CTAs per SM.
    ("kq_rows", 64, 0),
    ("embed_kq", 42, 0),
    ("gelu_mul", 42, 0),
    ("scale_f32", 42, 0),
    // fused gemma4 glue (gemma_fused.ptx): launch-bound kernels of one small
    // CTA per row / head; 42 regs keeps any block size at full occupancy
    ("g4_tail", 42, 256),
    ("g4_attn_prep", 42, 0),
    ("g4_geglu_rows", 42, 0),
    ("g4_round_q8", 42, 0),
    // xh_prepare with the 8-bit rounding in front (one warp per block of 32)
    ("g4_xh_prepare_q8", 42, 0),
    // attention for head dims up to 512: 512-thread CTAs, 3 per SM (full
    // occupancy) need <= 42 regs
    ("attention_h512", 42, 2112),
    // tensor-core attention, head dim 512: one CTA per SM (89.5 KiB of
    // dynamic shared memory) of at most 4 compute + 4 copier warps, 256
    // threads, which fit an SM at any register count ptxas can emit (255)
    ("attn_mma512", 255, 0),
    // K/V-sharing f32 attention for head dims up to 512: one 512-thread
    // CTA per SM (67.6 KiB of dynamic shared memory), which needs <= 128 regs
    ("attention_g512", 128, 0),
    ("bench_read", 42, 0),
    ("bench_mma_f16", 64, 0),
    ("bench_mma_s8", 64, 0),
    ("bench_mma_s4", 64, 0),
];

fn embedded() -> Option<Vec<(String, Vec<KernelRes>)>> {
    let mut all = Vec::new();
    for m in MODULES {
        if m.is_ptx {
            eprintln!("resource gate skipped: kernels were embedded as PTX text (no ptxas at build time)");
            return None;
        }
        all.push((m.name.to_string(), resource_usage(m.image).unwrap_or_else(|e| panic!("{}: {}", m.name, e))));
    }
    Some(all)
}

#[test]
fn every_kernel_is_within_its_budget() {
    let Some(all) = embedded() else { return };
    let mut seen = 0;
    for (module, kernels) in &all {
        for k in kernels {
            if k.name.starts_with("bench_ov_") || k.name.starts_with("bench_chain_") || k.name.starts_with("bench_ins_") {
                continue; // tensor-core overhead probes (bench only), 24 generated variants
            }
            let b = BUDGETS.iter().find(|b| b.0 == k.name).unwrap_or_else(|| panic!("kernel `{}` ({}.ptx) has no declared resource budget", k.name, module));
            println!("{:<14} {:<14} regs {:>3}/{:<3} shared {:>6}/{:<6} stack {}", module, k.name, k.regs, b.1, k.shared, b.2, k.stack);
            assert!(k.regs > 0, "{}: register count missing", k.name);
            assert!(k.regs <= b.1, "{}: {} registers/thread exceed the budget of {}", k.name, k.regs, b.1);
            assert!(k.shared <= b.2, "{}: {} bytes of shared memory exceed the budget of {}", k.name, k.shared, b.2);
            assert_eq!(k.stack, 0, "{}: ptxas spilled registers to a {}-byte stack frame", k.name, k.stack);
            seen += 1;
        }
    }
    assert_eq!(seen, BUDGETS.len(), "a budgeted kernel is missing from the embedded modules");
}

#[test]
fn elf_reader_agrees_with_cuobjdump() {
    let Some(all) = embedded() else { return };
    let tool = std::env::var("CUOBJDUMP").unwrap_or_else(|_| "/opt/cuda/bin/cuobjdump".into());
    let dir = std::env::temp_dir().join(format!("bonsai-gpu-res-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (m, (module, ours)) in MODULES.iter().zip(&all) {
        let path = dir.join(format!("{}.cubin", module));
        std::fs::write(&path, m.image).unwrap();
        let out = match Command::new(&tool).arg("-res-usage").arg(&path).output() {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
            _ => {
                eprintln!("cuobjdump not available ({}): cross-check skipped", tool);
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        // " Function NAME:" then "  REG:40 STACK:0 SHARED:31616 LOCAL:0 ..."
        let mut theirs = Vec::new();
        let mut name = None;
        for line in out.lines() {
            let l = line.trim();
            if let Some(n) = l.strip_prefix("Function ") {
                name = Some(n.trim_end_matches(':').to_string());
            } else if l.starts_with("REG:") {
                let field = |key: &str| -> u32 { l.split_whitespace().find_map(|f| f.strip_prefix(key)).and_then(|v| v.parse().ok()).unwrap() };
                theirs.push(KernelRes { name: name.take().unwrap(), regs: field("REG:"), shared: field("SHARED:"), stack: field("STACK:") });
            }
        }
        let mut a = ours.clone();
        a.sort_by(|x, y| x.name.cmp(&y.name));
        theirs.sort_by(|x, y| x.name.cmp(&y.name));
        assert_eq!(a, theirs, "module {}", module);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
