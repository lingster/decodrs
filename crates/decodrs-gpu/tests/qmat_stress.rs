//! Repeatability under load: every Q8_0 / NVFP4 kernel family runs
//! thousands of times on fixed inputs while a second CUDA context (another
//! thread, its own context, time-sliced like another process) keeps the
//! card busy; every checked result must be the first one's bits.
//! `QMAT_STRESS_ITERS` (default 2000) sets the repeats.
mod common;
use decodrs_gpu::host::Rng;
use decodrs_gpu::ink::{InkDense, InklingOps};
use decodrs_gpu::nv::qmat::QKernels;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::qmat::{random_matrix, QFmt};
use decodrs_gpu::{Backend, Buf, DType, QLinear};
use common::qmat::same_bits;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A loader thread: its own backend running 256-row products until told to stop.
fn load(stop: Arc<AtomicBool>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let Some(mut nv) = NvBackend::try_new() else { return };
        let mut rng = Rng(3);
        let w = nv.load_qmat(QFmt::Q8_0, &random_matrix(QFmt::Q8_0, &mut rng, 4096, 2304, 1), 4096, 2304, 1, None).unwrap();
        let x = nv.alloc_f32(&rng.normals(256 * 2304, 1.0)).unwrap();
        let y = nv.alloc(256 * 4096 * 4).unwrap();
        while !stop.load(Ordering::Relaxed) {
            for _ in 0..8 {
                nv.linear_q(&w, x.into(), y.into(), 256).unwrap();
            }
            nv.sync().unwrap();
        }
    })
}

fn ids_buf(nv: &mut NvBackend, rng: &mut Rng, n: usize, k: usize, n_mat: usize) -> Buf {
    let mut ids = Vec::new();
    for _ in 0..n {
        let mut row: Vec<u32> = Vec::new();
        while row.len() < k {
            let e = (rng.next_u64() % n_mat as u64) as u32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        ids.extend(row);
    }
    let b = nv.alloc(ids.len() * 4).unwrap();
    nv.upload(b.into(), &ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    b
}

#[test]
fn every_kernel_repeats_its_bits_under_load() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let iters: usize = std::env::var("QMAT_STRESS_ITERS").ok().and_then(|s| s.parse().ok()).unwrap_or(2000);
    let stop = Arc::new(AtomicBool::new(false));
    let loader = load(stop.clone());
    let mut rng = Rng(61);
    let (cols, rows, n_mat) = (2304usize, 2304usize, 32usize);
    let dq = nv.load_qmat(QFmt::Q8_0, &random_matrix(QFmt::Q8_0, &mut rng, 1024, cols, 1), 1024, cols, 1, None).unwrap();
    let scale: Vec<f32> = (0..n_mat).map(|i| 0.5 + 0.01 * i as f32).collect();
    let ex = nv.load_qmat(QFmt::Nvfp4, &random_matrix(QFmt::Nvfp4, &mut rng, rows, cols, n_mat), rows, cols, n_mat, Some(&scale)).unwrap();
    let bf: Vec<u8> = rng.normals(24 * cols, 0.05).iter().flat_map(|f| decodrs_gpu::host::f32_to_bf16(*f).to_le_bytes()).collect();
    let dw = nv.alloc(bf.len()).unwrap();
    nv.upload(dw.into(), &bf).unwrap();
    // (name, rows of the call, kernel choice)
    let cases: &[(&str, usize, QKernels)] = &[
        ("dense 1 row (in-kernel rounding)", 1, QKernels::Auto),
        ("dense 4 rows (few-row)", 4, QKernels::Auto),
        ("dense 40 rows (tensor cores)", 40, QKernels::Auto),
        ("experts 1 row", 1, QKernels::Auto),
        ("experts 8 rows", 8, QKernels::Auto),
        ("experts 40 rows (grouped tensor cores)", 40, QKernels::Auto),
        ("experts+situ 1 row", 1, QKernels::Auto),
        ("experts+situ 8 rows", 8, QKernels::Auto),
        ("many+dense 1 row", 1, QKernels::Auto),
        ("many+dense 8 rows", 8, QKernels::Auto),
    ];
    for &(name, n, kern) in cases {
        nv.set_q_kernels(kern);
        let x = nv.alloc_f32(&rng.normals(n * cols, 1.0)).unwrap();
        let ids = ids_buf(&mut nv, &mut rng, n, 8, n_mat);
        let out_n = n * 8 * rows;
        let y = nv.alloc(out_n * 4).unwrap();
        let y2 = nv.alloc(n * 24 * 4).unwrap();
        let mut run = |nv: &mut NvBackend| match name.split(' ').next().unwrap() {
            "dense" => nv.linear_q(&dq, x.into(), y.into(), n).unwrap(),
            "experts" => nv.linear_q_experts(&ex, x.into(), false, ids.into(), 8, y.into(), n).unwrap(),
            "experts+situ" => nv.ink_experts_situ(&ex, x.into(), ids.into(), 8, y.into(), n, 4.0, 25.0).unwrap(),
            _ => {
                let ops = [QLinear { w: dq, x: x.into(), y: y.into() }];
                let small = [InkDense { w: dw.into(), dtype: DType::BF16, rows: 24, cols, x: x.into(), y: y2.into() }];
                nv.ink_linear_q_many_small(&ops, &small, n).unwrap()
            }
        };
        run(&mut nv);
        let first = (nv.download_f32(y.into(), out_n).unwrap(), nv.download_f32(y2.into(), n * 24).unwrap());
        for i in 1..iters {
            run(&mut nv);
            if i % 50 == 0 || i + 1 == iters {
                same_bits(&format!("{name}, repeat {i}"), &nv.download_f32(y.into(), out_n).unwrap(), &first.0);
                same_bits(&format!("{name} (dense part), repeat {i}"), &nv.download_f32(y2.into(), n * 24).unwrap(), &first.1);
            }
        }
        for b in [x, ids, y, y2] {
            nv.free(b).unwrap();
        }
        eprintln!("{name}: {iters} runs, same bits");
    }
    stop.store(true, Ordering::Relaxed);
    loader.join().unwrap();
}
