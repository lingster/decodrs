//! `cargo run --release --example launch_floor`: the per-launch floor of
//! the NVIDIA backend, direct cuLaunchKernel against a driver-API graph of
//! the same chain (nv::graph), for 100 / 500 / 1,000 trivial kernels.
use decodrs_gpu::nv::NvBackend;

fn main() {
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    println!("{:>6} {:>11} {:>10} {:>10} {:>12} {:>11} {:>13} {:>12}", "kernels", "enqueue us", "direct us", "graph us", "replay host", "build ms", "instantiate", "set params");
    for n in [100usize, 500, 1000] {
        let s = nv.launch_floor_study(n, 20).expect("study");
        println!(
            "{:>6} {:>11.2} {:>10.2} {:>10.2} {:>9.1} us {:>8.2} ms {:>10.2} ms {:>9.2} us",
            s.n,
            s.enqueue_us,
            s.direct_us,
            s.replay_us,
            s.replay_host_us,
            s.build_us / 1e3,
            s.instantiate_us / 1e3,
            s.set_params_us
        );
    }
    println!("(per launch / node unless marked; replay host = cuGraphLaunch call time per replay; set params = cuGraphExecKernelNodeSetParams per node)");
}
