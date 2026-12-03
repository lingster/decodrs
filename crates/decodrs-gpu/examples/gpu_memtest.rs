//! Device memory soak test: fill buffers (allocated like the weights,
//! through the backend's driver-API path) with known patterns and re-read
//! them in sweeps, logging every byte that differs.
//!
//! `gpu_memtest --gib N --minutes M [--seed S]`
//!
//! Patterns per 1 GiB buffer, round robin: seeded random (splitmix64 of the
//! word index), 0x00, 0xFF, 0xAA, 0x55. On a mismatch the word is read back
//! twice more (transient read error or stored wrong?), then the correct
//! byte is written back and checked on the next sweep (does it hold?).
//! Lines: `FLIP t buf offset old new dir reread1 reread2` and
//! `HOLD t buf offset ok|bad`, `SWEEP t n_sweeps gib_checked`; temperature
//! and power are logged by the caller.
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, Buf, View};
use std::time::Instant;

const GIB: usize = 1 << 30;
const CHUNK: usize = 64 << 20;

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The expected 8-byte word `w` of buffer `b`.
fn expect(b: usize, seed: u64, w: usize) -> u64 {
    match b % 5 {
        0 => splitmix(seed ^ ((b as u64) << 40) ^ w as u64),
        1 => 0,
        2 => u64::MAX,
        3 => 0xAAAA_AAAA_AAAA_AAAA,
        _ => 0x5555_5555_5555_5555,
    }
}

fn fill(nv: &mut NvBackend, buf: Buf, b: usize, seed: u64) {
    let mut host = vec![0u8; CHUNK];
    for c in 0..GIB / CHUNK {
        for (i, w) in host.chunks_exact_mut(8).enumerate() {
            w.copy_from_slice(&expect(b, seed, c * CHUNK / 8 + i).to_le_bytes());
        }
        nv.upload(View { buf, off: c * CHUNK }, &host).unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let val = |f: &str, d: f64| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (n, minutes, seed) = (val("--gib", 18.0) as usize, val("--minutes", 12.0), val("--seed", 1.0) as u64);
    let mut nv = NvBackend::new().expect("NVIDIA backend");
    let bufs: Vec<Buf> = (0..n).map(|_| nv.alloc(GIB).unwrap()).collect();
    for (b, &buf) in bufs.iter().enumerate() {
        fill(&mut nv, buf, b, seed);
    }
    nv.sync().unwrap();
    let t0 = Instant::now();
    println!("START {n} GiB, {minutes} min");
    let mut pending: Vec<(usize, usize)> = Vec::new(); // rewritten bytes to check
    let mut host = vec![0u8; CHUNK];
    let mut sweeps = 0;
    while t0.elapsed().as_secs_f64() < minutes * 60.0 {
        for (b, &buf) in bufs.iter().enumerate() {
            for c in 0..GIB / CHUNK {
                nv.download(View { buf, off: c * CHUNK }, &mut host).unwrap();
                for (i, w) in host.chunks_exact(8).enumerate() {
                    let wi = c * CHUNK / 8 + i;
                    let (got, want) = (u64::from_le_bytes(w.try_into().unwrap()), expect(b, seed, wi));
                    if got == want {
                        continue;
                    }
                    for k in 0..8 {
                        let (g, e) = ((got >> (8 * k)) as u8, (want >> (8 * k)) as u8);
                        if g == e {
                            continue;
                        }
                        let off = wi * 8 + k;
                        let mut r = [0u8; 1];
                        let mut again = [0u8; 2];
                        for a in again.iter_mut() {
                            nv.download(View { buf, off }, &mut r).unwrap();
                            *a = r[0];
                        }
                        let dir = if e & !g != 0 && g & !e == 0 { "1to0" } else if g & !e != 0 && e & !g == 0 { "0to1" } else { "mixed" };
                        println!("FLIP {:.1} {b} {off} {e:02x} {g:02x} {dir} {:02x} {:02x}", t0.elapsed().as_secs_f64(), again[0], again[1]);
                        nv.upload(View { buf, off }, &[e]).unwrap();
                        pending.push((b, off));
                    }
                }
            }
        }
        sweeps += 1;
        for (b, off) in pending.drain(..) {
            let mut r = [0u8; 1];
            nv.download(View { buf: bufs[b], off }, &mut r).unwrap();
            let e = (expect(b, seed, off / 8) >> (8 * (off % 8))) as u8;
            println!("HOLD {:.1} {b} {off} {}", t0.elapsed().as_secs_f64(), if r[0] == e { "ok" } else { "bad" });
        }
        println!("SWEEP {:.1} {sweeps} {}", t0.elapsed().as_secs_f64(), sweeps * n);
    }
    for b in bufs {
        nv.free(b).unwrap();
    }
}
